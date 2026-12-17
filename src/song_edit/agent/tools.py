"""模型能调用的两个只读工具：自动识别、分析谱面。

它们不走自己的推理路径，而是 submit 到 GUI 的同一个任务队列、跑同一条
CLI 子进程——用户点「自动识别」和模型调 get_lyrics 是同一件事，
行为不会漂移，日志也看得见。

一次 ASR 冷启动要几十秒（4.4G 模型每次重新加载），而模型很容易在同一个
回合里把同一个工具调两遍，所以结果按 (文件, 起, 止) 记忆在进程里。
缓存放在 app.state 上，跨轮对话复用；不落盘，重启就没了。
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from . import profile as profile_mod

CACHE_LIMIT = 16
DEFAULT_TIMEOUT_S = 600.0
POLL_S = 0.4


class ToolError(RuntimeError):
    """工具执行失败。message 会作为工具结果回给模型。"""


def _join_tokens(tokens: list[str]) -> str:
    line = ""
    for tok in tokens:
        if not tok:
            continue
        if line and line[-1].isascii() and line[-1].isalnum() and tok[0].isascii() and tok[0].isalnum():
            line += " "
        line += tok
    return line.strip()


def _extract_lines_from_timeline(timeline: dict[str, Any], start: float, end: float) -> list[str]:
    words = timeline.get("words") or []
    groups: dict[Any, list[str]] = {}
    for w in words:
        ws = float(w.get("start", 0.0))
        we = float(w.get("end", ws))
        mid = (ws + we) * 0.5
        dur = max(1e-6, we - ws)
        overlap = max(0.0, min(end, we) - max(start, ws))
        if (start <= mid <= end) or (overlap / dur >= 0.5):
            key = w.get("sentence")
            if key is None:
                key = -1
            groups.setdefault(key, []).append(str(w.get("text") or ""))

    lines = [_join_tokens(toks) for toks in groups.values()]
    lines = [ln for ln in lines if ln]
    if lines:
        return lines

    for s in timeline.get("sentences") or []:
        ss = float(s.get("start", 0.0))
        se = float(s.get("end", ss))
        mid = (ss + se) * 0.5
        dur = max(1e-6, se - ss)
        overlap = max(0.0, min(end, se) - max(start, ss))
        if (start <= mid <= end) or (overlap / dur >= 0.5):
            txt = str(s.get("text") or "").strip()
            if txt:
                lines.append(txt)
    return lines


class SegmentTools:
    """绑定在音频文件上的工具集（支持整曲查词与区间定位）。

    Args:
        manager: GUI 的任务队列（JobManager），用来跑 CLI 子进程。
        cache: 跨请求共享的字典，放在 app.state 上。
        emit: 事件回调，用来把「排队中 / 转录中」推到聊天框。
    """

    def __init__(
        self,
        manager: Any,
        *,
        path: str,
        start: float | None = None,
        end: float | None = None,
        duration_s: float | None = None,
        can_mix: bool = False,
        gpu: int | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        cache: dict[tuple, Any] | None = None,
        emit: Callable[[dict[str, Any]], None] | None = None,
        preloaded_timeline: dict[str, Any] | None = None,
        preloaded_issues: list[dict[str, Any]] | None = None,
        preloaded_profile: dict[str, Any] | None = None,
    ) -> None:
        self.manager = manager
        self.path = str(path)
        if start is not None and end is not None:
            self.start: float | None = round(float(start), 3)
            self.end: float | None = round(float(end), 3)
        else:
            self.start = None
            self.end = None
        self.duration_s = float(duration_s) if duration_s is not None else None
        self.can_mix = bool(can_mix)
        self.gpu = gpu
        self.timeout_s = timeout_s
        self.cache = cache if cache is not None else {}
        self.emit = emit or (lambda _ev: None)

        self._score: dict | None = None
        self._lines: list[str] | None = None
        self._timeline: dict | None = preloaded_timeline
        self._timeline_loaded = preloaded_timeline is not None
        self._issues: list[dict[str, Any]] | None = list(preloaded_issues) if preloaded_issues is not None else None
        self._profile: dict[str, Any] | None = dict(preloaded_profile) if preloaded_profile is not None else None
        # 失败也记住：谱面分析炸了，模型重试三次会白等三个一分钟
        self._score_error: str | None = None
        self._lines_error: str | None = None
        self._timeline_error: str | None = None

    # ---- 元信息 ----
    def current_interval(self) -> tuple[float, float] | None:
        if self.start is None or self.end is None:
            return None
        return (self.start, self.end)

    def _key(self, kind: str) -> tuple:
        return (kind, self.path, self.start, self.end)

    def _cached(self, kind: str) -> Any:
        return self.cache.get(self._key(kind))

    def _remember(self, kind: str, value: Any) -> Any:
        self.cache[self._key(kind)] = value
        while len(self.cache) > CACHE_LIMIT:
            # dict 保序，最早塞进来的先扔
            self.cache.pop(next(iter(self.cache)))
        return value

    # ---- 对外 ----
    def call(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """执行一个工具，返回给模型看的紧凑结果。"""
        params = args or {}
        if name == "get_timeline":
            return self.timeline(query=params.get("query"))
        if name == "set_interval":
            return self.set_interval(params.get("start"), params.get("end"))
        if name == "get_lyrics":
            return self.lyrics()
        if name == "get_score":
            return self.score_summary()
        if name == "get_issues":
            return self.issues_summary(
                category=params.get("category"),
                start=params.get("start"),
                end=params.get("end"),
            )
        if name == "get_music_profile":
            return self.music_profile(
                start=params.get("start"),
                end=params.get("end"),
            )
        raise ToolError(f"没有这个工具：{name}")

    def profile_data(self) -> dict[str, Any] | None:
        return self._profile

    def lines_for_interval(self, start: float, end: float) -> list[str] | None:
        from .. import asr

        tl = self._timeline or asr.load_cached_timeline(self.path)
        if tl is None:
            return None
        self._timeline = tl
        self._timeline_loaded = True
        lines = _extract_lines_from_timeline(tl, float(start), float(end))
        return lines or None

    def music_profile(self, start: Any = None, end: Any = None) -> dict[str, Any]:
        if not self._profile:
            return {"available": False, "hint": "当前歌曲尚未提取乐理画像"}
        lo = float(start) if start is not None else self.start
        hi = float(end) if end is not None else self.end
        chords = profile_mod.chords_in(self._profile, lo, hi)
        if lo is None or hi is None:
            chords = chords[:40]
        return {
            "available": True,
            "key": self._profile.get("key"),
            "bpm": self._profile.get("bpm"),
            "time_signature": self._profile.get("time_signature"),
            "vocal_range": self._profile.get("vocal_range"),
            "has_accompaniment": bool(self._profile.get("has_accompaniment")),
            "chords": chords,
        }

    def issues_summary(
        self,
        *,
        category: str | None = None,
        start: Any = None,
        end: Any = None,
    ) -> dict[str, Any]:
        items = list(self._issues or [])
        cat = str(category or "all").strip().lower()
        lo = float(start) if start is not None else self.start
        hi = float(end) if end is not None else self.end
        filtered = []
        for iss in items:
            if cat != "all" and str(iss.get("category") or "") != cat:
                continue
            a = float(iss.get("start", 0.0))
            b = float(iss.get("end", a))
            if lo is not None and hi is not None and (b < lo or a > hi):
                continue
            filtered.append(iss)
        by_cat: dict[str, int] = {}
        for iss in filtered:
            c = str(iss.get("category") or "unknown")
            by_cat[c] = by_cat.get(c, 0) + 1
        return {
            "total": len(filtered),
            "open": sum(1 for x in filtered if not x.get("fixed")),
            "fixed": sum(1 for x in filtered if x.get("fixed")),
            "by_category": by_cat,
            "items": [
                {
                    "id": x.get("id"),
                    "category": x.get("category"),
                    "type": x.get("type"),
                    "start": x.get("start"),
                    "end": x.get("end"),
                    "value": x.get("value"),
                    "unit": x.get("unit"),
                    "title": x.get("title"),
                    "fixed": bool(x.get("fixed")),
                }
                for x in filtered[:30]
            ],
        }

    def cached_lines(self) -> list[str] | None:
        return self._lines if self._lines is not None else self._cached("lines")

    def cached_score(self) -> dict | None:
        return self._score if self._score is not None else self._cached("score")

    # ---- 整曲词轴 & 定位 ----
    def timeline(self, query: str | None = None) -> dict[str, Any]:
        from .. import asr

        if self._timeline is None:
            if self._timeline_error:
                raise ToolError(self._timeline_error)
            cached = asr.load_cached_timeline(self.path)
            if cached is not None:
                self._timeline = cached
            else:
                try:
                    result = self._run(
                        "timeline",
                        {"vocals": self.path, "gpu": self.gpu},
                        "识别整曲词轴",
                    )
                except ToolError as exc:
                    self._timeline_error = str(exc)
                    raise
                if not isinstance(result, dict) or "sentences" not in result:
                    self._timeline_error = f"词轴结果不对：{str(result)[:200]}"
                    raise ToolError(self._timeline_error)
                self._timeline = result

        self._timeline_loaded = True
        sents = self._timeline.get("sentences") or []
        words = self._timeline.get("words") or []
        dur = self._timeline.get("duration_s") or self.duration_s

        q_raw = str(query or "").strip()
        if q_raw:
            q_norm = re.sub(r"\s+", "", q_raw).lower()
            matched = [
                s for s in sents
                if q_norm in re.sub(r"\s+", "", str(s.get("text") or "")).lower()
            ]
            sent_ids = {s.get("index") for s in matched}
            matched_words = [
                {
                    "text": w.get("text"),
                    "start": w.get("start"),
                    "end": w.get("end"),
                    "sentence": w.get("sentence"),
                }
                for w in words
                if w.get("sentence") in sent_ids
            ][:120]
            return {
                "duration_s": dur,
                "n_sentences": len(sents),
                "n_words": len(words),
                "query": q_raw,
                "sentences": [
                    {"i": s.get("index"), "start": s.get("start"), "end": s.get("end"), "text": s.get("text")}
                    for s in matched[:40]
                ],
                "matched_words": matched_words,
            }

        limit = 120
        out: dict[str, Any] = {
            "duration_s": dur,
            "n_sentences": len(sents),
            "n_words": len(words),
            "sentences": [
                {"i": s.get("index"), "start": s.get("start"), "end": s.get("end"), "text": s.get("text")}
                for s in sents[:limit]
            ],
        }
        if len(sents) > limit:
            out["truncated"] = True
            out["hint"] = f"共有 {len(sents)} 句，已截断到前 {limit} 句；可用 query 参数按关键词检索。"
        return out

    def set_interval(self, start: Any, end: Any) -> dict[str, Any]:
        from .. import asr

        try:
            s = float(start)
            e = float(end)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"区间起止必须是数字（秒），收到 start={start!r}, end={end!r}") from exc
        if s < 0 or e <= s:
            raise ToolError(f"区间不合法：start={s:.2f}s 必须大于等于 0 且小于 end={e:.2f}s")
        if self.duration_s is not None:
            if s >= self.duration_s:
                raise ToolError(f"起点 {s:.2f}s 超出音频总长 {self.duration_s:.2f}s")
            if e > self.duration_s + 0.05:
                raise ToolError(f"终点 {e:.2f}s 超出音频总长 {self.duration_s:.2f}s")
            e = min(e, self.duration_s)

        self.start = round(s, 3)
        self.end = round(e, 3)
        self._lines = None
        self._score = None
        self._lines_error = None
        self._score_error = None

        lines: list[str] = []
        tl = self._timeline or asr.load_cached_timeline(self.path)
        if tl is not None:
            self._timeline = tl
            self._timeline_loaded = True
            lines = _extract_lines_from_timeline(tl, self.start, self.end)
            if lines:
                self._lines = lines
                self._remember("lines", lines)

        span = round(self.end - self.start, 3)
        return {
            "start": self.start,
            "end": self.end,
            "duration_s": span,
            "valid_for_edit": 2.0 <= span <= 15.0,
            "lines": lines,
        }

    # ---- 自动识别 ----
    def lyrics(self) -> dict[str, Any]:
        from .. import asr

        if self.start is None or self.end is None:
            raise ToolError("当前还没有选中区间。请先调用 get_timeline 查找位置并调用 set_interval 选中 2–15 秒区间。")

        if self._lines is None:
            hit = self._cached("lines")
            if hit is not None:
                self._lines = list(hit)
            else:
                tl = self._timeline or asr.load_cached_timeline(self.path)
                if tl is not None:
                    self._timeline = tl
                    self._timeline_loaded = True
                    tl_lines = _extract_lines_from_timeline(tl, self.start, self.end)
                    if tl_lines:
                        self._lines = tl_lines
                        self._remember("lines", tl_lines)
            if self._lines is None:
                if self._lines_error:
                    raise ToolError(self._lines_error)
                self._fetch_lyrics()

        lines = self._lines or []
        return {
            "lines": lines,
            "n_lines": len(lines),
            "hint": "改词时把 lines 原样填进 lyric.ref，不要改写原词。",
        }

    def _fetch_lyrics(self) -> None:
        try:
            result = self._run(
                "asr",
                {"vocals": self.path, "start": self.start, "end": self.end, "gpu": self.gpu},
                "识别唱词",
            )
        except ToolError as exc:
            self._lines_error = str(exc)
            raise
        lines = [str(x).strip() for x in (result.get("lines") or []) if str(x).strip()]
        if not lines:
            text = str(result.get("text") or "").strip()
            lines = [text] if text else []
        if not lines:
            self._lines_error = (
                "这段没识别出任何唱词（可能是纯音乐、静音，或者区间没对准人声）"
            )
            raise ToolError(self._lines_error)
        self._lines = lines
        self._remember("lines", lines)

    # ---- 分析谱面 ----
    def ensure_score(self) -> dict[str, Any]:
        """拿完整的 dry-run manifest（前端的钢琴卷帘直接用这个）。"""
        if self.start is None or self.end is None:
            raise ToolError("当前还没有选中区间。请先调用 get_timeline 查找位置并调用 set_interval 选中 2–15 秒区间。")

        if self._score is None:
            hit = self._cached("score")
            if hit is not None:
                self._score = hit
            elif self._score_error:
                raise ToolError(self._score_error)
            else:
                try:
                    result = self._run(
                        "melody",
                        {
                            "vocals": self.path,
                            "start": self.start,
                            "end": self.end,
                            "backend": "soulx",
                            "dry_run": True,
                            "gpu": self.gpu,
                        },
                        "分析谱面",
                    )
                except ToolError as exc:
                    self._score_error = str(exc)
                    raise
                if not isinstance(result, dict) or "slots" not in result:
                    self._score_error = f"谱面结果不对：{str(result)[:200]}"
                    raise ToolError(self._score_error)
                self._score = result
                self._remember("score", result)
        return self._score  # type: ignore[return-value]

    def score_summary(self) -> dict[str, Any]:
        """给模型的紧凑版：够它判断音节数、音域和逐个音高，又不至于塞满上下文。"""
        m = self.ensure_score()
        stats = m.get("stats") or {}
        slot_pitches = [int(row["orig"]) for row in m.get("slots") or []]
        return {
            "n_syllables": m.get("n_syllables"),
            "n_slots": m.get("n_slots"),
            "melisma_syllables": m.get("melisma_syllables"),
            "range": stats.get("orig_range"),
            "median": stats.get("orig_median"),
            "syllables": [
                {"i": row.get("i"), "text": row.get("text"), "pitch": row.get("orig")}
                for row in m.get("syllables") or []
            ],
            "slot_pitches": slot_pitches,
            "hint": (
                "slot_pitches 是逐个音符槽的现有音高（MIDI）。"
                "要用 notes 就照它改，个数必须等于一个音节一个音高或一个槽一个音高。"
            ),
        }

    # ---- 跑 CLI 子进程 ----
    def _run(self, kind: str, params: dict[str, Any], what: str) -> Any:
        from ..gui.jobs import JobError

        cleaned = {k: v for k, v in params.items() if v is not None}
        try:
            job = self.manager.submit(kind, cleaned)
        except (JobError, KeyError) as exc:
            raise ToolError(f"{what}启动失败：{exc}") from exc

        deadline = time.time() + self.timeout_s
        stage = ""
        while not job.finished:
            if job.stage != stage:
                stage = job.stage
                self.emit({"type": "status", "text": f"{what}：{stage}"})
            if time.time() > deadline:
                self.manager.cancel(job.id)
                raise ToolError(f"{what}超时（{self.timeout_s:.0f}s），先手动跑一次试试")
            time.sleep(POLL_S)

        if job.status != "done":
            reason = job.error or job.status
            tail = _tail(job)
            raise ToolError(f"{what}失败：{reason}{('。' + tail) if tail else ''}")
        if job.result is None:
            raise ToolError(f"{what}没有返回结果（子进程的 stdout 不是 JSON）")
        return job.result


def _tail(job: Any, limit: int = 400) -> str:
    """从任务的日志尾巴里捞一句人话，报错时带上。"""
    try:
        entries = job.snapshot(0, full=True).get("log") or []
    except Exception:                                   # noqa: BLE001 —— 日志不是关键路径
        return ""
    lines = [e.get("text", "") for e in entries if e.get("stream") in ("stderr", "stdout")]
    text = " ".join(lines[-6:]).strip()
    if not text:
        return ""
    return text if len(text) <= limit else "…" + text[-limit:]
