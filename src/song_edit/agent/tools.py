"""模型能调用的两个只读工具：自动识别、分析谱面。

它们不走自己的推理路径，而是 submit 到 GUI 的同一个任务队列、跑同一条
CLI 子进程——用户点「自动识别」和模型调 get_lyrics 是同一件事，
行为不会漂移，日志也看得见。

一次 ASR 冷启动要几十秒（4.4G 模型每次重新加载），而模型很容易在同一个
回合里把同一个工具调两遍，所以结果按 (文件, 起, 止) 记忆在进程里。
缓存放在 app.state 上，跨轮对话复用；不落盘，重启就没了。
"""
from __future__ import annotations

import time
from typing import Any, Callable

CACHE_LIMIT = 16
DEFAULT_TIMEOUT_S = 600.0
POLL_S = 0.4


class ToolError(RuntimeError):
    """工具执行失败。message 会作为工具结果回给模型。"""


class SegmentTools:
    """绑定在一个区间上的工具集。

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
        start: float,
        end: float,
        gpu: int | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        cache: dict[tuple, Any] | None = None,
        emit: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.manager = manager
        self.path = str(path)
        self.start = round(float(start), 3)
        self.end = round(float(end), 3)
        self.gpu = gpu
        self.timeout_s = timeout_s
        self.cache = cache if cache is not None else {}
        self.emit = emit or (lambda _ev: None)

        self._score: dict | None = None
        self._lines: list[str] | None = None
        # 失败也记住：谱面分析炸了，模型重试三次会白等三个一分钟
        self._score_error: str | None = None
        self._lines_error: str | None = None

    # ---- 元信息 ----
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
        if name == "get_lyrics":
            return self.lyrics()
        if name == "get_score":
            return self.score_summary()
        raise ToolError(f"没有这个工具：{name}")

    def cached_lines(self) -> list[str] | None:
        return self._lines if self._lines is not None else self._cached("lines")

    def cached_score(self) -> dict | None:
        return self._score if self._score is not None else self._cached("score")

    # ---- 自动识别 ----
    def lyrics(self) -> dict[str, Any]:
        if self._lines is None:
            hit = self._cached("lines")
            if hit is not None:
                self._lines = list(hit)
            elif self._lines_error:
                raise ToolError(self._lines_error)
            else:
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
