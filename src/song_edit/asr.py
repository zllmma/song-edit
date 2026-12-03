"""语音识别：把一段人声转成文字，填进「原词」框。

走 `envs/asr` 的子进程（FireRedASR2S，py3.11 + torch 2.10），和别的模型
一样不 import 进主进程——主包保持 torch-free。

开 VAD + ASR + PUNC：标点模型给出「我愿变成童话里，你爱的那个天使，……」
这种带逗号的文本，正好对应歌词的分句，所以 lines_of() 按标点拆成一行一句。
LID（语种识别）仍关着——输入本来就是中文人声。

标点模型缺失时会自动降级成 --no-punc，结果就退化成整段一行。
"""
from __future__ import annotations

import json
import logging
import re
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import audio, workspace

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
ENV_PYTHON = REPO / "envs" / "asr" / ".venv" / "bin" / "python"
LIB_DIR = REPO / "libs" / "FireRedASR2S"
WORKER = REPO / "workers" / "transcribe.py"
MODELS = LIB_DIR / "pretrained_models"
PUNC_MODEL = MODELS / "FireRedPunc"

# FireRedASR2 期望 16kHz 单声道
ASR_SR = 16000
DEFAULT_TIMEOUT_S = 900.0
TIMELINE_VERSION = 1

_IGNORE_TOKENS = frozenset({"<blank>", "<sil>", "<s>", "</s>"})
_PROGRESS_ENV = "SONG_EDIT_PROGRESS"


def _progress(stage: str, pct: float, msg: str = "") -> None:
    if not os.environ.get(_PROGRESS_ENV):
        return
    payload: dict[str, Any] = {"stage": stage, "pct": round(float(pct), 4)}
    if msg:
        payload["msg"] = msg
    print("@@progress " + json.dumps(payload, ensure_ascii=False), file=sys.stderr, flush=True)


class AsrError(RuntimeError):
    """识别失败。消息直接面向用户。"""


def check_ready() -> list[str]:
    """返回问题列表，空表示可用。"""
    problems: list[str] = []
    if not ENV_PYTHON.is_file():
        problems.append(f"缺少环境：{ENV_PYTHON}（运行 envs/install.sh asr）")
    if not WORKER.is_file():
        problems.append(f"缺少 worker：{WORKER}")
    if not LIB_DIR.is_dir():
        problems.append(f"缺少上游代码：{LIB_DIR}（scripts/libs.py sync）")
    for rel in ("FireRedASR2-AED", "FireRedVAD/VAD"):
        if not (MODELS / rel).is_dir():
            problems.append(f"缺少权重：{MODELS / rel}")
    return problems


def has_punctuation_model() -> bool:
    """标点模型在不在。没有也能识别，只是结果不带标点。"""
    return (PUNC_MODEL / "configuration.json").is_file()


def _prepare_segment(
    vocals_path: str | Path,
    start: float,
    end: float,
    out_path: Path,
) -> dict:
    """切出区间、转成 16k 单声道、存成 PCM_16。"""
    source = Path(vocals_path)
    if not source.is_file():
        raise AsrError(f"输入音频不存在：{source}")

    clip = audio.load(source)
    if end <= start:
        raise AsrError("区间终点必须大于起点")
    if start < 0 or end > clip.duration + 0.01:
        raise AsrError(f"区间 {start:.2f}–{end:.2f}s 超出文件时长 {clip.duration:.2f}s")

    seg = audio.to_mono(audio.slice_clip(clip, start, end))
    if seg.sr != ASR_SR:
        seg = audio.resample(seg, ASR_SR)
    audio.save(out_path, seg, subtype="PCM_16")
    return {"duration_s": round(seg.duration, 3), "sr": seg.sr}


def transcribe_segment(
    vocals_path: str | Path,
    start: float,
    end: float,
    *,
    gpu: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict:
    """识别 [start, end) 这段人声，返回 {text, sentences, ...}。"""
    problems = check_ready()
    if problems:
        raise AsrError("ASR 环境未就绪：\n  " + "\n  ".join(problems))

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="song_edit_asr_") as tmp:
        wav = Path(tmp) / "segment.wav"
        out = Path(tmp) / "result.json"
        info = _prepare_segment(vocals_path, start, end, wav)

        env = os.environ.copy()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        # 模型是每次子进程现加载的（4.4GB，约 35 秒），先说一声，
        # 否则界面会安静一分钟不知道在干嘛
        print("正在加载 ASR 模型（首次约 35 秒）…", file=sys.stderr, flush=True)

        # cwd 必须是库根：配置里的模型路径是相对 libs/FireRedASR2S 的
        cmd = [str(ENV_PYTHON), str(WORKER), str(wav), "--out", str(out)]
        if not has_punctuation_model():
            cmd.append("--no-punc")
        try:
            proc = subprocess.run(
                cmd, cwd=str(LIB_DIR), env=env,
                capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise AsrError(f"识别超时（{timeout_s:.0f}s）") from exc

        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1500:]
            raise AsrError(f"识别失败（退出码 {proc.returncode}）：\n{tail}")
        if not out.is_file():
            raise AsrError("worker 没有产出结果文件")

        result = json.loads(out.read_text(encoding="utf-8"))

    result["punctuated"] = has_punctuation_model()
    result["lines"] = lines_of(result)
    result["interval"] = [round(float(start), 3), round(float(end), 3)]
    result["input_s"] = info["duration_s"]
    result["elapsed_s"] = round(time.time() - t0, 2)
    log.info("识别完成：%.1fs 音频，%.1fs 耗时，%d 句",
             info["duration_s"], result["elapsed_s"], len(result.get("sentences") or []))
    return result


# 断句用的标点。顿号不算——那是并列词，拆开反而碎了
_SPLIT_RE = re.compile(r"[，。！？；,.!?;]+")


def lines_of(result: dict) -> list[str]:
    """拆成「每行一句」，给前端直接填进 textarea。

    标点模型给的是「我愿变成童话里，你爱的那个天使，……」这种，逗号正好
    对应歌词的分句。拆完把标点去掉——原词是用来跟唱词对照的，标点没用。
    """
    sentences = [s.get("text", "").strip() for s in result.get("sentences") or []]
    if not sentences:
        sentences = [(result.get("text") or "").strip()]

    out: list[str] = []
    for sentence in sentences:
        if not sentence:
            continue
        out.extend(part.strip() for part in _SPLIT_RE.split(sentence) if part.strip())
    return out


# --------------------------------------------------------------------------
# 整曲字级时间轴：缓存 + DSP 尾音修正 + 构建
# --------------------------------------------------------------------------
def timeline_cache_path(vocals_path: str | Path) -> Path:
    """按人声文件内容 sha8 定位缓存路径；不创建目录，避免读缓存未命中留空目录。"""
    return workspace.OUTPUTS / "cache" / "asr" / workspace.sha8(vocals_path) / "timeline.json"


def load_cached_timeline(vocals_path: str | Path) -> dict | None:
    """读取已缓存的整曲时间轴；不存在、损坏或版本不匹配则返回 None。"""
    source = Path(vocals_path)
    if not source.is_file():
        return None
    cache_file = timeline_cache_path(source)
    if not cache_file.is_file():
        return None
    try:
        data = json.loads(cache_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict) or data.get("version") != TIMELINE_VERSION:
        return None
    return data


def save_timeline_cache(vocals_path: str | Path, timeline: dict) -> Path:
    """原子写入时间轴缓存。"""
    cache_file = timeline_cache_path(vocals_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_file.with_name(f".{cache_file.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(timeline, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(cache_file)
    return cache_file


def _frame_peaks(clip: audio.Clip, frame_s: float) -> np.ndarray:
    """按固定帧长统计各帧绝对峰值，与 audio.voiced_bounds 口径一致。"""
    if len(clip) == 0:
        return np.zeros(0, dtype=np.float32)
    frame = max(1, int(frame_s * clip.sr))
    mono = np.abs(clip.samples).max(axis=1)
    n_frames = (len(mono) + frame - 1) // frame
    padded = np.zeros(n_frames * frame, dtype=np.float32)
    padded[: len(mono)] = mono
    return padded.reshape(n_frames, frame).max(axis=1)


def _norm_vad_segments(vad_segments: list[Any], duration: float) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for seg in vad_segments or []:
        if isinstance(seg, dict):
            s = float(seg.get("start", 0.0))
            e = float(seg.get("end", 0.0))
        else:
            s = float(seg[0])
            e = float(seg[1])
        s = max(0.0, min(duration, s))
        e = max(s, min(duration, e))
        if e > s:
            out.append((s, e))
    out.sort()
    return out


def _match_vad(
    start: float,
    end: float,
    vads: list[tuple[float, float]],
    duration: float,
) -> tuple[int, tuple[float, float]]:
    if not vads:
        return -1, (0.0, duration)
    best_idx = 0
    best_overlap = -1.0
    for idx, (vs, ve) in enumerate(vads):
        ov = min(end, ve) - max(start, vs)
        if ov > best_overlap:
            best_overlap = ov
            best_idx = idx
    if best_overlap > 0.0:
        return best_idx, vads[best_idx]
    mid = (start + end) * 0.5
    best_idx = min(
        range(len(vads)),
        key=lambda idx: 0.0 if vads[idx][0] <= mid <= vads[idx][1]
        else min(abs(mid - vads[idx][0]), abs(mid - vads[idx][1])),
    )
    return best_idx, vads[best_idx]


def refine_word_boundaries(
    clip: audio.Clip,
    words: list[dict],
    vad_segments: list[dict],
    *,
    threshold_db: float = -40.0,
    frame_s: float = 0.02,
    head_pad_s: float = 0.02,
    tail_pad_s: float = 0.03,
    bridge_frames: int = 2,
) -> list[dict]:
    """用人声帧峰值包络修正 CTC 字边界，避免长拖音或尾音被过早截断。"""
    if not words:
        return []

    duration = float(clip.duration)
    peaks = _frame_peaks(clip, frame_s)
    n_frames = len(peaks)
    thr = 10.0 ** (threshold_db / 20.0)
    vads = _norm_vad_segments(vad_segments, duration)

    normalized: list[dict] = []
    for w in words:
        rs = w.get("raw_start", w.get("start", 0.0))
        re_ = w.get("raw_end", w.get("end", rs))
        raw_start = max(0.0, min(duration, float(rs)))
        raw_end = max(raw_start, min(duration, float(re_)))
        item = {
            "text": str(w.get("text", "")),
            "raw_start": raw_start,
            "raw_end": raw_end,
        }
        if w.get("estimated"):
            item["estimated"] = True
        normalized.append(item)

    normalized.sort(key=lambda w: (w["raw_start"], w["raw_end"]))

    refined: list[dict] = []
    prev_end = 0.0
    for i, w in enumerate(normalized):
        raw_start = w["raw_start"]
        raw_end = w["raw_end"]
        vad_idx, (vad_s, vad_e) = _match_vad(raw_start, raw_end, vads, duration)

        if i + 1 < len(normalized):
            next_raw_start = normalized[i + 1]["raw_start"]
            next_vad_idx, _ = _match_vad(
                next_raw_start, normalized[i + 1]["raw_end"], vads, duration,
            )
            limit = min(duration, next_raw_start)
            if vads and (next_vad_idx != vad_idx or next_raw_start > vad_e + 0.15):
                limit = min(limit, vad_e + 0.15)
        else:
            limit = min(duration, vad_e + 0.15) if vads else duration
        limit = max(raw_end, limit)

        # 起点只往前适度垫气口，不越过前字终点，也不晚于 raw_start
        low_bound = max(0.0, prev_end, min(raw_start, vad_s - head_pad_s))
        if low_bound > raw_start:
            low_bound = raw_start
        start = min(raw_start, max(low_bound, raw_start - head_pad_s))

        # 终点从 raw_end 起向 limit 扫描真实发声衰减位置
        end = raw_end
        if n_frames > 0 and limit > raw_end:
            f0 = max(0, min(n_frames - 1, int(raw_end / frame_s)))
            f_lim = min(n_frames, int(np.ceil(limit / frame_s)))
            last_loud: int | None = None
            quiet_run = 0
            for f in range(f0, f_lim):
                if peaks[f] > thr:
                    last_loud = f
                    quiet_run = 0
                else:
                    quiet_run += 1
                    if quiet_run >= max(1, bridge_frames):
                        break
            if last_loud is not None and (last_loud + 1) * frame_s > raw_end:
                end = min(limit, max(raw_end, (last_loud + 1) * frame_s + tail_pad_s))

        end = max(raw_end, min(duration, end))
        prev_end = end

        entry: dict[str, Any] = {
            "index": i,
            "text": w["text"],
            "start": round(start, 3),
            "end": round(end, 3),
            "raw_start": round(raw_start, 3),
            "raw_end": round(raw_end, 3),
        }
        if w.get("estimated"):
            entry["estimated"] = True
        refined.append(entry)
    return refined


_EXTRA_PUNCT_RE = re.compile(r"[、：“”‘’（）()《》【】\"']+")


def _strip_clause_punct(text: str) -> str:
    return _EXTRA_PUNCT_RE.sub("", text).strip()


def _fallback_words_from_sentences(
    raw_sentences: list[dict],
    duration: float,
) -> list[dict]:
    """当 ASR 未返回 words 时，按各句时长对字符均分估算兜底字表。"""
    words: list[dict] = []
    n_sent = len(raw_sentences)
    for idx, sent in enumerate(raw_sentences):
        text = _SPLIT_RE.sub("", str(sent.get("text") or ""))
        chars = [ch for ch in text if not ch.isspace() and not _EXTRA_PUNCT_RE.fullmatch(ch)]
        if not chars:
            continue
        s_ms = sent.get("start_ms")
        e_ms = sent.get("end_ms")
        if s_ms is None or e_ms is None:
            s = (idx / max(1, n_sent)) * duration
            e = ((idx + 1) / max(1, n_sent)) * duration
        else:
            s = max(0.0, min(duration, float(s_ms) / 1000.0))
            e = max(s, min(duration, float(e_ms) / 1000.0))
        step = (e - s) / len(chars) if e > s else 0.0
        for j, ch in enumerate(chars):
            words.append({
                "text": ch,
                "start": s + j * step,
                "end": s + (j + 1) * step,
                "estimated": True,
            })
    return words


def _split_words_by_parts(
    words_subset: list[dict],
    parts: list[str],
    win_start: float,
    win_end: float,
) -> list[tuple[str, list[dict], float, float]]:
    """把同一原始句子内的词按各子句字数比例分配到拆分后的子句。"""
    if len(parts) == 1:
        return [(parts[0], words_subset, win_start, win_end)]

    weights = [max(1, len(re.sub(r"\s+", "", p))) for p in parts]
    total_w = sum(weights)
    span = max(0.0, win_end - win_start)

    if not words_subset:
        out = []
        cur = win_start
        for p, wt in zip(parts, weights):
            nxt = cur + span * (wt / total_w)
            out.append((p, [], cur, nxt))
            cur = nxt
        return out

    word_lens = [max(1, len(re.sub(r"\s+", "", w["text"]))) for w in words_subset]
    total_chars = sum(word_lens)
    out = []
    wi = 0
    acc_chars = 0
    acc_weight = 0
    cur_t = win_start
    for pi, (p, wt) in enumerate(zip(parts, weights)):
        acc_weight += wt
        nxt_t = win_start + span * (acc_weight / total_w)
        if pi == len(parts) - 1:
            chunk = words_subset[wi:]
            wi = len(words_subset)
        else:
            target = total_chars * (acc_weight / total_w)
            chunk = []
            while wi < len(words_subset):
                wlen = word_lens[wi]
                # 取下个词若更靠近目标切分点就带上
                if abs((acc_chars + wlen) - target) <= abs(acc_chars - target):
                    chunk.append(words_subset[wi])
                    acc_chars += wlen
                    wi += 1
                else:
                    break
        out.append((p, chunk, cur_t, nxt_t))
        cur_t = nxt_t
    return out


def build_timeline(
    raw: dict,
    clip: audio.Clip,
    *,
    threshold_db: float = -40.0,
    punctuated: bool = True,
    elapsed_s: float = 0.0,
) -> dict:
    """把 worker 原始识别输出整理成前端与缓存共用的整曲时间轴结构。"""
    duration = float(clip.duration)

    vad_pairs = _norm_vad_segments(
        [
            {"start": float(s) / 1000.0, "end": float(e) / 1000.0}
            for s, e in (raw.get("vad_segments_ms") or [])
        ],
        duration,
    )
    vad_segments = [{"start": round(s, 3), "end": round(e, 3)} for s, e in vad_pairs]

    raw_words: list[dict] = []
    for w in raw.get("words") or []:
        text = str(w.get("text") or "").strip()
        if not text or text in _IGNORE_TOKENS:
            continue
        if "start_ms" in w and "end_ms" in w:
            s = float(w["start_ms"]) / 1000.0
            e = float(w["end_ms"]) / 1000.0
        else:
            s = float(w.get("start", 0.0))
            e = float(w.get("end", s))
        raw_words.append({"text": text, "start": s, "end": e})

    raw_sentences = [
        s for s in (raw.get("sentences") or [])
        if str(s.get("text") or "").strip()
    ]
    if not raw_words and raw_sentences:
        raw_words = _fallback_words_from_sentences(raw_sentences, duration)

    refined_words = refine_word_boundaries(
        clip, raw_words, vad_segments, threshold_db=threshold_db,
    )

    # 1) 把每条 raw_sentence 拆成干净子句并按时间窗口归属 words
    sentences: list[dict] = []
    if raw_sentences:
        has_times = all(
            s.get("start_ms") is not None and s.get("end_ms") is not None
            for s in raw_sentences
        )
        sent_buckets: list[list[dict]] = [[] for _ in raw_sentences]
        if has_times and refined_words:
            windows = [
                (
                    max(0.0, float(s["start_ms"]) / 1000.0),
                    min(duration, float(s["end_ms"]) / 1000.0),
                )
                for s in raw_sentences
            ]
            cursor = 0
            for w in refined_words:
                mid = (w["raw_start"] + w["raw_end"]) * 0.5
                while cursor + 1 < len(windows) and mid > windows[cursor][1] + 0.05:
                    # 若下一个窗口更接近则推进，否则留在当前
                    d_cur = max(0.0, mid - windows[cursor][1])
                    d_nxt = max(0.0, windows[cursor + 1][0] - mid)
                    if d_nxt <= d_cur:
                        cursor += 1
                    else:
                        break
                sent_buckets[cursor].append(w)
        elif refined_words:
            # 句级时间戳缺失时，把全部字并入整段再按各子句字符比例分配
            all_parts: list[str] = []
            for s in raw_sentences:
                all_parts.extend(
                    p for p in (_strip_clause_punct(x) for x in _SPLIT_RE.split(str(s.get("text") or "")))
                    if p
                )
            if all_parts:
                for p, chunk, ws, we in _split_words_by_parts(
                    refined_words, all_parts, 0.0, duration,
                ):
                    idx = len(sentences)
                    for w in chunk:
                        w["sentence"] = idx
                    sentences.append({
                        "index": idx,
                        "text": p,
                        "start": round(chunk[0]["start"], 3) if chunk else round(ws, 3),
                        "end": round(chunk[-1]["end"], 3) if chunk else round(we, 3),
                        "word_start": chunk[0]["index"] if chunk else None,
                        "word_end": chunk[-1]["index"] if chunk else None,
                    })
                sent_buckets = []

        if sent_buckets:
            for s, words_in_s in zip(raw_sentences, sent_buckets):
                parts = [
                    p for p in (_strip_clause_punct(x) for x in _SPLIT_RE.split(str(s.get("text") or "")))
                    if p
                ]
                if not parts:
                    continue
                ws = (
                    max(0.0, float(s["start_ms"]) / 1000.0)
                    if s.get("start_ms") is not None
                    else (words_in_s[0]["start"] if words_in_s else 0.0)
                )
                we = (
                    min(duration, float(s["end_ms"]) / 1000.0)
                    if s.get("end_ms") is not None
                    else (words_in_s[-1]["end"] if words_in_s else duration)
                )
                for p, chunk, ps, pe in _split_words_by_parts(words_in_s, parts, ws, we):
                    idx = len(sentences)
                    for w in chunk:
                        w["sentence"] = idx
                    sentences.append({
                        "index": idx,
                        "text": p,
                        "start": round(chunk[0]["start"], 3) if chunk else round(ps, 3),
                        "end": round(chunk[-1]["end"], 3) if chunk else round(pe, 3),
                        "word_start": chunk[0]["index"] if chunk else None,
                        "word_end": chunk[-1]["index"] if chunk else None,
                    })

    # 2) 若句列表仍空但有 words（或反之），按 VAD 或整体兜底
    if not sentences and refined_words:
        if vad_segments:
            groups: dict[int, list[dict]] = {}
            for w in refined_words:
                mid = (w["start"] + w["end"]) * 0.5
                vi, _ = _match_vad(mid, mid, vad_pairs, duration)
                groups.setdefault(vi, []).append(w)
            for vi in sorted(groups):
                chunk = groups[vi]
                idx = len(sentences)
                for w in chunk:
                    w["sentence"] = idx
                sentences.append({
                    "index": idx,
                    "text": "".join(w["text"] for w in chunk),
                    "start": chunk[0]["start"],
                    "end": chunk[-1]["end"],
                    "word_start": chunk[0]["index"],
                    "word_end": chunk[-1]["index"],
                })
        else:
            for w in refined_words:
                w["sentence"] = 0
            sentences.append({
                "index": 0,
                "text": "".join(w["text"] for w in refined_words),
                "start": refined_words[0]["start"],
                "end": refined_words[-1]["end"],
                "word_start": refined_words[0]["index"],
                "word_end": refined_words[-1]["index"],
            })

    # 兜底未归属的字（若有）
    for w in refined_words:
        w.setdefault("sentence", None)

    return {
        "version": TIMELINE_VERSION,
        "backend": "firered-ctc",
        "duration_s": round(duration, 3),
        "punctuated": punctuated,
        "elapsed_s": round(float(elapsed_s), 2),
        "vad_segments": vad_segments,
        "sentences": sentences,
        "words": refined_words,
    }


def transcribe_timeline(
    vocals_path: str | Path,
    *,
    gpu: int | None = None,
    force: bool = False,
    batch_size: int = 4,
    threshold_db: float = -40.0,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict:
    """整首人声识别歌词与字级边界，并落盘缓存。"""
    source = Path(vocals_path)
    if not source.is_file():
        raise AsrError(f"输入音频不存在：{source}")

    if not force:
        cached = load_cached_timeline(source)
        if cached is not None:
            out = dict(cached)
            out["cached"] = True
            out["source"] = str(source.resolve())
            return out

    problems = check_ready()
    if problems:
        raise AsrError("ASR 环境未就绪：\n  " + "\n  ".join(problems))

    t0 = time.time()
    _progress("prepare", 0.05, "准备整曲音频")
    clip = audio.load(source)
    mono = audio.to_mono(clip)
    seg = audio.resample(mono, ASR_SR) if mono.sr != ASR_SR else mono

    with tempfile.TemporaryDirectory(prefix="song_edit_timeline_") as tmp:
        wav = Path(tmp) / "full.wav"
        out = Path(tmp) / "result.json"
        audio.save(wav, seg, subtype="PCM_16")

        env = os.environ.copy()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        _progress("asr", 0.20, "识别歌词与字边界（首次加载约 35 秒）")
        print("正在加载 ASR 模型并识别整曲（首次约 35 秒）…", file=sys.stderr, flush=True)

        cmd = [
            str(ENV_PYTHON), str(WORKER), str(wav),
            "--out", str(out),
            "--timestamps",
            "--batch-size", str(max(1, int(batch_size))),
        ]
        if not has_punctuation_model():
            cmd.append("--no-punc")
        try:
            proc = subprocess.run(
                cmd, cwd=str(LIB_DIR), env=env,
                capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise AsrError(f"整曲识别超时（{timeout_s:.0f}s）") from exc

        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1500:]
            raise AsrError(f"整曲识别失败（退出码 {proc.returncode}）：\n{tail}")
        if not out.is_file():
            raise AsrError("worker 没有产出结果文件")

        raw = json.loads(out.read_text(encoding="utf-8"))

    _progress("refine", 0.88, "修正尾音边界")
    elapsed = time.time() - t0
    timeline = build_timeline(
        raw,
        clip,
        threshold_db=threshold_db,
        punctuated=has_punctuation_model(),
        elapsed_s=elapsed,
    )
    timeline["source"] = str(source.resolve())
    save_timeline_cache(source, timeline)

    _progress("done", 1.0, "完成")
    result = dict(timeline)
    result["cached"] = False
    log.info(
        "整曲词轴完成：%.1fs 音频，%.1fs 耗时，%d 句 / %d 字",
        clip.duration, result["elapsed_s"],
        len(result["sentences"]), len(result["words"]),
    )
    return result
