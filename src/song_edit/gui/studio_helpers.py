"""Studio 纯辅助函数、默认算法包装器与核心数据类型。"""
from __future__ import annotations

from bisect import bisect_right
import copy
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default as email_default_policy
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
import unicodedata

import numpy as np

from .. import (
    asr,
    beautify,
    melody as melody_mod,
    midi_synth,
    mix as mix_mod,
    pipeline,
    separate as sep_mod,
    stem_midi as stem_midi_mod,
)
from ..runtime import REPO

logger = logging.getLogger(__name__)

DEFAULT_STUDIO_DIR = REPO / "outputs" / "studio"

HEAVY_KEYS = frozenset({
    "f0Orig",
    "f0Fixed",
    "waveform",
    "mel",
    "melFixed",
    "sentences",
    "sentencesOrig",
    "sentencesFixed",
    "notes",
    "musicProfile",
})


# --------------------------------------------------------------------------
# 零依赖 multipart/form-data 解析（不依赖 python-multipart）
# --------------------------------------------------------------------------
def parse_multipart_form(
    content_type: str,
    body: bytes,
) -> Tuple[Dict[str, str], Dict[str, Tuple[str, bytes]]]:
    """用标准库 email.parser 解析 multipart/form-data，返回 (fields, files)。"""
    ct = (content_type or "").strip()
    if "multipart/form-data" not in ct.lower():
        return {}, {}
    raw = f"Content-Type: {ct}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw)
    if not msg.is_multipart():
        return {}, {}

    fields: Dict[str, str] = {}
    files: Dict[str, Tuple[str, bytes]] = {}
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[str(name)] = (str(filename), payload)
        else:
            charset = part.get_content_charset() or "utf-8"
            fields[str(name)] = payload.decode(charset, errors="replace")
    return fields, files


def _filename_stem(filename: Optional[str], fallback: str = "未命名") -> str:
    raw = (filename or fallback).replace("\\", "/").split("/")[-1].strip()
    return Path(raw).stem.strip() or fallback


def _slug_from_name(name: str, max_len: int = 48) -> str:
    text = unicodedata.normalize("NFKC", name or "")
    text = re.sub(r"[^\w\-]+", "_", text, flags=re.UNICODE)
    text = re.sub(r"_+", "_", text).strip("._-")
    return (text[:max_len].rstrip("._-") or "未命名") if text else "未命名"


def parse_bpm(raw: Optional[str]) -> Optional[float]:
    if raw is None or str(raw).strip() == "":
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid bpm") from exc
    if not (40.0 <= val <= 240.0):
        raise ValueError("bpm must be between 40 and 240")
    return val


def parse_time_signature(raw: Optional[str]) -> str:
    val = (raw or "4/4").strip() or "4/4"
    if "/" not in val:
        raise ValueError("time_signature must look like 4/4")
    a, b = val.split("/", 1)
    if not a.isdigit() or not b.isdigit():
        raise ValueError("time_signature must look like 4/4")
    return f"{int(a)}/{int(b)}"


def find_demo_wav() -> Optional[Path]:
    candidates = []
    env_demo = os.environ.get("SONG_EDIT_DEMO_WAV")
    if env_demo:
        candidates.append(Path(env_demo).expanduser())
    candidates.extend([
        REPO / "example" / "audio.wav",
        REPO.parent / "song-beautify-demo" / "demo" / "server" / "assets" / "demo.wav",
    ])
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    return None


def _word_time_mapper(song: Dict[str, Any], current_sentences: Any, *, inverse: bool = False) -> Callable[[float], float]:
    """按歌词对应关系构造从原始时间到当前编辑时间的映射。"""
    original = song.get("sentencesOrig") or song.get("sentences") or []
    pairs = [
        (a, b)
        for src, dst in zip(original, current_sentences)
        for a, b in zip(src.get("words", []), dst.get("words", []))
    ]
    if inverse:
        pairs = [(b, a) for a, b in pairs]
    pairs.sort(key=lambda pair: (pair[0]["start"], pair[0]["end"]))
    starts = [a["start"] for a, _ in pairs]

    def mapped(t: float) -> float:
        # 与前端 timeMap.ts 相同，字内、字间线性映射，首尾沿用最近端点偏移。
        if not pairs:
            return t
        i = bisect_right(starts, t) - 1
        if i < 0:
            return t + pairs[0][1]["start"] - starts[0]
        a, b = pairs[i]
        if t <= a["end"]:
            return float(np.interp(t, [a["start"], a["end"]], [b["start"], b["end"]]))
        if i + 1 == len(pairs):
            return t + b["end"] - a["end"]
        c, d = pairs[i + 1]
        return float(np.interp(t, [a["end"], c["start"]], [b["end"], d["start"]]))

    return mapped


def _map_chord_times(chords: Dict[str, Any], mapped: Callable[[float], float]) -> None:
    for seg in chords.get("segments", []):
        for key in ("start", "end"):
            seg[key] = round(mapped(seg[key]), 4)


def _arrange_timeline(
    song: Dict[str, Any],
    tmp_dir: Path,
    grid_path: Path,
    chords_path: Optional[Path] = None,
) -> Tuple[Path, Optional[Path]]:
    """只为本次推理映射节拍和和弦，保留磁盘上的原始时间坐标。"""
    if not song.get("sentencesFixed") or not grid_path.is_file():
        return grid_path, chords_path
    mapped = _word_time_mapper(song, song["sentencesFixed"])
    grid = json.loads(grid_path.read_text(encoding="utf-8"))
    for key in ("beats", "downbeats"):
        grid[key] = [round(mapped(t), 4) for t in grid.get(key, [])]
    if "duration_s" in grid:
        grid["duration_s"] = round(mapped(grid["duration_s"]), 4)
    grid_path = tmp_dir / "beat_grid.json"
    grid_path.write_text(json.dumps(grid), encoding="utf-8")
    if chords_path is not None:
        chords = json.loads(chords_path.read_text(encoding="utf-8"))
        _map_chord_times(chords, mapped)
        chords_path = tmp_dir / "chords.json"
        chords_path.write_text(json.dumps(chords), encoding="utf-8")
    return grid_path, chords_path


def sentences_to_timeline(sentences: Sequence[Dict[str, Any]], duration_s: float) -> Dict[str, Any]:
    """把前端 Sentence[] 转换成 Agent SegmentTools 所需的 timeline 结构。"""
    words_flat: List[Dict[str, Any]] = []
    sents_norm: List[Dict[str, Any]] = []
    w_idx = 0
    for s_i, s in enumerate(sentences or []):
        s_idx = int(s.get("index", s_i))
        sents_norm.append({
            "index": s_idx,
            "text": str(s.get("text") or ""),
            "start": float(s.get("start", 0.0)),
            "end": float(s.get("end", 0.0)),
        })
        for w in s.get("words") or []:
            words_flat.append({
                "index": w_idx,
                "text": str(w.get("text") or ""),
                "start": float(w.get("start", 0.0)),
                "end": float(w.get("end", 0.0)),
                "sentence": s_idx,
            })
            w_idx += 1
    return {
        "duration_s": float(duration_s),
        "sentences": sents_norm,
        "words": words_flat,
    }


def _rewrite_sentences_for_lyric_edit(
    sentences: Sequence[Dict[str, Any]],
    start: float,
    end: float,
    gen_lines: Sequence[str],
) -> List[Dict[str, Any]]:
    """把 [start, end] 区间内重叠的歌词更新为改词后的新文本，方便谱面和侧栏回显。"""
    updated = copy.deepcopy(list(sentences))
    gen_text = " / ".join(line.strip() for line in gen_lines if line.strip())
    if not gen_text:
        return updated

    hit_indices = [
        i for i, s in enumerate(updated)
        if float(s.get("end", 0.0)) > start + 0.05 and float(s.get("start", 0.0)) < end - 0.05
    ]
    if not hit_indices:
        return updated

    # 将每句新词尽量对应到命中的句子；若句数不同则合并到第一句并按时间均分字块
    def _chars_words(text: str, a: float, b: float) -> List[Dict[str, Any]]:
        chars = [ch for ch in text if not ch.isspace()]
        if not chars:
            return [{"text": text, "start": round(a, 4), "end": round(b, 4)}]
        step = max(0.01, (b - a) / len(chars))
        return [
            {"text": ch, "start": round(a + k * step, 4), "end": round(a + (k + 1) * step, 4)}
            for k, ch in enumerate(chars)
        ]

    if len(hit_indices) == len(gen_lines):
        for idx, new_line in zip(hit_indices, gen_lines):
            s = updated[idx]
            a, b = float(s["start"]), float(s["end"])
            s["text"] = new_line.strip()
            s["words"] = _chars_words(s["text"], a, b)
    else:
        first = updated[hit_indices[0]]
        a = float(first["start"])
        b = float(updated[hit_indices[-1]]["end"])
        first["text"] = gen_text
        first["end"] = b
        first["words"] = _chars_words(gen_text, a, b)
        for extra_idx in reversed(hit_indices[1:]):
            updated.pop(extra_idx)
        for k, s in enumerate(updated):
            s["index"] = k
    return updated


# --------------------------------------------------------------------------
# 默认算法操作集合（可整体依赖注入供单元测试 mock）
# --------------------------------------------------------------------------
def _default_separate_stems(wav_path: Path, stems_dir: Path, gpu: Optional[int]) -> Dict[str, Path]:
    problems = sep_mod.check_ready()
    if problems:
        return {}
    res = sep_mod.separate_tracks(wav_path, stems_dir, gpu=gpu)
    out: Dict[str, Path] = {}
    stems_attr = getattr(res, "stems", None) or {}
    if isinstance(stems_attr, dict) and stems_attr:
        for k, p in stems_attr.items():
            path = Path(p)
            if path.is_file():
                out[str(k)] = path
    else:
        if res.vocals.is_file():
            out["vocals"] = res.vocals
        if res.accompaniment.is_file():
            out["accompaniment"] = res.accompaniment
    return out


def _default_transcribe_stems_midi(
    stems_map: Dict[str, Path],
    stems_dir: Path,
    gpu: Optional[int],
) -> Dict[str, Path]:
    if not stems_map or stem_midi_mod.check_ready():
        return {}
    return stem_midi_mod.transcribe_stems(stems_map, stems_dir, gpu=gpu)


def _default_extract_lyrics(vocals_wav: Path, duration: float, gpu: Optional[int]) -> List[Dict[str, Any]]:
    problems = asr.check_ready()
    if problems:
        return [{
            "index": 0,
            "text": "（未识别）",
            "start": 0.0,
            "end": round(duration, 4),
            "words": [{"text": "（未识别）", "start": 0.0, "end": round(duration, 4)}],
        }]
    tl = asr.transcribe_timeline(vocals_wav, gpu=gpu)
    words_by_sent: Dict[int, List[Dict[str, Any]]] = {}
    for w in tl.get("words") or []:
        raw_sid = w.get("sentence")
        if raw_sid is None:
            continue
        sid = int(raw_sid)
        words_by_sent.setdefault(sid, []).append({
            "text": str(w.get("text") or ""),
            "start": round(float(w.get("start", 0.0)), 4),
            "end": round(float(w.get("end", 0.0)), 4),
        })
    sentences: List[Dict[str, Any]] = []
    for i, s in enumerate(tl.get("sentences") or []):
        sid = int(s.get("index", i))
        a = round(float(s.get("start", 0.0)), 4)
        b = round(float(s.get("end", a)), 4)
        text = str(s.get("text") or "").strip()
        wlist = words_by_sent.get(sid) or ([{"text": text, "start": a, "end": b}] if text else [])
        if text or wlist:
            sentences.append({
                "index": len(sentences),
                "text": text or "".join(x["text"] for x in wlist),
                "start": a,
                "end": b,
                "words": wlist,
            })
    if not sentences:
        sentences = [{
            "index": 0,
            "text": "（未识别）",
            "start": 0.0,
            "end": round(duration, 4),
            "words": [{"text": "（未识别）", "start": 0.0, "end": round(duration, 4)}],
        }]
    return sentences


def _default_extract_f0_notes(vocals_wav: Path, work_dir: Path, gpu: Optional[int]) -> Dict[str, Any]:
    return beautify.extract_f0_and_notes(vocals_wav, work_dir, gpu=gpu)


def _default_detect_issues(
    vocals_wav: Path,
    work_dir: Path,
    sentences: Sequence[Dict[str, Any]],
    bpm: Optional[float],
    detect_mode: str,
    gpu: Optional[int],
) -> Tuple[List[Dict[str, Any]], float]:
    return beautify.detect_issues(
        vocals_wav, work_dir, sentences, bpm=bpm, detect_mode=detect_mode, gpu=gpu
    )


def _default_apply_fix(
    vocals_wav: Path,
    work_dir: Path,
    issues: Sequence[Dict[str, Any]],
    sentences: Sequence[Dict[str, Any]],
    gpu: Optional[int],
) -> Dict[str, Any]:
    return beautify.apply_beautify_fix(vocals_wav, work_dir, issues, sentences, gpu=gpu)


def _default_edit_lyric(
    vocals_wav: Path,
    start: float,
    end: float,
    ref_lines: Sequence[str],
    gen_lines: Sequence[str],
    out_dir: Path,
    gpu: Optional[int],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "vocals_edited.wav"
    res = pipeline.edit_vocals(
        vocals_path=vocals_wav,
        start=start,
        end=end,
        ref_text="|".join(ref_lines),
        gen_text="|".join(gen_lines),
        out_path=out_wav,
        workdir=out_dir / "work",
        gpu=gpu,
    )
    return Path(res.output_path or out_wav)


def _default_edit_melody(
    vocals_wav: Path,
    start: float,
    end: float,
    melody_cfg: Dict[str, Any],
    out_dir: Path,
    gpu: Optional[int],
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_wav = out_dir / "vocals_melody.wav"
    mode = str(melody_cfg["mode"])
    if mode == "transpose":
        plan = melody_mod.MelodyPlan.transpose(int(melody_cfg["transpose"]))
    elif mode == "invert":
        plan = melody_mod.MelodyPlan.invert()
    elif mode == "retrograde":
        plan = melody_mod.MelodyPlan.retrograde()
    elif mode == "notes":
        plan = melody_mod.MelodyPlan.notes([int(x) for x in melody_cfg["notes"]])
    else:
        raise ValueError(f"不支持的旋律模式：{mode}")
    backend = str(melody_cfg.get("backend") or pipeline.default_melody_backend(mode)).strip().lower()
    f0_path = melody_cfg.get("_f0_path")
    res = pipeline.edit_melody(
        vocals_path=vocals_wav,
        start=start,
        end=end,
        plan=plan,
        out_path=out_wav,
        workdir=out_dir / "work",
        gpu=gpu,
        backend=backend,
        f0_path=Path(f0_path) if f0_path else None,
    )
    manifest = getattr(res, "manifest", None) or {}
    meta = {
        "backend": str(manifest.get("backend") or backend),
        "model_name": str((manifest.get("model") or {}).get("name") or ""),
        "f0_fixed": (manifest.get("artifacts") or {}).get("f0_fixed"),
        "warnings": list(getattr(res, "warnings", None) or []),
    }
    try:
        (out_dir / "melody_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:
        logger.debug("写入 melody_meta.json 失败：%s", exc)
    return Path(res.output_path or out_wav)


def _default_mix_stems(
    orig_vocals: Path,
    edited_vocals: Path,
    accompaniment: Path,
    out_wav: Path,
    *,
    mode: str = "stems",
    vocal_gain: float = 0.0,
    accomp_gain: float = 0.0,
    original_mix: Optional[Path] = None,
) -> Path:
    mix_mod.mix_back(
        original_mix_path=original_mix,
        vocals_original_path=orig_vocals,
        vocals_edited_path=edited_vocals,
        out_path=out_wav,
        accompaniment_path=accompaniment,
        mode=mode,
        vocal_gain_db=vocal_gain,
        accompaniment_gain_db=accomp_gain,
    )
    return Path(out_wav)


def _default_apply_technique(
    vocals_wav: Path,
    work_dir: Path,
    *,
    start: float,
    end: float,
    technique: str,
    mode: Optional[str] = None,
    strength: float = 0.65,
    rate_hz: float = 5.4,
    semitones: float = 1.8,
    f0_path: Optional[Path] = None,
    gpu: Optional[int] = None,
) -> Dict[str, Any]:
    return beautify.apply_region_technique(
        vocals_wav,
        work_dir,
        start=start,
        end=end,
        technique=technique,
        mode=mode,
        strength=strength,
        rate_hz=rate_hz,
        semitones=semitones,
        f0_path=f0_path,
        gpu=gpu,
    )


def _default_apply_stretch(
    vocals_wav: Path,
    work_dir: Path,
    *,
    start: float,
    end: float,
    delta_sec: float,
    accompaniment_wav: Optional[Path] = None,
    sync_accompaniment: bool = True,
    protect_consonant: bool = True,
    f0_path: Optional[Path] = None,
    sentences: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    return beautify.apply_wsola_stretch(
        vocals_wav,
        work_dir,
        start=start,
        end=end,
        delta_sec=delta_sec,
        accompaniment_wav=accompaniment_wav,
        sync_accompaniment=sync_accompaniment,
        protect_consonant=protect_consonant,
        f0_path=f0_path,
        sentences=sentences,
    )


def _default_render_midi_accompaniment(
    accompaniment_wav: Path,
    out_wav: Path,
    *,
    notes: Sequence[Mapping[str, Any]],
    instrument: str = "piano",
    blend_mode: str = "layer",
    gain_db: float = -3.0,
    reverb: float = 0.2,
    region: Optional[Sequence[float]] = None,
    orig_stem_wav: Optional[Path] = None,
    synth_out_wav: Optional[Path] = None,
) -> Dict[str, Any]:
    return midi_synth.render_and_blend_accompaniment(
        accompaniment_wav,
        out_wav,
        notes=notes,
        instrument=instrument,
        blend_mode=blend_mode,
        gain_db=gain_db,
        reverb=reverb,
        region=region,
        orig_stem_wav=orig_stem_wav,
        synth_out_wav=synth_out_wav,
    )


@dataclass
class StudioOps:
    separate_instruments: Callable[..., Dict[str, Path]] = sep_mod.separate_instrumental_stems
    separate_stems: Callable[..., Dict[str, Path]] = _default_separate_stems
    transcribe_stems_midi: Callable[..., Dict[str, Path]] = _default_transcribe_stems_midi
    extract_lyrics: Callable[..., List[Dict[str, Any]]] = _default_extract_lyrics
    extract_f0_notes: Callable[..., Dict[str, Any]] = _default_extract_f0_notes
    detect_issues: Callable[..., Tuple[List[Dict[str, Any]], float]] = _default_detect_issues
    apply_fix: Callable[..., Dict[str, Any]] = _default_apply_fix
    apply_technique: Callable[..., Dict[str, Any]] = _default_apply_technique
    apply_stretch: Callable[..., Dict[str, Any]] = _default_apply_stretch
    edit_lyric: Callable[..., Path] = _default_edit_lyric
    edit_melody: Callable[..., Path] = _default_edit_melody
    mix_stems: Callable[..., Path] = _default_mix_stems
    render_midi_accompaniment: Callable[..., Dict[str, Any]] = _default_render_midi_accompaniment


class _JobCancelled(Exception):
    """内部控制异常：任务已被用户终止，不再写盘或发布新版本。"""
