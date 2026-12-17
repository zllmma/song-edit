"""Studio 核心业务层：歌曲持久化、multipart 解析、分轨/词轴/美化/改词/改旋律任务编排。"""
from __future__ import annotations

import asyncio
from bisect import bisect_right
import copy
from contextlib import ExitStack
import json
import os
import re
import shutil
import tempfile
import time
import traceback
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.parser import BytesParser
from email.policy import default as email_default_policy
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from .. import (
    arrange as arrange_mod,
    asr,
    audio as audio_mod,
    beautify,
    melody as melody_mod,
    midi_synth,
    mix as mix_mod,
    pipeline,
    separate as sep_mod,
    stem_midi as stem_midi_mod,
    structure,
)
from ..agent import profile as profile_mod
from . import versions

REPO = Path(__file__).resolve().parents[3]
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


def _word_time_mapper(song, current_sentences, *, inverse=False) -> Callable[[float], float]:
    """按歌词对应关系构造从原始时间到当前编辑时间的映射。"""
    original = song.get("sentencesOrig") or song.get("sentences") or []
    pairs = [(a, b) for src, dst in zip(original, current_sentences)
             for a, b in zip(src.get("words", []), dst.get("words", []))]
    if inverse:
        pairs = [(b, a) for a, b in pairs]
    pairs.sort(key=lambda pair: (pair[0]["start"], pair[0]["end"]))
    starts = [a["start"] for a, _ in pairs]

    def mapped(t):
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
        c, d = pairs[i+1]
        return float(np.interp(t, [a["end"], c["start"]], [b["end"], d["start"]]))

    return mapped


def _map_chord_times(chords, mapped):
    for seg in chords.get("segments", []):
        for key in ("start", "end"):
            seg[key] = round(mapped(seg[key]), 4)


def _arrange_timeline(song, tmp_dir, grid_path, chords_path=None):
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
    except OSError:
        pass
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


# --------------------------------------------------------------------------
# StudioManager：歌曲存储 + 异步任务调度
# --------------------------------------------------------------------------
class _JobCancelled(Exception):
    """内部控制异常：任务已被用户终止，不再写盘或发布新版本。"""


class StudioManager:
    def __init__(
        self,
        *,
        data_dir: Optional[Path] = None,
        ops: Optional[StudioOps] = None,
        default_gpu: Optional[int] = None,
    ) -> None:
        self.data_dir = (Path(data_dir) if data_dir is not None else DEFAULT_STUDIO_DIR).expanduser().resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.ops = ops or StudioOps()
        self.default_gpu = default_gpu

        self.songs: Dict[str, Dict[str, Any]] = {}
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._gpu_lock = asyncio.Lock()
        self._gpu_holder: Optional[str] = None
        self._load_existing()

    def _meta_path(self, song_id: str) -> Path:
        return self.data_dir / f"{song_id}.meta.json"

    def _load_existing(self) -> None:
        for path in self.data_dir.glob("*.meta.json"):
            try:
                song = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(song, dict) and song.get("id"):
                self.songs[str(song["id"])] = song

    def _save_song(self, song: Dict[str, Any]) -> None:
        slim = {k: v for k, v in song.items() if k not in HEAVY_KEYS}
        self._meta_path(song["id"]).write_text(
            json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        work = Path(song["work_dir"]) if song.get("work_dir") else self.data_dir / song["id"]
        work.mkdir(parents=True, exist_ok=True)
        if any(k in song for k in ("sentences", "sentencesOrig", "notes", "issues")):
            editor = {
                "sentences": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesOrig": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesFixed": song.get("sentencesFixed") or [],
                "notes": song.get("notes") or [],
                "duration": song.get("duration"),
                "issues": song.get("issues") or [],
            }
            (work / "editor.json").write_text(json.dumps(editor, ensure_ascii=False), encoding="utf-8")

    def hydrate(self, song: Dict[str, Any]) -> Dict[str, Any]:
        work = Path(song["work_dir"]) if song.get("work_dir") else self.data_dir / song["id"]
        if not work.is_dir():
            return song
        hop = beautify.HOP_SEC
        f0_path = work / "f0_orig.npy"
        if f0_path.is_file() and "f0Orig" not in song:
            song["f0Orig"] = {"hopSec": hop, "hz": np.load(f0_path, allow_pickle=False).astype(float).tolist()}
        fixed_f0 = work / "f0_fixed.npy"
        if fixed_f0.is_file():
            song["f0Fixed"] = {"hopSec": hop, "hz": np.load(fixed_f0, allow_pickle=False).astype(float).tolist()}
        elif song.get("f0Orig") and "f0Fixed" not in song:
            song["f0Fixed"] = {"hopSec": hop, "hz": list(song["f0Orig"]["hz"])}
        wf_path = work / "waveform.npy"
        if wf_path.is_file() and "waveform" not in song:
            song["waveform"] = np.load(wf_path, allow_pickle=False).astype(float).tolist()
        ed_path = work / "editor.json"
        if ed_path.is_file():
            try:
                ed = json.loads(ed_path.read_text(encoding="utf-8"))
                song.setdefault("sentences", ed.get("sentencesOrig") or ed.get("sentences") or [])
                if ed.get("sentencesOrig"):
                    song.setdefault("sentencesOrig", ed["sentencesOrig"])
                if ed.get("sentencesFixed"):
                    song["sentencesFixed"] = ed["sentencesFixed"]
                song.setdefault("notes", ed.get("notes") or [])
                if ed.get("duration") and not song.get("duration"):
                    song["duration"] = ed["duration"]
                if ed.get("issues") and not song.get("issues"):
                    song["issues"] = ed["issues"]
            except (OSError, json.JSONDecodeError):
                pass
        mel_path = work / "mel_u8.json"
        if mel_path.is_file() and "mel" not in song:
            try:
                song["mel"] = json.loads(mel_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return song

    def get_song(self, song_id: str) -> Optional[Dict[str, Any]]:
        song = self.songs.get(song_id)
        if song is None:
            mp = self._meta_path(song_id)
            if mp.is_file():
                try:
                    song = json.loads(mp.read_text(encoding="utf-8"))
                    self.songs[song_id] = song
                except (OSError, json.JSONDecodeError):
                    return None
        if song is None:
            return None
        return self.hydrate(song)

    def _new_song_id(self, filename: str) -> str:
        slug = _slug_from_name(_filename_stem(filename))
        for _ in range(8):
            sid = f"song_{slug}_{uuid.uuid4().hex[:6]}"
            if sid not in self.songs and not (self.data_dir / sid).exists() and not self._meta_path(sid).exists():
                return sid
        return f"song_{uuid.uuid4().hex[:10]}"

    def list_songs(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for mp in self.data_dir.glob("*.meta.json"):
            try:
                song = json.loads(mp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(song, dict) or not song.get("id"):
                continue
            sid = str(song["id"])
            work = Path(song.get("work_dir") or (self.data_dir / sid))
            if not ((work / "f0_orig.npy").is_file() or (work / "editor.json").is_file()):
                continue
            duration = song.get("duration")
            mtime = mp.stat().st_mtime
            items.append({
                "id": sid,
                "name": song.get("name") or sid,
                "duration": duration,
                "analyzed": bool(song.get("analyzed")),
                "issue_count": len(song.get("issues") or []),
                "pipeline": song.get("pipeline") or "audio",
                "updated_at": datetime.fromtimestamp(mtime, tz=timezone.utc).isoformat(),
            })
        items.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
        return items

    def create_song_bytes(
        self,
        filename: str,
        payload: bytes,
        *,
        bpm: Optional[float] = None,
        time_signature: str = "4/4",
    ) -> str:
        name = _filename_stem(filename)
        song_id = self._new_song_id(filename)
        work_dir = self.data_dir / song_id
        work_dir.mkdir(parents=True, exist_ok=True)
        suffix = Path(filename.replace("\\", "/").split("/")[-1]).suffix or ".wav"
        src_name = f"{_slug_from_name(name)}{suffix}"
        if src_name.lower() == "audio.wav":
            src_name = f"upload{suffix}"
        raw_path = work_dir / src_name
        raw_path.write_bytes(payload)
        song = {
            "id": song_id,
            "name": name,
            "wav_path": str(raw_path),
            "work_dir": str(work_dir),
            "bpm": bpm,
            "bpm_user_set": bpm is not None,
            "time_signature": time_signature,
            "analyzed": False,
            "issues": [],
            "stems": [],
            "sections": [],
            "pipeline": "audio",
        }
        self.songs[song_id] = song
        self._save_song(song)
        return song_id

    def create_demo_song(
        self,
        *,
        bpm: Optional[float] = None,
        time_signature: str = "4/4",
    ) -> str:
        demo_wav = find_demo_wav()
        if demo_wav is None:
            raise FileNotFoundError("未找到示例音频（可设置 SONG_EDIT_DEMO_WAV）")
        return self.create_song_bytes(
            "刻在我心底的名字（示例）.wav",
            demo_wav.read_bytes(),
            bpm=bpm,
            time_signature=time_signature,
        )

    def running_jobs_for(self, song_id: str) -> List[str]:
        return [
            jid for jid, j in self.jobs.items()
            if j.get("song_id") == song_id and j.get("status") == "running"
        ]

    def delete_song(self, song_id: str) -> bool:
        if self.running_jobs_for(song_id):
            raise RuntimeError("这首歌还在处理中，请等任务结束后再删除")
        mp = self._meta_path(song_id)
        song = self.songs.pop(song_id, None)
        if song is None and not mp.is_file():
            return False
        work = Path((song or {}).get("work_dir") or (self.data_dir / song_id))
        try:
            resolved = work.resolve()
            if resolved.exists() and (resolved == self.data_dir or self.data_dir in resolved.parents):
                shutil.rmtree(resolved, ignore_errors=True)
        except OSError:
            pass
        mp.unlink(missing_ok=True)
        return True

    def stem_file(self, song_id: str, stem_id: str, *, variant: str = "orig") -> Optional[Path]:
        song = self.get_song(song_id)
        if song is None:
            return None
        v = str(variant or "orig").strip().lower()
        sid = str(stem_id or "").strip()
        if not sid or "/" in sid or "\\" in sid or ".." in sid:
            return None
        work = Path(song["work_dir"])
        if v == "fixed":
            low = sid.lower()
            if low in ("vocals", "vocal"):
                p = self.active_vocals_path(song)
                return p if p.is_file() else None
            if low == "accompaniment":
                return self.accompaniment_path(song)
            fixed_cand = work / "fixed_stems" / f"{sid}.wav"
            if fixed_cand.is_file():
                return fixed_cand
            if (fixed_cand.parent / "separation.json").is_file():
                return None  # 新伴奏是完整替换，不能从原曲补入旧轨。
        for item in song.get("stems") or []:
            if item.get("id") == sid and item.get("path"):
                p = Path(item["path"])
                if p.is_file():
                    return p
        return None

    def _midi_source(self, song_id: str, stem_id: str, variant: str) -> Optional[Tuple[Path, Path]]:
        """从同一版本选取音频和转录缓存，保留手工 MIDI 覆盖。"""
        if stem_id.lower() in ("vocals", "vocal"):
            return None
        wav = self.stem_file(song_id, stem_id, variant=variant)
        if wav is None:
            return None
        if variant.strip().lower() == "fixed":
            work = Path(self.songs[song_id]["work_dir"])
            fixed = work / "fixed_stems"
            if (wav.parent == fixed or wav == work / "accompaniment_fixed.wav"
                    or stem_midi_mod.midi_json_path(fixed, stem_id).is_file()):
                return wav, fixed
        return wav, wav.parent

    def get_stem_midi(self, song_id: str, stem_id: str, *, variant: str = "orig") -> Optional[Dict[str, Any]]:
        source = self._midi_source(song_id, stem_id, variant)
        if source is None:
            return None
        wav, directory = source
        data = stem_midi_mod.load_stem_midi(directory, stem_id)
        if data is None:
            try:
                self.ops.transcribe_stems_midi({stem_id: wav}, directory, self.default_gpu)
            except Exception as exc:
                print(f"[studio] on-demand stem midi failed for {stem_id}: {exc}", flush=True)
                return None
            data = stem_midi_mod.load_stem_midi(directory, stem_id)
        if data is not None:
            data["midi_path"] = str(stem_midi_mod.midi_file_path(directory, stem_id))
        return data

    def stem_midi_download_path(self, song_id: str, stem_id: str, *, variant: str = "orig") -> Optional[Path]:
        source = self._midi_source(song_id, stem_id, variant)
        if source is None:
            return None
        mid = stem_midi_mod.midi_file_path(source[1], stem_id)
        if not mid.is_file():
            self.get_stem_midi(song_id, stem_id, variant=variant)
        return mid if mid.is_file() else None

    def active_vocals_path(self, song: Dict[str, Any]) -> Path:
        work = Path(song["work_dir"])
        fixed_vocals = work / "vocals_fixed.wav"
        if fixed_vocals.is_file():
            return fixed_vocals
        return self.orig_vocals_path(song)

    def orig_vocals_path(self, song: Dict[str, Any]) -> Path:
        vp = song.get("vocals_path")
        if vp and Path(vp).is_file():
            return Path(vp)
        work = Path(song["work_dir"])
        if (work / "audio.wav").is_file():
            return work / "audio.wav"
        return Path(song["wav_path"])

    def orig_accompaniment_path(self, song: Dict[str, Any]) -> Optional[Path]:
        ap = song.get("accompaniment_path")
        if ap and Path(ap).is_file():
            return Path(ap)
        return None

    def accompaniment_path(self, song: Dict[str, Any]) -> Optional[Path]:
        work = Path(song["work_dir"]) if song.get("work_dir") else None
        if work is not None:
            fixed_acc = work / "accompaniment_fixed.wav"
            if fixed_acc.is_file():
                return fixed_acc
        return self.orig_accompaniment_path(song)

    def get_mix_params(self, song: Dict[str, Any]) -> Dict[str, float]:
        mp = song.get("mix_params") or {}
        return {
            "vocal_gain": float(mp.get("vocal_gain", 0.0)),
            "accomp_gain": float(mp.get("accomp_gain", 0.0)),
        }

    def set_mix_params(self, song_id: str, vocal_gain: float, accomp_gain: float) -> Dict[str, float]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        params = {
            "vocal_gain": round(float(max(-24.0, min(24.0, vocal_gain))), 2),
            "accomp_gain": round(float(max(-24.0, min(24.0, accomp_gain))), 2),
        }
        song["mix_params"] = params
        self._save_song(song)
        return params

    def resolve_version_stems(
        self,
        song: Dict[str, Any],
        run_id: Optional[str] = None,
    ) -> Tuple[Path, Optional[Path]]:
        """解析指定版本（或当前版本）对应的人声干声与同步伴奏路径。"""
        work = Path(song["work_dir"])
        if run_id:
            try:
                voc = versions.artifact_path(work, run_id, "result/vocals.wav")
            except FileNotFoundError:
                voc = versions.artifact_path(work, run_id, "result/audio.wav")
            try:
                acc: Optional[Path] = versions.artifact_path(work, run_id, "result/accompaniment.wav")
            except FileNotFoundError:
                acc = self.orig_accompaniment_path(song)
            return voc, acc
        return self.active_vocals_path(song), self.accompaniment_path(song)

    def export_mix(
        self,
        song_id: str,
        *,
        run_id: Optional[str] = None,
        vocal_gain: Optional[float] = None,
        accomp_gain: Optional[float] = None,
    ) -> Path:
        """按需导出高质量成品 WAV（统一 stems 模式，带防削波与结果缓存）。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        work = Path(song["work_dir"])
        mp = self.get_mix_params(song)
        vg = round(float(mp["vocal_gain"] if vocal_gain is None else vocal_gain), 2)
        ag = round(float(mp["accomp_gain"] if accomp_gain is None else accomp_gain), 2)

        voc_path, acc_path = self.resolve_version_stems(song, run_id=run_id)
        if not voc_path.is_file():
            raise FileNotFoundError("vocals audio missing")

        # 无伴奏（纯人声上传）：0 dB 直接返回干声，非 0 dB 应用增益写出
        if acc_path is None or not acc_path.is_file():
            if abs(vg) < 1e-3:
                return voc_path
            exports_dir = work / "exports"
            exports_dir.mkdir(parents=True, exist_ok=True)
            v_st = voc_path.stat()
            key = f"{run_id or 'cur'}_{v_st.st_mtime_ns}_{v_st.st_size}_v{vg:+.2f}"
            out_wav = exports_dir / f"export_{uuid.uuid5(uuid.NAMESPACE_URL, key).hex[:12]}.wav"
            if not out_wav.is_file():
                clip = audio_mod.load(voc_path)
                scaled = audio_mod.AudioClip(
                    samples=clip.samples * (10.0 ** (vg / 20.0)),
                    sr=clip.sr,
                )
                scaled, _ = audio_mod.prevent_clipping(scaled)
                audio_mod.save(out_wav, scaled)
            return out_wav

        exports_dir = work / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        v_st = voc_path.stat()
        a_st = acc_path.stat()
        cache_key = (
            f"{run_id or 'cur'}_{v_st.st_mtime_ns}_{v_st.st_size}_"
            f"{a_st.st_mtime_ns}_{a_st.st_size}_v{vg:+.2f}_a{ag:+.2f}"
        )
        out_wav = exports_dir / f"export_{uuid.uuid5(uuid.NAMESPACE_URL, cache_key).hex[:12]}.wav"
        if out_wav.is_file() and out_wav.stat().st_size > 0:
            return out_wav

        tmp_wav = out_wav.with_name(f".{out_wav.name}.{uuid.uuid4().hex[:6]}.tmp.wav")
        try:
            self.ops.mix_stems(
                self.orig_vocals_path(song),
                voc_path,
                acc_path,
                tmp_wav,
                mode="stems",
                vocal_gain=vg,
                accomp_gain=ag,
                original_mix=Path(song["wav_path"]),
            )
            os.replace(tmp_wav, out_wav)
        finally:
            tmp_wav.unlink(missing_ok=True)
        return out_wav

    def _build_stems_meta(self, song_id: str, stems_map: Dict[str, Path]) -> List[Dict[str, Any]]:
        labels = {
            "vocals": "人声",
            "drums": "鼓组",
            "bass": "贝斯",
            "guitar": "吉他",
            "piano": "钢琴",
            "other": "其他乐器",
            "accompaniment": "伴奏",
        }
        order = ["vocals", "drums", "bass", "guitar", "piano", "other", "accompaniment"]
        ordered_keys = [k for k in order if k in stems_map] + [k for k in stems_map if k not in order]
        out: List[Dict[str, Any]] = []
        for kind in ordered_keys:
            path = stems_map[kind]
            if not path.is_file():
                continue
            is_vocal = kind.lower() in ("vocals", "vocal")
            has_midi = (not is_vocal) and stem_midi_mod.midi_json_path(path.parent, kind).is_file()
            row: Dict[str, Any] = {
                "id": kind,
                "kind": kind,
                "label": labels.get(kind, kind),
                "path": str(path),
                "audio_url": f"/api/songs/{song_id}/stems/{kind}",
                "has_midi": has_midi,
            }
            if not is_vocal:
                row["midi_url"] = f"/api/songs/{song_id}/stems/{kind}/midi"
            out.append(row)
        return out

    def get_music_profile(
        self,
        song: Dict[str, Any],
        *,
        rebuild: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """获取或构建歌曲乐理画像（调性、BPM、音域、和弦进行），缓存于 work_dir/music_profile.json。"""
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        prof_path = work / "music_profile.json"
        if not rebuild:
            cached = song.get("musicProfile")
            if isinstance(cached, dict) and cached:
                return cached
            if prof_path.is_file():
                try:
                    loaded = json.loads(prof_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict) and loaded:
                        song["musicProfile"] = loaded
                        return loaded
                except (OSError, json.JSONDecodeError):
                    pass

        f0_orig = song.get("f0Orig") or {}
        f0_hz: List[float] = list(f0_orig.get("hz") or [])
        hop_sec = float(f0_orig.get("hopSec") or beautify.HOP_SEC)
        if not f0_hz and (work / "f0_orig.npy").is_file():
            try:
                f0_hz = np.load(work / "f0_orig.npy", allow_pickle=False).astype(float).tolist()
            except (OSError, ValueError):
                f0_hz = []

        stem_midis: Dict[str, Dict[str, Any]] = {}
        stems_dir = work / "stems"
        if stems_dir.is_dir():
            for jp in sorted(stems_dir.glob("*.midi.json")):
                stem_id = jp.name[: -len(".midi.json")]
                if stem_id.lower() in ("vocals", "vocal"):
                    continue
                data = stem_midi_mod.load_stem_midi(stems_dir, stem_id)
                if data:
                    stem_midis[stem_id] = data

        if not f0_hz and not stem_midis:
            return None

        duration_s = float(song.get("duration") or 0.0)
        if duration_s <= 0.0 and f0_hz:
            duration_s = len(f0_hz) * hop_sec

        prof = profile_mod.build_music_profile(
            f0_hz=f0_hz,
            hop_sec=hop_sec,
            bpm=song.get("bpm"),
            time_signature=song.get("time_signature") or "4/4",
            duration_s=duration_s,
            stem_midis=stem_midis,
            has_accompaniment=self.accompaniment_path(song) is not None,
        )
        song["musicProfile"] = prof
        if work.is_dir():
            try:
                tmp = prof_path.with_name(f".{prof_path.name}.{os.getpid()}.tmp")
                tmp.write_text(json.dumps(prof, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp, prof_path)
            except OSError:
                pass
        return prof

    def song_summary_payload(self, song: Dict[str, Any]) -> Dict[str, Any]:
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        stems_public = []
        for s in (song.get("stems") or []):
            sid = s.get("id")
            if not sid:
                continue
            kind = str(s.get("kind") or sid)
            is_vocal = kind.lower() in ("vocals", "vocal")
            p_raw = s.get("path")
            has_midi = bool(s.get("has_midi"))
            if not is_vocal and p_raw:
                has_midi = has_midi or stem_midi_mod.midi_json_path(Path(p_raw).parent, str(sid)).is_file()
            item: Dict[str, Any] = {
                "id": sid,
                "kind": kind,
                "label": s.get("label"),
                "audio_url": s.get("audio_url") or f"/api/songs/{song['id']}/stems/{sid}",
                "has_midi": has_midi,
            }
            if not is_vocal:
                item["midi_url"] = s.get("midi_url") or f"/api/songs/{song['id']}/stems/{sid}/midi"
            stems_public.append(item)

        has_fixed_audio = (work / "vocals_fixed.wav").is_file() or (work / "audio_fixed.wav").is_file()
        acc_ver = (
            str((work / "accompaniment_fixed.wav").stat().st_mtime_ns)
            if (work / "accompaniment_fixed.wav").is_file()
            else "orig"
        )
        voc_ver = (
            str((work / "vocals_fixed.wav").stat().st_mtime_ns)
            if (work / "vocals_fixed.wav").is_file()
            else "orig"
        )
        fixed_stems_dir = work / "fixed_stems"
        stems_fixed_public: List[Dict[str, Any]] = []
        if has_fixed_audio:
            # MIDI 叠加只覆盖部分轨。重新分离的伴奏则只列出本次实际产出的乐器。
            separated = (fixed_stems_dir / "separation.json").is_file()
            fixed_files = {p.stem: p for p in fixed_stems_dir.glob("*.wav")}
            rows = {
                str(item["id"]): item for item in stems_public
                if not separated or item["kind"].lower() in ("vocals", "vocal", "accompaniment")
            }
            if acc_ver != "orig":
                rows.setdefault("accompaniment", {"id": "accompaniment", "kind": "accompaniment", "label": "伴奏"})
            for item in self._build_stems_meta(song["id"], fixed_files):
                sid = item["id"]
                if sid in ("vocals", "vocal", "accompaniment"):
                    continue
                if item["label"] == sid:
                    item["label"] = (midi_synth.INSTRUMENTS.get(sid) or {}).get("label") or sid
                rows.setdefault(sid, item)

            for sid, item in rows.items():
                kind = str(item["kind"])
                is_vocal = kind.lower() in ("vocals", "vocal")
                if is_vocal:
                    ver_tag = voc_ver
                elif kind.lower() == "accompaniment":
                    ver_tag = acc_ver
                elif sid in fixed_files:
                    ver_tag = str(fixed_files[sid].stat().st_mtime_ns)
                else:
                    ver_tag = "orig"
                url = f"/api/songs/{song['id']}/stems/{sid}"
                row = {
                    "id": sid, "kind": kind, "label": item.get("label"),
                    "audio_url": f"{url}?variant=fixed&v={ver_tag}",
                    "has_midi": False,
                    "updated": not is_vocal and ver_tag != "orig",
                }
                if not is_vocal:
                    row["has_midi"] = stem_midi_mod.midi_json_path(fixed_stems_dir, sid).is_file() or (
                        ver_tag == "orig" and bool(item.get("has_midi"))
                    )
                    row["midi_url"] = f"{url}/midi?variant=fixed&v={ver_tag}"
                stems_fixed_public.append(row)
            stems_fixed_public.sort(key=lambda row: row["kind"] == "accompaniment")

        track = structure.read(Path(song["work_dir"])) if song.get("work_dir") else None
        return {
            "id": song["id"],
            "name": song.get("name"),
            "duration": song.get("duration"),
            "analyzed": bool(song.get("analyzed")),
            "has_audio": bool(song.get("wav_path")),
            "bpm": song.get("bpm"),
            "time_signature": song.get("time_signature") or "4/4",
            "pipeline": song.get("pipeline") or "audio",
            "sections": structure.sections(track) if track else song.get("sections") or [],
            "stems": stems_public,
            "stems_fixed": stems_fixed_public,
            "has_fixed_audio": has_fixed_audio,
            "accomp_version": acc_ver,
            "mix_params": self.get_mix_params(song),
            "musicProfile": (
                {
                    "key": prof.get("key"),
                    "bpm": prof.get("bpm"),
                    "time_signature": prof.get("time_signature"),
                    "vocal_range": prof.get("vocal_range"),
                    "chord_count": len(prof.get("chords") or []),
                }
                if (prof := self.get_music_profile(song))
                else None
            ),
        }

    # ------------------------------------------------------------------
    # 异步任务生命周期
    # ------------------------------------------------------------------
    def _new_job(self, kind: str, song_id: str, stage: Optional[str] = None) -> Dict[str, Any]:
        jid = f"job_{uuid.uuid4().hex[:10]}"
        job: Dict[str, Any] = {
            "id": jid,
            "song_id": song_id,
            "kind": kind,
            "status": "running",
            "stage": stage or ("align" if kind == "process" else kind),
            "progress": 5,
            "message": "",
            "error": None,
            "waiting": False,
            "queued": 0,
        }
        self.jobs[jid] = job
        return job

    def start_process(self, song_id: str) -> str:
        job = self._new_job("process", song_id, stage="align")
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_process))
        return job["id"]

    def start_analyze(self, song_id: str, detect_mode: str = "algorithm") -> str:
        job = self._new_job("analyze", song_id, stage="analyze")
        job["detect_mode"] = detect_mode
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_analyze))
        return job["id"]

    def start_fix(self, song_id: str, issue_ids: Sequence[str], *, revert: bool = False) -> str:
        job = self._new_job("fix", song_id, stage="fix")
        job["issue_ids"] = list(issue_ids)
        job["revert"] = bool(revert)
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_fix))
        return job["id"]

    def start_technique(
        self,
        song_id: str,
        *,
        start: float,
        end: float,
        technique: str,
        mode: Optional[str] = None,
        strength: float = 0.65,
        rate_hz: float = 5.4,
        semitones: float = 1.8,
    ) -> str:
        job = self._new_job("technique", song_id, stage="fix")
        job["technique_cfg"] = {
            "start": float(start),
            "end": float(end),
            "technique": str(technique),
            "mode": mode,
            "strength": float(strength),
            "rate_hz": float(rate_hz),
            "semitones": float(semitones),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_technique))
        return job["id"]

    def start_stretch(
        self,
        song_id: str,
        *,
        start: float,
        end: float,
        delta_sec: float,
        delta_beats: Optional[float] = None,
        sync_accompaniment: bool = True,
        protect_consonant: bool = True,
        word_text: Optional[str] = None,
    ) -> str:
        job = self._new_job("stretch", song_id, stage="fix")
        job["stretch_cfg"] = {
            "start": float(start),
            "end": float(end),
            "delta_sec": float(delta_sec),
            "delta_beats": float(delta_beats) if delta_beats is not None else None,
            "sync_accompaniment": bool(sync_accompaniment),
            "protect_consonant": bool(protect_consonant),
            "word_text": str(word_text or "").strip() or None,
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_stretch))
        return job["id"]

    def start_melody(
        self,
        song_id: str,
        *,
        start: float,
        end: float,
        mode: str,
        transpose: Optional[int] = None,
        notes: Optional[Sequence[int]] = None,
        backend: Optional[str] = None,
    ) -> str:
        mode_norm = str(mode).strip().lower()
        mel_cfg: Dict[str, Any] = {
            "mode": mode_norm,
            "transpose": int(transpose) if transpose is not None else None,
            "notes": [int(x) for x in notes] if notes is not None else None,
            "backend": str(backend or pipeline.default_melody_backend(mode_norm)).strip().lower(),
        }
        return self.start_agent_action(
            song_id,
            {
                "action": "melody",
                "interval": [float(start), float(end)],
                "melody": mel_cfg,
                "execute": True,
            },
        )

    def save_stem_midi(
        self,
        song_id: str,
        stem_id: str,
        notes: Sequence[Mapping[str, Any]],
        *,
        instrument: Optional[str] = None,
        variant: str = "orig",
    ) -> Dict[str, Any]:
        """校验并原子写入编辑后的分轨 `.midi.json` 与 `.mid` 文件。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        sid = str(stem_id or "").strip()
        if not sid or "/" in sid or "\\" in sid:
            raise ValueError(f"非法分轨 ID：{stem_id!r}")
        if sid.lower() in ("vocals", "vocal"):
            raise ValueError("人声轨不支持伴奏 MIDI 写入")

        work_dir = Path(song.get("work_dir") or (self.data_dir / song_id))
        v = str(variant or "orig").strip().lower()
        stems_dir = (work_dir / "fixed_stems") if v == "fixed" else (work_dir / "stems")
        kind = sid
        for s in song.get("stems") or []:
            if s.get("id") == sid:
                kind = str(s.get("kind") or sid)
                if v != "fixed" and s.get("path"):
                    stems_dir = Path(str(s["path"])).parent
                break
        stems_dir.mkdir(parents=True, exist_ok=True)

        norm_notes: List[Dict[str, Any]] = []
        for idx, row in enumerate(notes):
            ns = round(float(row["start"]), 4)
            ne = round(float(row["end"]), 4)
            if ns < 0 or ne <= ns + 1e-4:
                raise ValueError(f"第 {idx + 1} 个音符时间无效：{ns}–{ne}")
            pitch = int(round(float(row["midi"])))
            if pitch < 0 or pitch > 127:
                raise ValueError(f"第 {idx + 1} 个音符音高超出 0..127：{pitch}")
            vel = max(1, min(127, int(round(float(row.get("velocity", 84))))))
            norm_notes.append({"start": ns, "end": ne, "midi": pitch, "velocity": vel})
        norm_notes.sort(key=lambda x: (x["start"], x["midi"]))

        inst = midi_synth.resolve_instrument(instrument or kind)
        inst_meta = midi_synth.INSTRUMENTS[inst]
        is_drum = bool(inst_meta["is_drum"])
        bpm = float(song.get("bpm") or 120.0)
        mid_path = stem_midi_mod.midi_file_path(stems_dir, sid)
        midi_synth.write_midi_file(
            norm_notes,
            mid_path,
            bpm=bpm,
            program=int(inst_meta["program"]),
            is_drum=is_drum,
        )
        mids = [n["midi"] for n in norm_notes]
        payload: Dict[str, Any] = {
            "stem_id": sid,
            "kind": kind,
            "is_drum": is_drum,
            "engine": "manual_edit",
            "notes": norm_notes,
            "midi_range": [min(mids), max(mids)] if mids else [60, 72],
            "note_count": len(norm_notes),
            "midi_path": str(mid_path),
        }
        jp = stem_midi_mod.midi_json_path(stems_dir, sid)
        tmp = jp.with_name(f".{jp.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, jp)
        return payload

    def start_midi_edit(
        self,
        song_id: str,
        *,
        instrument: str = "piano",
        notes: Optional[Sequence[Mapping[str, Any]]] = None,
        pattern: Optional[str] = None,
        start: Optional[float] = None,
        end: Optional[float] = None,
        stem_id: Optional[str] = None,
        blend_mode: str = "layer",
        gain_db: float = -3.0,
        reverb: float = 0.2,
    ) -> str:
        midi_cfg: Dict[str, Any] = {
            "instrument": midi_synth.resolve_instrument(instrument, pattern=pattern),
            "pattern": str(pattern).strip().lower() if pattern else None,
            "notes": [dict(n) for n in notes] if notes is not None else None,
            "stem_id": str(stem_id).strip() if stem_id else None,
            "blend_mode": str(blend_mode or "layer").strip().lower(),
            "gain_db": float(gain_db),
            "reverb": float(reverb),
        }
        iv = [float(start), float(end)] if (start is not None and end is not None and float(end) > float(start)) else None
        return self.start_agent_action(
            song_id,
            {
                "action": "midi",
                "interval": iv,
                "midi": midi_cfg,
                "execute": True,
            },
        )

    def start_agent_action(self, song_id: str, plan: Dict[str, Any]) -> str:
        action = str(plan.get("action") or "edit")
        job = self._new_job(action, song_id, stage="fix")
        job["plan"] = copy.deepcopy(plan)
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_agent_action))
        return job["id"]

    def cancel_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self.jobs.get(job_id)
        if job is None:
            return None
        if job.get("status") == "running":
            job["cancelled"] = True
            job["status"] = "cancelled"
            job["stage"] = "ready"
            job["waiting"] = False
            job["message"] = "已停止"
            task = job.get("_task")
            if task is not None and not task.done():
                task.cancel()
        return {k: v for k, v in job.items() if not k.startswith("_") and k != "plan"}

    async def _run_locked(self, job: Dict[str, Any], fn) -> None:
        if self._gpu_lock.locked():
            job["waiting"] = True
            job["message"] = "等待当前任务完成…"
        try:
            async with self._gpu_lock:
                job["waiting"] = False
                if job.get("cancelled"):
                    raise _JobCancelled()
                self._gpu_holder = f"{job['kind']}:{job['song_id']}"
                try:
                    await asyncio.to_thread(fn, job)
                    if job.get("stem_warning"):
                        job["message"] += " · " + job["stem_warning"]
                finally:
                    self._gpu_holder = None
        except (asyncio.CancelledError, _JobCancelled):
            job["cancelled"] = True
            job["status"] = "cancelled"
            job["stage"] = "ready"
            job["waiting"] = False
            job["message"] = "已停止"
        except Exception as exc:
            if job.get("cancelled"):
                job["status"] = "cancelled"
                job["stage"] = "ready"
                job["message"] = "已停止"
            else:
                job["status"] = "error"
                job["error"] = {"code": "task", "message": str(exc) or "内部错误"}
                job["message"] = str(exc) or "任务失败"
                job["progress"] = 0
                traceback.print_exc()

    # ------------------------------------------------------------------
    # 具体同步任务实现（运行在线程池中）
    # ------------------------------------------------------------------
    def _do_process(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在或已被删除")
        work_dir = Path(song["work_dir"])
        raw_path = Path(song["wav_path"])
        canon_wav = work_dir / "audio.wav"

        job["stage"] = "align"
        job["progress"] = 10
        job["message"] = "转码为 44.1 kHz 规范音频…"
        mono_audio, sr, duration = beautify.normalize_wav_44k(raw_path, canon_wav)
        song["wav_path"] = str(canon_wav)
        song["duration"] = duration

        # 1. 混合多轨分离（MelBandRoformer 人声 + Demucs htdemucs_6s 乐器分轨）
        job["progress"] = 20
        job["message"] = "多轨分离（人声 + 鼓/贝斯/吉他/钢琴/其他）…"
        stems_dir = work_dir / "stems"
        stems_map: Dict[str, Path] = {}
        try:
            stems_map = self.ops.separate_stems(canon_wav, stems_dir, self.default_gpu)
        except Exception as exc:
            print(f"[studio] separate skipped: {exc}", flush=True)
            stems_map = {}

        if "vocals" in stems_map and stems_map["vocals"].is_file():
            vocals_wav = stems_map["vocals"]
            song["vocals_path"] = str(vocals_wav)
            if "accompaniment" in stems_map and stems_map["accompaniment"].is_file():
                song["accompaniment_path"] = str(stems_map["accompaniment"])
            # 1b. 预处理阶段一次性转录全部非人声轨 MIDI
            non_vocal = {k: p for k, p in stems_map.items() if k.lower() not in ("vocals", "vocal")}
            if non_vocal:
                job["progress"] = 34
                job["message"] = f"提取 {len(non_vocal)} 条非人声分轨 MIDI…"
                try:
                    self.ops.transcribe_stems_midi(non_vocal, stems_dir, self.default_gpu)
                except Exception as exc:
                    print(f"[studio] stem midi skipped: {exc}", flush=True)
            song["stems"] = self._build_stems_meta(song_id, stems_map)
        else:
            vocals_wav = canon_wav
            song["vocals_path"] = str(canon_wav)
            song["stems"] = []

        # 2. 提取字级歌词时间轴（envs/asr FireRedASR2S）
        job["progress"] = 42
        job["message"] = "识别歌词与字级时间轴…"
        sentences = self.ops.extract_lyrics(vocals_wav, duration, self.default_gpu)

        # 3. 提取 RMVPE F0 + 音符块（libs/huawei_beautify_project）
        job["stage"] = "detect"
        job["progress"] = 66
        job["message"] = f"已对齐 {len(sentences)} 句歌词，提取 F0 音高与音符…"
        f0_info = self.ops.extract_f0_notes(vocals_wav, work_dir, self.default_gpu)
        f0_hz = [float(x) for x in (f0_info.get("f0") or [])]
        hop_sec = float(f0_info.get("hop_sec") or beautify.HOP_SEC)
        notes = list(f0_info.get("notes") or [])
        if not (work_dir / "f0_orig.npy").is_file() and f0_hz:
            np.save(work_dir / "f0_orig.npy", np.asarray(f0_hz, dtype=np.float32))

        # 4. 计算展示用波形包络 & Mel（基于人声轨，与 F0 / 歌词严格对齐）
        job["progress"] = 86
        job["message"] = "计算波形与 Mel 频谱…"
        vocals_audio, vocals_sr = sf.read(str(vocals_wav), dtype="float32", always_2d=False)
        if vocals_audio.ndim == 2:
            vocals_audio = np.mean(vocals_audio, axis=1, dtype=np.float32)
        waveform, mel_payload = beautify.compute_waveform_and_mel(vocals_audio, int(vocals_sr), work_dir)

        # 5. 自动运行一次 Beat This! DBN 拍点与强拍网格（约 0.5–1.5s，校准 BPM 并初始化可编辑和弦轨）
        job["progress"] = 92
        job["message"] = "提取精准拍点与强拍网格（Beat This!）…"
        beat_grid_path = work_dir / "beat_grid.json"
        has_accomp = bool(song.get("accompaniment_path")) and Path(str(song["accompaniment_path"])).is_file()
        if self.ops.extract_f0_notes is _default_extract_f0_notes:
            try:
                beat_src = canon_wav if (has_accomp and canon_wav.is_file()) else vocals_wav
                beat_kind = "mix" if (has_accomp and canon_wav.is_file()) else "vocals"
                bg = arrange_mod.detect_beats(beat_src, beat_grid_path, input_kind=beat_kind, gpu=self.default_gpu)
                if not song.get("bpm_user_set") and bg.get("bpm"):
                    song["bpm"] = float(bg["bpm"])
            except Exception as exc:
                print(f"[studio] beat_this auto-detect skipped: {exc}", flush=True)

        song.update({
            "duration": max(duration, len(waveform) * hop_sec),
            "sentences": sentences,
            "sentencesOrig": copy.deepcopy(sentences),
            "notes": notes,
            "f0Orig": {"hopSec": hop_sec, "hz": f0_hz},
            "f0Fixed": {"hopSec": hop_sec, "hz": list(f0_hz)},
            "waveform": waveform,
            "mel": mel_payload,
            "analyzed": False,
            "issues": [],
            "pipeline": "audio",
        })
        song.pop("sentencesFixed", None)
        song.pop("melFixed", None)
        try:
            prof = self.get_music_profile(song, rebuild=True)
            chords_path = work_dir / "chords.json"
            if not chords_path.is_file():
                bg_loaded = json.loads(beat_grid_path.read_text(encoding="utf-8")) if beat_grid_path.is_file() else None
                init_chords = arrange_mod.init_chords_from_profile(prof, bg_loaded, float(song["duration"]))
                chords_path.write_text(json.dumps(init_chords, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except Exception as exc:
            print(f"[studio] music_profile / chords init skipped: {exc}", flush=True)
        self._save_song(song)

        status = "特征提取完成"
        if self.ops.extract_f0_notes is _default_extract_f0_notes and not (work_dir / "structure.json").exists():
            job.update(progress=96, message="识别歌曲结构与伴奏切点…")
            try:
                track = structure.analyze(song, canon_wav, self._load_beat_grid(song), self.default_gpu)
                if not job.get("cancelled"):
                    structure.commit(work_dir, track, None)
            except Exception as exc:
                print(f"[studio] structure skipped: {exc}", flush=True)
                status += "，结构识别未完成，可在伴奏编辑中重试"
        if job.get("cancelled"):
            raise _JobCancelled()
        job.update(status="done", stage="ready", progress=100, message=status)

    def _do_analyze(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        vocals_wav = self.orig_vocals_path(song)
        detect_mode = str(job.get("detect_mode") or "algorithm")

        job["stage"] = "analyze"
        job["progress"] = 35
        job["message"] = "检测音高、节奏、技巧与音质标注…"
        bpm_in = song.get("bpm") if song.get("bpm_user_set") else None
        issues, bpm_used = self.ops.detect_issues(
            vocals_wav,
            work_dir,
            song.get("sentencesOrig") or song.get("sentences") or [],
            bpm_in,
            detect_mode,
            self.default_gpu,
        )
        song["issues"] = issues
        song["analyzed"] = True
        if not song.get("bpm_user_set") and bpm_used:
            song["bpm"] = bpm_used
        try:
            self.get_music_profile(song, rebuild=True)
        except Exception as exc:
            print(f"[studio] music_profile rebuild on analyze skipped: {exc}", flush=True)
        self._save_song(song)

        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = f"检出 {len(issues)} 处标注"

    def _split_backing(self, job: Dict[str, Any], backing: Path, output: Path) -> None:
        """只从最终伴奏提取乐器和总轨 MIDI，永不覆盖用户的人声或原始分轨。"""
        job.update(progress=87, message="正在分离新伴奏的鼓组、贝斯、吉他、钢琴和其他乐器…")
        gpu = arrange_mod.pick_best_gpu(self.default_gpu)
        instruments: Dict[str, Path] = {}
        try:
            result = self.ops.separate_instruments(backing, output, gpu=gpu)
            ref = sf.info(backing)
            for sid in ("drums", "bass", "guitar", "piano", "other"):
                path = output / f"{sid}.wav"
                if sid in result and path.is_file():
                    info = sf.info(path)
                    if info.frames == ref.frames and info.samplerate == ref.samplerate:
                        instruments[sid] = path
        except Exception as exc:
            print(f"[studio] 伴奏分轨失败：{exc}", flush=True)
        # 即使分离失败也保留伴奏总轨，禁止用原始音频冒充新分轨。
        for path in output.glob("*.wav"):
            if path.stem not in instruments:
                path.unlink()
        (output / "separation.json").write_text(
            json.dumps({"instruments": list(instruments)}), encoding="utf-8",
        )
        if job.get("cancelled"):
            raise _JobCancelled()
        job.update(progress=94, message="正在转录新伴奏及乐器分轨 MIDI…")
        try:
            self.ops.transcribe_stems_midi({**instruments, "accompaniment": backing}, output, gpu)
        except Exception as exc:
            print(f"[studio] 新伴奏 MIDI 转录失败：{exc}", flush=True)
        if len(instruments) < 5:
            job["stem_warning"] = "部分乐器分轨未能生成，已保留伴奏总轨"
        if job.get("cancelled"):
            raise _JobCancelled()
        job.update(progress=98, message="保存伴奏和乐器分轨…")

    def _finalize_version(
        self,
        song: Dict[str, Any],
        job: Dict[str, Any],
        *,
        operation: str,
        summary: str,
        edited_vocals: Path,
        accompaniment_wav: Optional[Path] = None,
        fixed_stems_dir: Optional[Path] = None,
        f0_fixed_path: Optional[Path] = None,
        sentences_fixed: Optional[List[Dict[str, Any]]] = None,
        regions: Sequence[Sequence[float]] = (),
        issue_ids: Sequence[str] = (),
        type_counts: Optional[Dict[str, int]] = None,
        audio_override: Optional[Path] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if job.get("cancelled"):
            raise _JobCancelled()
        work_dir = Path(song["work_dir"])
        t0 = time.perf_counter()

        # 解耦编辑与混音：编辑阶段只保存人声干声（及同步伴奏），
        # 前端通过 Web Audio 实时双轨混听，点击「导出」时再按需一次性高质量混音。
        snapshot_accomp: Optional[Path] = None
        if accompaniment_wav is not None and accompaniment_wav.is_file():
            snapshot_accomp = accompaniment_wav
        elif (work_dir / "accompaniment_fixed.wav").is_file():
            snapshot_accomp = work_dir / "accompaniment_fixed.wav"

        with ExitStack() as stack:
            snapshot_fixed_stems: Optional[Path] = None
            if fixed_stems_dir is not None and fixed_stems_dir.is_dir():
                snapshot_fixed_stems = fixed_stems_dir
            elif accompaniment_wav is not None and snapshot_accomp is not None:
                snapshot_fixed_stems = Path(stack.enter_context(
                    tempfile.TemporaryDirectory(prefix=".split-", dir=work_dir)
                ))
                self._split_backing(job, snapshot_accomp, snapshot_fixed_stems)
                if job.get("stem_warning"):
                    summary += " · " + job["stem_warning"]
            elif (work_dir / "fixed_stems").is_dir():
                snapshot_fixed_stems = work_dir / "fixed_stems"

            # 重算展示 Mel（基于人声轨）
            mel_fixed = beautify.write_fixed_mel(work_dir, edited_vocals, regions) if regions else None

            # 更新内存中歌状态
            hop = float((song.get("f0Orig") or {}).get("hopSec") or beautify.HOP_SEC)
            if f0_fixed_path is not None and f0_fixed_path.is_file():
                hz = np.load(f0_fixed_path, allow_pickle=False).astype(float).tolist()
                song["f0Fixed"] = {"hopSec": hop, "hz": hz}
            if mel_fixed is not None:
                song["melFixed"] = mel_fixed
            if sentences_fixed:
                song["sentencesFixed"] = sentences_fixed

            editor_payload = {
                "sentences": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesOrig": song.get("sentencesOrig") or song.get("sentences") or [],
                "sentencesFixed": song.get("sentencesFixed") or [],
                "notes": song.get("notes") or [],
                "duration": song.get("duration"),
                "issues": song.get("issues") or [],
            }

            manifest = versions.publish_version(
                work_dir,
                song["id"],
                job["id"],
                operation=operation,
                summary=summary,
                audio_wav=audio_override,
                vocals_wav=edited_vocals,
                accompaniment_wav=snapshot_accomp,
                fixed_stems_dir=snapshot_fixed_stems,
                f0_npy=f0_fixed_path,
                mel_u8=mel_fixed,
                editor_payload=editor_payload,
                issue_ids=issue_ids,
                type_counts=type_counts,
                regions=regions,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                extra_meta=extra_meta,
            )
        song["repair_run_id"] = manifest["run_id"]
        self._save_song(song)
        job["repair_run_id"] = manifest["run_id"]
        return manifest

    def _prepare_rhythm_fixes(self, song, issues, current_sentences):
        """验证检测时的拍点，并将选中起音和目标一起映射到当前音频时间轴。"""
        selected = [i for i, x in enumerate(issues) if x.get("fixed")
                    and (x.get("meta") or {}).get("rhythm_source") == "beat_this_dbn"]
        if not selected:
            return issues
        beats = (self._load_beat_grid(song) or {}).get("beats") or []
        mapped = _word_time_mapper(song, current_sentences)
        result = list(issues)
        for idx in selected:
            issue = issues[idx]
            meta = issue["meta"]
            k = meta["beat_index"]
            if beats[k:k+2] != meta["beat_interval"]:
                raise RuntimeError("节拍网格已变化，请重新检测后再修复抢拍或拖拍")
            result[idx] = dict(issue, start=mapped(issue["start"]), end=mapped(issue["end"]),
                               meta=dict(meta, target_start=mapped(meta["target_start"]),
                                         target_end=mapped(meta["target_end"])))
        return result

    def _do_fix(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        issue_ids = list(job.get("issue_ids") or [])
        revert = bool(job.get("revert"))
        if not issue_ids:
            raise RuntimeError("没有指定要修复的问题")

        issues = copy.deepcopy(song.get("issues") or [])
        by_id = {str(x["id"]): x for x in issues}
        missing = [iid for iid in issue_ids if iid not in by_id]
        if missing:
            raise RuntimeError(f"找不到问题：{', '.join(missing)}")
        newly_selected: List[str] = []
        for iid in issue_ids:
            was_fixed = bool(by_id[iid].get("fixed"))
            if not revert and not was_fixed:
                newly_selected.append(iid)
            by_id[iid]["fixed"] = not revert

        job["stage"] = "fix"
        job["progress"] = 35
        job["message"] = "撤销所选修复…" if revert else "执行歌声美化修复…"
        has_active_edit = (work_dir / "vocals_fixed.wav").is_file()
        if (not revert) and has_active_edit and newly_selected:
            # 增量修复：基于当前激活干声，仅施加本次新勾选的问题，避免覆盖之前的改词/旋律/技巧/伸缩
            vocals_wav = self.active_vocals_path(song)
            base_sents = song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences") or []
            new_set = set(newly_selected)
            issues_for_worker = [
                dict(x, fixed=(str(x["id"]) in new_set))
                for x in issues
            ]
        else:
            vocals_wav = self.orig_vocals_path(song)
            base_sents = song.get("sentencesOrig") or song.get("sentences") or []
            issues_for_worker = issues
        issues_for_worker = self._prepare_rhythm_fixes(song, issues_for_worker, base_sents)
        res = self.ops.apply_fix(vocals_wav, work_dir, issues_for_worker, base_sents, self.default_gpu)

        song["issues"] = issues
        fixed_ids = sorted(str(x["id"]) for x in issues if x.get("fixed"))
        type_counts: Dict[str, int] = {}
        for x in issues:
            if x.get("fixed"):
                t = str(x.get("type") or x.get("category") or "unknown")
                type_counts[t] = type_counts.get(t, 0) + 1

        fix_regions = res.get("regions") or []
        span_tag = ""
        if fix_regions:
            lo = min(float(r[0]) for r in fix_regions)
            hi = max(float(r[1]) for r in fix_regions)
            span_tag = f"{lo:.1f}–{hi:.1f}s"
        if revert:
            summary = f"撤销修复（剩 {len(fixed_ids)} 处{f' · {span_tag}' if span_tag else ''}）"
        else:
            summary = f"歌声美化修复 {len(fixed_ids)} 处{f'（{span_tag}）' if span_tag else ''}"
        job["progress"] = 82
        job["message"] = "保存版本快照…"
        self._finalize_version(
            song,
            job,
            operation="unfix" if revert else "fix",
            summary=summary,
            edited_vocals=Path(res["audio_fixed"]),
            f0_fixed_path=Path(res["f0_fixed"]) if res.get("f0_fixed") else None,
            sentences_fixed=res.get("sentences_fixed"),
            regions=fix_regions,
            issue_ids=fixed_ids,
            type_counts=type_counts,
        )

        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = summary

    def _do_technique(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        cfg = dict(job.get("technique_cfg") or {})
        start = float(cfg["start"])
        end = float(cfg["end"])
        technique = str(cfg["technique"]).strip().lower()
        mode = cfg.get("mode")
        strength = float(cfg.get("strength", 0.65))
        rate_hz = float(cfg.get("rate_hz", 5.4))
        semitones = float(cfg.get("semitones", 1.8))
        label = beautify.technique_label(technique, mode)

        # 基于当前激活人声轨做增量叠加，保留此前编辑/美化结果
        active_vocals = self.active_vocals_path(song)
        f0_cand = work_dir / "f0_fixed.npy"
        if not f0_cand.is_file():
            f0_cand = work_dir / "f0_orig.npy"

        job["stage"] = "fix"
        job["progress"] = 25
        job["message"] = f"正在对 {start:.2f}–{end:.2f}s 执行「{label}」…"

        res = self.ops.apply_technique(
            active_vocals,
            work_dir,
            start=start,
            end=end,
            technique=technique,
            mode=mode,
            strength=strength,
            rate_hz=rate_hz,
            semitones=semitones,
            f0_path=f0_cand if f0_cand.is_file() else None,
            gpu=self.default_gpu,
        )
        edited_vocals = Path(res["audio_fixed"])
        f0_fixed_path = Path(res["f0_fixed"])
        regions = res.get("regions") or [[round(start, 4), round(end, 4)]]
        summary = f"技巧：{label}（{start:.1f}–{end:.1f}s · {int(round(strength * 100))}%）"

        job["progress"] = 85
        job["message"] = "混音并保存新版本…"
        self._finalize_version(
            song,
            job,
            operation="technique",
            summary=summary,
            edited_vocals=edited_vocals,
            f0_fixed_path=f0_fixed_path if f0_fixed_path.is_file() else None,
            sentences_fixed=song.get("sentencesFixed"),
            regions=regions,
            type_counts={label: 1},
            extra_meta={
                "interval": [round(start, 4), round(end, 4)],
                "technique": technique,
                "mode": res.get("mode") or mode,
                "strength": round(strength, 3),
                "rate_hz": round(rate_hz, 2),
                "semitones": round(semitones, 2),
            },
        )
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = summary

    def _do_stretch(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        cfg = dict(job.get("stretch_cfg") or {})
        start = float(cfg["start"])
        end = float(cfg["end"])
        delta_sec = float(cfg["delta_sec"])
        delta_beats = cfg.get("delta_beats")
        sync_accompaniment = bool(cfg.get("sync_accompaniment", True))
        protect_consonant = bool(cfg.get("protect_consonant", True))
        word_text = cfg.get("word_text")

        active_vocals = self.active_vocals_path(song)
        active_accomp = self.accompaniment_path(song) if sync_accompaniment else None
        f0_cand = work_dir / "f0_fixed.npy"
        if not f0_cand.is_file():
            f0_cand = work_dir / "f0_orig.npy"
        base_sents = song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences") or []

        target_label = f"「{word_text}」" if word_text else f"{start:.2f}–{end:.2f}s"
        beats_label = f"{float(delta_beats):+.2g} 拍" if delta_beats is not None else f"{delta_sec:+.2f}s"
        job["stage"] = "fix"
        job["progress"] = 30
        job["message"] = f"正在对 {target_label} 执行 WSOLA 节拍伸缩（{beats_label}）…"

        res = self.ops.apply_stretch(
            active_vocals,
            work_dir,
            start=start,
            end=end,
            delta_sec=delta_sec,
            accompaniment_wav=active_accomp,
            sync_accompaniment=sync_accompaniment,
            protect_consonant=protect_consonant,
            f0_path=f0_cand if f0_cand.is_file() else None,
            sentences=base_sents,
        )
        edited_vocals = Path(res["audio_fixed"])
        stretched_accomp = Path(res["accompaniment_fixed"]) if res.get("accompaniment_fixed") else None
        f0_fixed_path = Path(res["f0_fixed"]) if res.get("f0_fixed") else None
        regions = res.get("regions") or [[round(start, 4), round(end + delta_sec, 4)]]
        sentences_fixed = res.get("sentences_fixed") or song.get("sentencesFixed")
        if res.get("duration"):
            song["duration"] = float(res["duration"])

        acc_tag = "含伴奏同步" if stretched_accomp is not None else "仅人声"
        word_prefix = f"「{word_text}」" if word_text else ""
        summary = f"节拍伸缩：{word_prefix}{beats_label}（{start:.1f}–{end:.1f}s · {delta_sec:+.2f}s · {acc_tag}）"

        job["progress"] = 82
        job["message"] = "混音并保存新版本…"
        self._finalize_version(
            song,
            job,
            operation="stretch",
            summary=summary,
            edited_vocals=edited_vocals,
            accompaniment_wav=stretched_accomp,
            f0_fixed_path=f0_fixed_path if (f0_fixed_path and f0_fixed_path.is_file()) else None,
            sentences_fixed=sentences_fixed,
            regions=regions,
            type_counts={"节拍伸缩": 1},
            extra_meta={
                "interval": [round(start, 4), round(end, 4)],
                "delta_sec": round(delta_sec, 4),
                "delta_beats": delta_beats,
                "sync_accompaniment": bool(stretched_accomp is not None),
                "protect_consonant": protect_consonant,
                "word_text": word_text,
            },
        )
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = summary

    def _do_agent_action(self, job: Dict[str, Any]) -> None:
        song_id = job["song_id"]
        song = self.get_song(song_id)
        if song is None:
            raise RuntimeError("歌曲不存在")
        work_dir = Path(song["work_dir"])
        plan = job["plan"]
        action = str(plan.get("action") or "")

        if action in ("recipe", "multi"):
            self._do_multi_plan(job, song, plan)
            return

        if action == "beautify":
            cfg = plan.get("beautify") or {}
            cat = str(cfg.get("category") or "all")
            revert = bool(cfg.get("revert"))
            explicit_ids = cfg.get("issue_ids")
            interval = plan.get("interval")
            issues = song.get("issues") or []
            if explicit_ids:
                target_ids = list(explicit_ids)
            else:
                target_ids = []
                for iss in issues:
                    if cat != "all" and str(iss.get("category") or "") != cat:
                        continue
                    if interval is not None:
                        a, b = float(interval[0]), float(interval[1])
                        if float(iss.get("end", 0.0)) < a or float(iss.get("start", 0.0)) > b:
                            continue
                    if revert and not iss.get("fixed"):
                        continue
                    if (not revert) and iss.get("fixed"):
                        continue
                    target_ids.append(str(iss["id"]))
            if not target_ids:
                raise RuntimeError("没有符合条件的可修复问题")
            job["issue_ids"] = target_ids
            job["revert"] = revert
            self._do_fix(job)
            return

        if action == "technique":
            tech_cfg = dict(plan.get("technique") or {})
            interval = plan.get("interval")
            if not interval or len(interval) != 2:
                raise RuntimeError("缺少技巧处理区间 [start, end]")
            job["technique_cfg"] = {
                "start": float(interval[0]),
                "end": float(interval[1]),
                "technique": str(tech_cfg.get("technique") or "vibrato"),
                "mode": tech_cfg.get("mode"),
                "strength": float(tech_cfg.get("strength", 0.65)),
                "rate_hz": float(tech_cfg.get("rate_hz", 5.4)),
                "semitones": float(tech_cfg.get("semitones", 1.8)),
            }
            self._do_technique(job)
            return

        if action == "stretch":
            st_cfg = dict(plan.get("stretch") or {})
            interval = plan.get("interval")
            if not interval or len(interval) != 2:
                raise RuntimeError("缺少节拍伸缩区间 [start, end]")
            bpm = float(song.get("bpm") or 120.0)
            delta_beats = st_cfg.get("delta_beats")
            delta_sec = st_cfg.get("delta_sec")
            if delta_sec is None and delta_beats is not None:
                delta_sec = float(delta_beats) * (60.0 / max(30.0, bpm))
            if delta_sec is None:
                raise RuntimeError("缺少节拍伸缩变化量（delta_beats 或 delta_sec）")
            job["stretch_cfg"] = {
                "start": float(interval[0]),
                "end": float(interval[1]),
                "delta_sec": float(delta_sec),
                "delta_beats": float(delta_beats) if delta_beats is not None else None,
                "sync_accompaniment": bool(st_cfg.get("sync_accompaniment", True)),
                "protect_consonant": bool(st_cfg.get("protect_consonant", True)),
                "word_text": st_cfg.get("word_text"),
            }
            self._do_stretch(job)
            return

        if action == "separate":
            job["stage"] = "align"
            job["progress"] = 28
            job["message"] = "多轨分离（人声 + 鼓/贝斯/吉他/钢琴/其他）…"
            stems_dir = work_dir / "stems"
            stems_map = self.ops.separate_stems(Path(song["wav_path"]), stems_dir, self.default_gpu)
            if not stems_map:
                raise RuntimeError("分离环境未就绪或未生成分轨文件")
            if "vocals" in stems_map:
                song["vocals_path"] = str(stems_map["vocals"])
            if "accompaniment" in stems_map:
                song["accompaniment_path"] = str(stems_map["accompaniment"])
            non_vocal = {k: p for k, p in stems_map.items() if k.lower() not in ("vocals", "vocal")}
            if non_vocal:
                job["progress"] = 68
                job["message"] = f"提取 {len(non_vocal)} 条非人声分轨 MIDI…"
                try:
                    self.ops.transcribe_stems_midi(non_vocal, stems_dir, self.default_gpu)
                except Exception as exc:
                    print(f"[studio] agent separate stem midi skipped: {exc}", flush=True)
            song["stems"] = self._build_stems_meta(song_id, stems_map)
            try:
                self.get_music_profile(song, rebuild=True)
            except Exception as exc:
                print(f"[studio] music_profile rebuild on separate skipped: {exc}", flush=True)
            self._save_song(song)
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = f"多轨分离与 MIDI 提取完成（{len(song['stems'])} 条音轨）"
            return

        if action == "mix":
            mix_cfg = plan.get("mix") or {}
            accomp = self.accompaniment_path(song)
            if accomp is None:
                raise RuntimeError("当前歌曲没有伴奏分轨，无法混音（可先说「分离人声和伴奏」）")
            vg = float(mix_cfg.get("vocal_gain") or 0.0)
            ag = float(mix_cfg.get("accomp_gain") or 0.0)
            self.set_mix_params(song_id, vg, ag)
            job["stage"] = "fix"
            job["progress"] = 45
            job["message"] = f"按人声 {vg:+.1f}dB / 伴奏 {ag:+.1f}dB 导出混音…"
            exported = self.export_mix(song_id, vocal_gain=vg, accomp_gain=ag)
            summary = f"混音（人声 {vg:+.1f}dB / 伴奏 {ag:+.1f}dB）"
            self._finalize_version(
                song,
                job,
                operation="mix",
                summary=summary,
                edited_vocals=self.active_vocals_path(song),
                f0_fixed_path=(work_dir / "f0_fixed.npy") if (work_dir / "f0_fixed.npy").is_file() else (work_dir / "f0_orig.npy"),
                audio_override=exported,
                extra_meta={"mode": "stems", "vocal_gain": vg, "accomp_gain": ag},
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
            return

        if action == "midi":
            self._do_midi_edit(job, song, plan)
            return

        if action == "arrange_chords":
            cfg = dict(plan.get("arrange_chords") or {})
            mode = str(cfg.get("mode") or "harmonize")
            if mode == "edit":
                edits = list(cfg.get("segments") or [])
                saved = self._apply_partial_chord_edits(song_id, edits)
                job["status"] = "done"
                job["stage"] = "ready"
                job["progress"] = 100
                job["message"] = f"已更新和弦轨（修改 {len(edits)} 段，共 {len(saved.get('segments') or [])} 段）"
                return
            job["arrange_cfg"] = {
                "chord_style": str(cfg.get("chord_style") or "POP_STANDARD"),
                "chords_per_bar": int(cfg.get("chords_per_bar") or 1),
                "key": "auto",
                "mode": "major",
            }
            self._do_arrange_harmonize(job)
            return

        if action == "arrange_generate":
            cfg = dict(plan.get("arrange_generate") or {})
            chord_edits = list(cfg.get("chord_edits") or [])
            if chord_edits:
                self._apply_partial_chord_edits(song_id, chord_edits)
            interval = plan.get("interval")
            job["arrange_cfg"] = {
                "prompt": str(cfg.get("prompt") or cfg.get("preset") or "pop_ballad"),
                "start": float(interval[0]) if interval and len(interval) == 2 else None,
                "end": float(interval[1]) if interval and len(interval) == 2 else None,
                "use_prefix_context": bool(cfg.get("use_prefix", True)),
                "snap_to_bars": bool(cfg.get("snap_to_bars", True)),
                "seed": int(cfg.get("seed") or 42),
            }
            self._do_arrange_generate(job)
            return

        if action == "arrange_restyle":
            cfg = dict(plan.get("arrange_restyle") or {})
            interval = plan.get("interval")
            job["arrange_cfg"] = {
                "prompt": str(cfg.get("prompt") or cfg.get("preset") or "cinematic_strings"),
                "model": str(cfg.get("model") or "medium"),
                "noise_level": float(cfg.get("noise_level", 0.45)),
                "start": float(interval[0]) if interval and len(interval) == 2 else None,
                "end": float(interval[1]) if interval and len(interval) == 2 else None,
                "snap_to_bars": bool(cfg.get("snap_to_bars", True)),
                "seed": int(cfg.get("seed") or 42),
            }
            self._do_arrange_restyle(job)
            return

        if action in ("lyric", "melody"):
            interval = plan.get("interval")
            if not interval or len(interval) != 2:
                raise RuntimeError("缺少编辑区间 [start, end]")
            start, end = float(interval[0]), float(interval[1])
            active_vocals = self.active_vocals_path(song)
            tmp_dir = work_dir / f".edit_{uuid.uuid4().hex[:8]}"

            try:
                job["stage"] = "fix"
                job["progress"] = 30
                if action == "lyric":
                    lyr = plan["lyric"]
                    gen_lines = list(lyr["gen"])
                    ref_lines = list(lyr["ref"])
                    job["message"] = f"改词合成（{start:.2f}–{end:.2f}s）…"
                    edited_vocals = self.ops.edit_lyric(
                        active_vocals, start, end, ref_lines, gen_lines, tmp_dir, self.default_gpu
                    )
                    preview = " / ".join(gen_lines)
                    summary = f"改词：{preview[:22]}{'…' if len(preview) > 22 else ''}（{start:.1f}–{end:.1f}s）"
                    base_sents = song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences") or []
                    sentences_fixed = _rewrite_sentences_for_lyric_edit(base_sents, start, end, gen_lines)
                    extra_meta = {"interval": [start, end], "ref": ref_lines, "gen": gen_lines}
                else:
                    mel_cfg = dict(plan["melody"] or {})
                    mode = str(mel_cfg["mode"])
                    req_backend = str(mel_cfg.get("backend") or pipeline.default_melody_backend(mode)).strip().lower()
                    f0_cand = work_dir / "f0_fixed.npy"
                    if not f0_cand.is_file():
                        f0_cand = work_dir / "f0_orig.npy"
                    mel_call_cfg = dict(mel_cfg)
                    if f0_cand.is_file():
                        mel_call_cfg["_f0_path"] = str(f0_cand)
                    job["message"] = f"改旋律合成（{mode} · {start:.2f}–{end:.2f}s）…"
                    edited_vocals = self.ops.edit_melody(
                        active_vocals, start, end, mel_call_cfg, tmp_dir, self.default_gpu
                    )
                    mel_meta: Dict[str, Any] = {}
                    meta_file = tmp_dir / "melody_meta.json"
                    if meta_file.is_file():
                        try:
                            mel_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                        except Exception:
                            mel_meta = {}
                    used_backend = str(mel_meta.get("backend") or req_backend)
                    span_str = f"（{start:.1f}–{end:.1f}s）"
                    if mode == "transpose":
                        summary = f"改旋律：移调 {int(mel_cfg['transpose']):+d} 半音{span_str}"
                    elif mode == "invert":
                        summary = f"改旋律：轮廓反转{span_str}"
                    elif mode == "retrograde":
                        summary = f"改旋律：音高倒序{span_str}"
                    else:
                        summary = f"改旋律：指定 {len(mel_cfg.get('notes') or [])} 个音符{span_str}"
                    sentences_fixed = song.get("sentencesFixed")
                    extra_meta = {
                        "interval": [start, end],
                        "melody": mel_cfg,
                        "backend": used_backend,
                    }

                # 若 HiFiGAN 已经产出了精确的 f0_fixed.npy 直接复用，省去整曲 RMVPE 重提
                job["progress"] = 72
                job["message"] = "更新修改后 F0 与频谱…"
                f0_fixed_path = work_dir / "f0_fixed.npy"
                reused_f0 = False
                if action == "melody":
                    cand_f0 = mel_meta.get("f0_fixed")
                    if cand_f0 and Path(cand_f0).is_file():
                        shutil.copy2(Path(cand_f0), f0_fixed_path)
                        reused_f0 = True
                if not reused_f0:
                    try:
                        f0_tmp_dir = tmp_dir / "f0_re"
                        f0_res = self.ops.extract_f0_notes(edited_vocals, f0_tmp_dir, self.default_gpu)
                        if f0_res.get("f0"):
                            np.save(f0_fixed_path, np.asarray(f0_res["f0"], dtype=np.float32))
                    except Exception as exc:
                        print(f"[studio] f0 refresh fallback: {exc}", flush=True)
                        if not f0_fixed_path.is_file() and (work_dir / "f0_orig.npy").is_file():
                            shutil.copy2(work_dir / "f0_orig.npy", f0_fixed_path)

                job["progress"] = 88
                job["message"] = "混音并保存新版本…"
                self._finalize_version(
                    song,
                    job,
                    operation=action,
                    summary=summary,
                    edited_vocals=edited_vocals,
                    f0_fixed_path=f0_fixed_path if f0_fixed_path.is_file() else None,
                    sentences_fixed=sentences_fixed,
                    regions=[[start, end]],
                    extra_meta=extra_meta,
                )
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
            return

        raise RuntimeError(f"不支持的后台执行动作：{action!r}")

    def _do_multi_plan(self, job: Dict[str, Any], song: Dict[str, Any], plan: Dict[str, Any]) -> None:
        """在独立临时沙箱里串行执行多步计划（或配方展开步骤），全成功后一次性发布版本快照。"""
        song_id = song["id"]
        work_dir = Path(song["work_dir"])
        action = str(plan.get("action") or "multi")
        steps = list(plan.get("steps") or [])
        if not steps:
            raise RuntimeError("复合计划没有任何可执行步骤")

        stage_dir = work_dir / f".multi_{uuid.uuid4().hex[:8]}"
        stage_dir.mkdir(parents=True, exist_ok=True)

        cur_vocals = self.active_vocals_path(song)
        cur_accomp = self.accompaniment_path(song)
        f0_cand = work_dir / "f0_fixed.npy"
        if not f0_cand.is_file():
            f0_cand = work_dir / "f0_orig.npy"
        cur_f0: Optional[Path] = f0_cand if f0_cand.is_file() else None
        cur_sents: Optional[List[Dict[str, Any]]] = copy.deepcopy(
            song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences")
        )
        sents_changed = False
        cur_issues = copy.deepcopy(song.get("issues") or [])
        issues_changed = False
        cur_duration = float(song.get("duration") or 0.0)
        duration_changed = False
        accomp_changed = False
        cur_fixed_stems: Optional[Path] = (work_dir / "fixed_stems") if (work_dir / "fixed_stems").is_dir() else None
        fixed_stems_changed = False

        all_regions: List[Sequence[float]] = []
        step_summaries: List[str] = []
        type_counts: Dict[str, int] = {}
        mix_override: Optional[Tuple[float, float]] = None
        pending_stem_midis: List[Tuple[str, List[Dict[str, Any]], str]] = []

        try:
            n_steps = len(steps)
            for idx, step in enumerate(steps):
                if job.get("cancelled"):
                    raise _JobCancelled()
                act = str(step.get("action") or "")
                label = str(step.get("label") or act or f"步骤 {idx + 1}")
                job["stage"] = "fix"
                job["progress"] = 10 + int(75 * idx / max(1, n_steps))
                job["message"] = f"执行第 {idx + 1}/{n_steps} 步：{label}…"

                step_dir = stage_dir / f"step_{idx:02d}"
                step_dir.mkdir(parents=True, exist_ok=True)

                if act == "technique":
                    cfg = dict(step.get("technique") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    tech = str(cfg["technique"]).strip().lower()
                    mode = cfg.get("mode")
                    res = self.ops.apply_technique(
                        cur_vocals,
                        step_dir,
                        start=s,
                        end=e,
                        technique=tech,
                        mode=mode,
                        strength=float(cfg.get("strength", 0.65)),
                        rate_hz=float(cfg.get("rate_hz", 5.4)),
                        semitones=float(cfg.get("semitones", 1.8)),
                        f0_path=cur_f0 if (cur_f0 and cur_f0.is_file()) else None,
                        gpu=self.default_gpu,
                    )
                    cur_vocals = Path(res["audio_fixed"])
                    if res.get("f0_fixed") and Path(res["f0_fixed"]).is_file():
                        cur_f0 = Path(res["f0_fixed"])
                    all_regions.extend(res.get("regions") or [[round(s, 4), round(e, 4)]])
                    t_label = beautify.technique_label(tech, mode)
                    type_counts[t_label] = type_counts.get(t_label, 0) + 1
                    step_summaries.append(label)

                elif act == "melody":
                    mel_cfg = dict(step.get("melody") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    if cur_f0 is not None and cur_f0.is_file():
                        mel_cfg["_f0_path"] = str(cur_f0)
                    cur_vocals = self.ops.edit_melody(
                        cur_vocals, s, e, mel_cfg, step_dir, self.default_gpu
                    )
                    reused = False
                    meta_file = step_dir / "melody_meta.json"
                    if meta_file.is_file():
                        try:
                            mel_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                            cand_f0 = mel_meta.get("f0_fixed")
                            if cand_f0 and Path(cand_f0).is_file():
                                cur_f0 = Path(cand_f0)
                                reused = True
                        except Exception:
                            pass
                    if not reused:
                        try:
                            f0_res = self.ops.extract_f0_notes(cur_vocals, step_dir / "f0_re", self.default_gpu)
                            if f0_res.get("f0"):
                                next_f0 = step_dir / "f0_re.npy"
                                np.save(next_f0, np.asarray(f0_res["f0"], dtype=np.float32))
                                cur_f0 = next_f0
                        except Exception as exc:
                            print(f"[studio] multi melody f0 refresh skipped: {exc}", flush=True)
                    all_regions.append([round(s, 4), round(e, 4)])
                    type_counts["改旋律"] = type_counts.get("改旋律", 0) + 1
                    step_summaries.append(label)

                elif act == "lyric":
                    lyr = dict(step.get("lyric") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    gen_lines = list(lyr["gen"])
                    ref_lines = list(lyr["ref"])
                    cur_vocals = self.ops.edit_lyric(
                        cur_vocals, s, e, ref_lines, gen_lines, step_dir, self.default_gpu
                    )
                    cur_sents = _rewrite_sentences_for_lyric_edit(cur_sents or [], s, e, gen_lines)
                    sents_changed = True
                    try:
                        f0_res = self.ops.extract_f0_notes(cur_vocals, step_dir / "f0_re", self.default_gpu)
                        if f0_res.get("f0"):
                            next_f0 = step_dir / "f0_re.npy"
                            np.save(next_f0, np.asarray(f0_res["f0"], dtype=np.float32))
                            cur_f0 = next_f0
                    except Exception as exc:
                        print(f"[studio] multi lyric f0 refresh skipped: {exc}", flush=True)
                    all_regions.append([round(s, 4), round(e, 4)])
                    type_counts["改词"] = type_counts.get("改词", 0) + 1
                    step_summaries.append(label)

                elif act == "stretch":
                    st_cfg = dict(step.get("stretch") or {})
                    iv = step["interval"]
                    s, e = float(iv[0]), float(iv[1])
                    bpm = float(song.get("bpm") or 120.0)
                    delta_beats = st_cfg.get("delta_beats")
                    delta_sec = st_cfg.get("delta_sec")
                    if delta_sec is None and delta_beats is not None:
                        delta_sec = float(delta_beats) * (60.0 / max(30.0, bpm))
                    if delta_sec is None:
                        raise RuntimeError("缺少节拍伸缩变化量（delta_beats 或 delta_sec）")
                    res = self.ops.apply_stretch(
                        cur_vocals,
                        step_dir,
                        start=s,
                        end=e,
                        delta_sec=float(delta_sec),
                        accompaniment_wav=cur_accomp,
                        sync_accompaniment=bool(st_cfg.get("sync_accompaniment", True)),
                        protect_consonant=bool(st_cfg.get("protect_consonant", True)),
                        f0_path=cur_f0 if (cur_f0 and cur_f0.is_file()) else None,
                        sentences=cur_sents or [],
                    )
                    cur_vocals = Path(res["audio_fixed"])
                    if res.get("accompaniment_fixed"):
                        cur_accomp = Path(res["accompaniment_fixed"])
                        accomp_changed = True
                    if res.get("f0_fixed") and Path(res["f0_fixed"]).is_file():
                        cur_f0 = Path(res["f0_fixed"])
                    if res.get("sentences_fixed"):
                        cur_sents = res["sentences_fixed"]
                        sents_changed = True
                    if res.get("duration"):
                        cur_duration = float(res["duration"])
                        duration_changed = True
                    all_regions.extend(res.get("regions") or [[round(s, 4), round(e + float(delta_sec), 4)]])
                    type_counts["节拍伸缩"] = type_counts.get("节拍伸缩", 0) + 1
                    step_summaries.append(label)

                elif act == "beautify":
                    b_cfg = dict(step.get("beautify") or {})
                    cat = str(b_cfg.get("category") or "all")
                    revert = bool(b_cfg.get("revert"))
                    explicit_ids = b_cfg.get("issue_ids")
                    iv = step.get("interval")
                    by_id = {str(x["id"]): x for x in cur_issues}
                    if explicit_ids:
                        target_ids = [str(iid) for iid in explicit_ids if str(iid) in by_id]
                    else:
                        target_ids = []
                        for iss in cur_issues:
                            if cat != "all" and str(iss.get("category") or "") != cat:
                                continue
                            if iv is not None:
                                a, b = float(iv[0]), float(iv[1])
                                if float(iss.get("end", 0.0)) < a or float(iss.get("start", 0.0)) > b:
                                    continue
                            if revert and not iss.get("fixed"):
                                continue
                            if (not revert) and iss.get("fixed"):
                                continue
                            target_ids.append(str(iss["id"]))
                    if not target_ids:
                        raise RuntimeError("没有符合条件的可修复问题")

                    newly_selected: List[str] = []
                    for iid in target_ids:
                        was_fixed = bool(by_id[iid].get("fixed"))
                        if (not revert) and (not was_fixed):
                            newly_selected.append(iid)
                        by_id[iid]["fixed"] = not revert
                    if not revert and not newly_selected:
                        raise RuntimeError("选中范围内的问题均已修复")

                    if cur_f0 is not None and cur_f0.is_file():
                        shutil.copy2(cur_f0, step_dir / "f0_orig.npy")
                    if (work_dir / "detect_cache.json").is_file():
                        shutil.copy2(work_dir / "detect_cache.json", step_dir / "detect_cache.json")

                    if not revert:
                        new_set = set(newly_selected)
                        issues_for_worker = [dict(x, fixed=(str(x["id"]) in new_set)) for x in cur_issues]
                    else:
                        issues_for_worker = cur_issues

                    issues_for_worker = self._prepare_rhythm_fixes(song, issues_for_worker, cur_sents or [])
                    res = self.ops.apply_fix(
                        cur_vocals, step_dir, issues_for_worker, cur_sents or [], self.default_gpu
                    )
                    cur_vocals = Path(res["audio_fixed"])
                    if res.get("f0_fixed") and Path(res["f0_fixed"]).is_file():
                        cur_f0 = Path(res["f0_fixed"])
                    if res.get("sentences_fixed"):
                        cur_sents = res["sentences_fixed"]
                        sents_changed = True
                    issues_changed = True
                    all_regions.extend(res.get("regions") or [])
                    type_counts["美化修复"] = type_counts.get("美化修复", 0) + len(target_ids)
                    step_summaries.append(label)

                elif act == "mix":
                    mx = dict(step.get("mix") or {})
                    if cur_accomp is None:
                        raise RuntimeError("当前歌曲没有伴奏分轨，无法混音")
                    vg = float(mx.get("vocal_gain") or 0.0)
                    ag = float(mx.get("accomp_gain") or 0.0)
                    mix_override = (vg, ag)
                    type_counts["混音"] = type_counts.get("混音", 0) + 1
                    step_summaries.append(label)

                elif act == "midi":
                    midi_cfg = dict(step.get("midi") or {})
                    if cur_accomp is None:
                        raise RuntimeError("当前歌曲没有伴奏分轨，无法编辑伴奏 MIDI")
                    new_acc, midi_meta, resolved_notes, next_fixed_stems = self._run_midi_step(
                        song,
                        step_dir=step_dir,
                        cur_accomp=cur_accomp,
                        cur_fixed_stems=cur_fixed_stems,
                        midi_cfg=midi_cfg,
                        interval=step.get("interval"),
                    )
                    cur_accomp = new_acc
                    accomp_changed = True
                    if next_fixed_stems is not None:
                        cur_fixed_stems = next_fixed_stems
                        fixed_stems_changed = True
                    iv = step.get("interval")
                    if iv and len(iv) == 2:
                        all_regions.append([round(float(iv[0]), 4), round(float(iv[1]), 4)])
                    if midi_cfg.get("stem_id"):
                        pending_stem_midis.append(
                            (str(midi_cfg["stem_id"]), resolved_notes, midi_meta["instrument"])
                        )
                    type_counts["伴奏 MIDI"] = type_counts.get("伴奏 MIDI", 0) + 1
                    step_summaries.append(label)

                else:
                    raise RuntimeError(f"复合计划不支持的步骤类型：{act!r}")

            if job.get("cancelled"):
                raise _JobCancelled()

            job["progress"] = 88
            job["message"] = "混音并保存原子操作快照…"

            f0_commit = work_dir / "f0_fixed.npy"
            if cur_f0 is not None and cur_f0.is_file() and cur_f0.resolve() != f0_commit.resolve():
                shutil.copy2(cur_f0, f0_commit)

            audio_override: Optional[Path] = None
            if mix_override is not None and cur_accomp is not None:
                vg, ag = mix_override
                self.set_mix_params(song_id, vg, ag)
                audio_override = stage_dir / "mixed_override.wav"
                orig_mix = Path(song["wav_path"]) if song.get("wav_path") and Path(song["wav_path"]).is_file() else None
                self.ops.mix_stems(
                    self.orig_vocals_path(song),
                    cur_vocals,
                    cur_accomp,
                    audio_override,
                    mode="stems",
                    vocal_gain=vg,
                    accomp_gain=ag,
                    original_mix=orig_mix,
                )

            if issues_changed:
                song["issues"] = cur_issues
            if duration_changed:
                song["duration"] = cur_duration
            for sid_p, notes_p, inst_p in pending_stem_midis:
                try:
                    self.save_stem_midi(song_id, sid_p, notes_p, instrument=inst_p)
                except Exception as exc:
                    print(f"[studio] pending stem midi persist skipped: {exc}", flush=True)

            if action == "recipe" and plan.get("recipe"):
                rec = plan["recipe"]
                iv = plan.get("interval") or [0.0, 0.0]
                summary = f"配方：{rec['label']}（{float(iv[0]):.1f}–{float(iv[1]):.1f}s）"
            else:
                joined = " → ".join(step_summaries)
                span_tag = ""
                if all_regions:
                    lo = min(float(r[0]) for r in all_regions)
                    hi = max(float(r[1]) for r in all_regions)
                    span_tag = f" · {lo:.1f}–{hi:.1f}s"
                summary = f"复合编辑（{len(steps)} 步{span_tag}）：{joined[:56]}{'…' if len(joined) > 56 else ''}"

            fixed_ids = sorted(str(x["id"]) for x in (song.get("issues") or []) if x.get("fixed"))
            self._finalize_version(
                song,
                job,
                operation=action,
                summary=summary,
                edited_vocals=cur_vocals,
                accompaniment_wav=cur_accomp if accomp_changed else None,
                fixed_stems_dir=cur_fixed_stems if fixed_stems_changed else None,
                f0_fixed_path=f0_commit if f0_commit.is_file() else None,
                sentences_fixed=cur_sents if sents_changed else song.get("sentencesFixed"),
                regions=all_regions,
                issue_ids=fixed_ids,
                type_counts=type_counts,
                audio_override=audio_override,
                extra_meta={
                    "steps": steps,
                    "step_summaries": step_summaries,
                    "recipe": plan.get("recipe"),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)

    def _write_fixed_stem_midi(
        self,
        out_dir: Path,
        stem_id: str,
        notes: Sequence[Mapping[str, Any]],
        instrument: str,
    ) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        norm: List[Dict[str, Any]] = []
        for n in notes:
            s = round(float(n.get("start", 0.0)), 4)
            e = round(float(n.get("end", 0.0)), 4)
            if e <= s:
                continue
            norm.append({
                "start": s,
                "end": e,
                "midi": max(0, min(127, int(n.get("midi", 60)))),
                "velocity": max(1, min(127, int(n.get("velocity", 84)))),
            })
        norm.sort(key=lambda x: (x["start"], x["midi"]))
        inst_key = midi_synth.resolve_instrument(instrument or stem_id)
        inst_meta = midi_synth.INSTRUMENTS[inst_key]
        is_drum = bool(inst_meta["is_drum"])
        pitches = [n["midi"] for n in norm]
        payload = {
            "stem_id": stem_id,
            "kind": stem_id,
            "instrument": inst_key,
            "is_drum": is_drum,
            "note_count": len(norm),
            "midi_range": [min(pitches), max(pitches)] if pitches else [],
            "notes": norm,
        }
        jp = stem_midi_mod.midi_json_path(out_dir, stem_id)
        jp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        try:
            midi_synth.write_midi_file(
                norm,
                stem_midi_mod.midi_file_path(out_dir, stem_id),
                program=int(inst_meta["program"]),
                is_drum=is_drum,
            )
        except Exception:
            pass

    def _update_fixed_stems_after_midi(
        self,
        song: Dict[str, Any],
        *,
        cur_fixed_stems: Optional[Path],
        out_dir: Path,
        synth_wav: Path,
        inst: str,
        notes: Sequence[Mapping[str, Any]],
        blend_mode: str,
        region: Optional[Sequence[float]],
        replaced_stem_id: Optional[str],
    ) -> Optional[Path]:
        if not synth_wav.is_file():
            return cur_fixed_stems
        out_dir.mkdir(parents=True, exist_ok=True)
        if cur_fixed_stems is not None and cur_fixed_stems.is_dir():
            for fp in cur_fixed_stems.iterdir():
                if fp.is_file():
                    shutil.copy2(fp, out_dir / fp.name)

        orig_stems_by_id: Dict[str, Path] = {}
        for s in song.get("stems") or []:
            sid = str(s.get("id") or "")
            p_str = s.get("path")
            if sid and p_str and Path(p_str).is_file():
                orig_stems_by_id[sid] = Path(p_str)

        def _src_wav(sid: str) -> Optional[Path]:
            cand = out_dir / f"{sid}.wav"
            if cand.is_file():
                return cand
            return orig_stems_by_id.get(sid)

        def _src_notes(sid: str) -> List[Dict[str, Any]]:
            d = stem_midi_mod.load_stem_midi(out_dir, sid)
            if d is not None:
                return list(d.get("notes") or [])
            orig_p = orig_stems_by_id.get(sid)
            if orig_p is not None:
                od = stem_midi_mod.load_stem_midi(orig_p.parent, sid)
                if od is not None:
                    return list(od.get("notes") or [])
            return []

        all_sub_ids: List[str] = []
        for sid in list(orig_stems_by_id.keys()) + [wp.stem for wp in out_dir.glob("*.wav")]:
            if sid.lower() in ("vocals", "vocal", "accompaniment"):
                continue
            if sid not in all_sub_ids:
                all_sub_ids.append(sid)

        def _outside_region(ns: Sequence[Mapping[str, Any]], rs: float, re_t: float) -> List[Dict[str, Any]]:
            return [
                dict(n)
                for n in ns
                if not (float(n.get("end", 0.0)) > rs and float(n.get("start", 0.0)) < re_t)
            ]

        if blend_mode == "replace_region":
            if region and len(region) == 2:
                rs, re_t = float(region[0]), float(region[1])
            else:
                rs, re_t = 0.0, float(song.get("duration") or sf.info(str(synth_wav)).duration)
            active_new = [
                dict(n)
                for n in notes
                if float(n.get("end", 0.0)) > rs and float(n.get("start", 0.0)) < re_t
            ]
            to_mask = [replaced_stem_id] if replaced_stem_id else list(all_sub_ids)
            for sid in to_mask:
                sw = _src_wav(sid)
                if sw is not None:
                    midi_synth.mask_wav_region(sw, out_dir / f"{sid}.wav", [rs, re_t])
                sn = _src_notes(sid)
                if sn or stem_midi_mod.midi_json_path(out_dir, sid).is_file():
                    self._write_fixed_stem_midi(out_dir, sid, _outside_region(sn, rs, re_t), sid)
            midi_synth.mix_wav_tracks(_src_wav(inst), synth_wav, out_dir / f"{inst}.wav")
            self._write_fixed_stem_midi(out_dir, inst, _src_notes(inst) + active_new, inst)
            acc_base_notes = _src_notes("accompaniment")
            acc_next = (
                _outside_region(acc_base_notes, rs, re_t) + active_new
                if replaced_stem_id is None
                else acc_base_notes + active_new
            )
            self._write_fixed_stem_midi(out_dir, "accompaniment", acc_next, "piano")

        elif blend_mode == "replace_stem":
            to_zero = (
                [replaced_stem_id]
                if (replaced_stem_id and replaced_stem_id != inst)
                else [sid for sid in all_sub_ids if sid != inst]
            )
            for sid in to_zero:
                sw = _src_wav(sid)
                if sw is not None:
                    midi_synth.write_silence_like(sw, out_dir / f"{sid}.wav")
                if _src_notes(sid) or stem_midi_mod.midi_json_path(out_dir, sid).is_file():
                    self._write_fixed_stem_midi(out_dir, sid, [], sid)
            shutil.copy2(synth_wav, out_dir / f"{inst}.wav")
            self._write_fixed_stem_midi(out_dir, inst, notes, inst)
            if replaced_stem_id is None:
                self._write_fixed_stem_midi(out_dir, "accompaniment", notes, inst)

        else:  # layer
            midi_synth.mix_wav_tracks(_src_wav(inst), synth_wav, out_dir / f"{inst}.wav")
            self._write_fixed_stem_midi(out_dir, inst, _src_notes(inst) + list(notes), inst)
            self._write_fixed_stem_midi(
                out_dir, "accompaniment", _src_notes("accompaniment") + list(notes), "piano"
            )

        return out_dir

    def _run_midi_step(
        self,
        song: Dict[str, Any],
        *,
        step_dir: Path,
        cur_accomp: Path,
        cur_fixed_stems: Optional[Path] = None,
        midi_cfg: Dict[str, Any],
        interval: Optional[Sequence[float]],
    ) -> Tuple[Path, Dict[str, Any], List[Dict[str, Any]], Optional[Path]]:
        """在临时目录中渲染 MIDI 音符（或按和弦生成织体）并与当前伴奏融合。"""
        inst = midi_synth.resolve_instrument(midi_cfg.get("instrument"), pattern=midi_cfg.get("pattern"))
        pattern = midi_cfg.get("pattern")
        blend_mode = str(midi_cfg.get("blend_mode") or "layer").strip().lower()
        gain_db = float(midi_cfg.get("gain_db", -3.0))
        reverb = float(midi_cfg.get("reverb", 0.2))
        stem_id = str(midi_cfg.get("stem_id") or "").strip() or None

        raw_notes = midi_cfg.get("notes")
        if raw_notes:
            notes = [
                {
                    "start": float(n["start"]),
                    "end": float(n["end"]),
                    "midi": int(n["midi"]),
                    "velocity": int(n.get("velocity", 84)),
                }
                for n in raw_notes
            ]
        elif pattern:
            prof = self.get_music_profile(song) or {}
            dur = float(song.get("duration") or sf.info(str(cur_accomp)).duration)
            rs = float(interval[0]) if interval and len(interval) == 2 else 0.0
            re_t = float(interval[1]) if interval and len(interval) == 2 else dur
            notes = midi_synth.generate_arrangement_notes(
                prof.get("chords") or [],
                start=rs,
                end=re_t,
                bpm=float(song.get("bpm") or prof.get("bpm") or 120.0),
                time_signature=str(song.get("time_signature") or prof.get("time_signature") or "4/4"),
                pattern=str(pattern),
                key=prof.get("key"),
            )
        else:
            raise RuntimeError("请提供伴奏音符或选择自动编配织体")

        if not notes:
            raise RuntimeError("选区内未生成任何 MIDI 音符")

        orig_stem_wav: Optional[Path] = None
        replaced_stem_id: Optional[str] = None
        if blend_mode in ("replace_region", "replace_stem"):
            # 仅当显式指定非伴奏单轨（如 piano/drums/bass）时才只扣减该单轨；
            # 未指定 stem_id 或 stem_id="accompaniment" 表示替换选区/整曲的全部原伴奏
            if stem_id and stem_id.lower() != "accompaniment":
                replaced_stem_id = stem_id
                if cur_fixed_stems is not None and (cur_fixed_stems / f"{stem_id}.wav").is_file():
                    orig_stem_wav = cur_fixed_stems / f"{stem_id}.wav"
                else:
                    for s in song.get("stems") or []:
                        if s.get("id") == stem_id or str(s.get("kind") or "").lower() == stem_id.lower():
                            p_str = s.get("path")
                            if p_str and Path(p_str).is_file():
                                orig_stem_wav = Path(p_str)
                                break

        out_wav = step_dir / "accompaniment_fixed.wav"
        synth_wav = step_dir / f"synth_{inst}.wav"
        meta = self.ops.render_midi_accompaniment(
            cur_accomp,
            out_wav,
            notes=notes,
            instrument=inst,
            blend_mode=blend_mode,
            gain_db=gain_db,
            reverb=reverb,
            region=interval,
            orig_stem_wav=orig_stem_wav,
            synth_out_wav=synth_wav,
        )
        next_fixed_stems = self._update_fixed_stems_after_midi(
            song,
            cur_fixed_stems=cur_fixed_stems,
            out_dir=step_dir / "fixed_stems",
            synth_wav=synth_wav,
            inst=inst,
            notes=notes,
            blend_mode=blend_mode,
            region=interval,
            replaced_stem_id=replaced_stem_id,
        )
        return Path(meta.get("accompaniment_fixed") or out_wav), meta, notes, next_fixed_stems

    def _do_midi_edit(self, job: Dict[str, Any], song: Dict[str, Any], plan: Dict[str, Any]) -> None:
        song_id = song["id"]
        work_dir = Path(song["work_dir"])
        cur_accomp = self.accompaniment_path(song)
        if cur_accomp is None:
            raise RuntimeError("当前歌曲没有伴奏分轨，请先分离人声和伴奏")

        midi_cfg = dict(plan.get("midi") or {})
        interval = plan.get("interval")
        tmp_dir = work_dir / f".midi_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            job["stage"] = "fix"
            job["progress"] = 28
            job["message"] = "合成 MIDI 乐器并与伴奏融合…"
            cur_fixed_stems = (work_dir / "fixed_stems") if (work_dir / "fixed_stems").is_dir() else None
            new_accomp, meta, resolved_notes, next_fixed_stems = self._run_midi_step(
                song,
                step_dir=tmp_dir,
                cur_accomp=cur_accomp,
                cur_fixed_stems=cur_fixed_stems,
                midi_cfg=midi_cfg,
                interval=interval,
            )
            if midi_cfg.get("stem_id"):
                try:
                    self.save_stem_midi(
                        song_id, str(midi_cfg["stem_id"]), resolved_notes, instrument=meta["instrument"]
                    )
                except Exception as exc:
                    print(f"[studio] save stem midi skipped: {exc}", flush=True)

            inst_label = midi_synth.INSTRUMENTS.get(meta["instrument"], {}).get("label", meta["instrument"])
            pat = midi_cfg.get("pattern")
            pat_label = midi_synth.PATTERNS.get(str(pat or ""), {}).get("label") if pat else None
            mode_tag = {"layer": "叠加", "replace_region": "局部替换", "replace_stem": "整轨替换"}.get(
                meta["blend_mode"], meta["blend_mode"]
            )
            desc = f"{inst_label}·{pat_label}" if pat_label else f"{inst_label} ({len(resolved_notes)} 音符)"
            span_tag = f"{float(interval[0]):.1f}–{float(interval[1]):.1f}s · " if (interval and len(interval) == 2) else ""
            summary = f"伴奏 MIDI：{desc}（{span_tag}{mode_tag}）"

            f0_cand = work_dir / "f0_fixed.npy"
            if not f0_cand.is_file():
                f0_cand = work_dir / "f0_orig.npy"

            job["progress"] = 85
            job["message"] = "保存伴奏编辑版本快照…"
            self._finalize_version(
                song,
                job,
                operation="midi",
                summary=summary,
                edited_vocals=self.active_vocals_path(song),
                accompaniment_wav=new_accomp,
                fixed_stems_dir=next_fixed_stems,
                f0_fixed_path=f0_cand if f0_cand.is_file() else None,
                sentences_fixed=song.get("sentencesFixed"),
                regions=[interval] if (interval and len(interval) == 2) else (),
                type_counts={"伴奏 MIDI": 1},
                extra_meta={
                    "interval": interval,
                    "instrument": meta["instrument"],
                    "pattern": pat,
                    "blend_mode": meta["blend_mode"],
                    "gain_db": meta["gain_db"],
                    "engine": meta["engine"],
                    "fx_engine": meta["fx_engine"],
                    "note_count": len(resolved_notes),
                    "stem_id": midi_cfg.get("stem_id"),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # 端到端伴奏编辑（Beat This! + 可编辑和弦轨 + MIDI-SAG / Stable Audio 3）
    # ------------------------------------------------------------------
    def _load_beat_grid(self, song: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        p = work / "beat_grid.json"
        if p.is_file():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _load_or_init_chords(self, song: Dict[str, Any]) -> Dict[str, Any]:
        work = Path(song.get("work_dir") or (self.data_dir / song["id"]))
        p = work / "chords.json"
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("segments"), list):
                    return data
            except (OSError, json.JSONDecodeError):
                pass
        dur = float(song.get("duration") or 0.0)
        if dur <= 0.0:
            v = self.active_vocals_path(song)
            if v.is_file():
                dur = float(sf.info(str(v)).duration)
        prof = self.get_music_profile(song)
        bg = self._load_beat_grid(song)
        chords = arrange_mod.init_chords_from_profile(prof, bg, max(dur, 1.0))
        if work.is_dir():
            tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
            tmp.write_text(json.dumps(chords, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            os.replace(tmp, p)
        return chords

    def get_arrange_state(self, song_id: str) -> Dict[str, Any]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        bg = self._load_beat_grid(song)
        chords = self._load_or_init_chords(song)
        for seg in chords.get("segments") or []:
            seg["display"] = arrange_mod.display_chord_label(str(seg.get("chord") or "N"))
        return {
            "beatGrid": bg,
            "structure": structure.read(Path(song["work_dir"])),
            "chords": chords,
            "hasAccompaniment": arrange_mod.has_usable_backing(
                self.accompaniment_path(song), self.active_vocals_path(song)
            ),
            "stylePresets": arrange_mod.ARRANGE_STYLE_PRESETS,
            "chordStylePresets": arrange_mod.CHORD_STYLE_PRESETS,
        }

    def _apply_partial_chord_edits(
        self,
        song_id: str,
        edits: Sequence[Mapping[str, Any]],
    ) -> Dict[str, Any]:
        """将局部 [{start, end, chord}] 覆盖合并进现有 chords.json 并落盘。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        existing = self._load_or_init_chords(song)
        base_segs = [dict(s) for s in (existing.get("segments") or [])]
        if not edits:
            return existing
        for ed in edits:
            es = float(ed.get("start", 0.0))
            ee = float(ed.get("end", es))
            if ee <= es + 1e-3:
                continue
            btc = arrange_mod.normalize_chord_label(str(ed.get("chord") or "N"))
            matched = False
            for seg in base_segs:
                ss = float(seg.get("start", 0.0))
                se = float(seg.get("end", ss))
                ov = min(se, ee) - max(ss, es)
                dur = max(1e-6, se - ss)
                if ov >= 0.45 * dur or (es <= (ss + se) * 0.5 <= ee):
                    seg["chord"] = btc
                    seg["display"] = arrange_mod.display_chord_label(btc)
                    matched = True
            if not matched:
                base_segs.append({
                    "bar": len(base_segs) + 1,
                    "start": round(es, 4),
                    "end": round(ee, 4),
                    "chord": btc,
                    "display": arrange_mod.display_chord_label(btc),
                })
        return self.save_arrange_chords(song_id, base_segs)

    def save_arrange_chords(
        self,
        song_id: str,
        segments: Sequence[Mapping[str, Any]],
        *,
        key: Optional[str] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        work = Path(song["work_dir"])
        existing = self._load_or_init_chords(song)
        cleaned = []
        for idx, s in enumerate(segments):
            a = max(0.0, float(s.get("start", 0.0)))
            b = max(a, float(s.get("end", a)))
            if b <= a + 1e-3:
                continue
            btc = arrange_mod.normalize_chord_label(str(s.get("chord") or "N"))
            cleaned.append({
                "bar": int(s.get("bar", idx + 1)),
                "start": round(a, 4),
                "end": round(b, 4),
                "chord": btc,
                "display": arrange_mod.display_chord_label(btc),
            })
        cleaned.sort(key=lambda x: x["start"])
        payload = {
            "key": key or existing.get("key") or "C",
            "mode": mode or existing.get("mode") or "major",
            "source": "user_edited",
            "segments": cleaned,
        }
        p = work / "chords.json"
        tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:6]}.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        return payload

    def start_structure(self, song_id: str, revision: Optional[str], audio_only: bool) -> str:
        job = self._new_job("arrange_structure", song_id, stage="analyze")
        job.update(revision=revision, audio_only=audio_only)
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_structure))
        return job["id"]

    def _do_structure(self, job):
        song = self.get_song(job["song_id"])
        if not song:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        if (structure.read(work) or {}).get("revision") != job["revision"]:
            raise structure.RevisionConflict("结构已更新，请重新加载")
        audio = work / "audio.wav"
        if not audio.is_file():
            audio = self.orig_vocals_path(song)
        job.update(progress=25, message="SongFormer 全曲分析与乐句融合…")
        track = structure.analyze(song, audio, self._load_beat_grid(song), self.default_gpu,
                                  audio_only=job["audio_only"])
        if job.get("cancelled"):
            raise _JobCancelled()
        structure.commit(work, track, job["revision"])
        mode = "乐句融合" if track["mode"] == "fusion" else "仅音频，请确认段落标签"
        job.update(status="done", stage="ready", progress=100,
                   message=f"已识别 {len(track['segments'])} 段（{mode}）")

    def start_arrange_beats(self, song_id: str, *, input_kind: str = "auto") -> str:
        job = self._new_job("arrange_beats", song_id, stage="analyze")
        job["arrange_cfg"] = {"input_kind": input_kind}
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_beats))
        return job["id"]

    def _do_arrange_beats(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        kind = str((job.get("arrange_cfg") or {}).get("input_kind") or "auto")
        orig_mix = work / "audio.wav"
        # beat_grid.json 与检测、画布均使用原始时间轴，不能对已伸缩的人声二次映射。
        vocals = self.orig_vocals_path(song)
        if kind == "vocals" or not (self.orig_accompaniment_path(song) and orig_mix.is_file()):
            src, actual_kind = vocals, "vocals"
        else:
            src, actual_kind = orig_mix, "mix"

        job["progress"] = 30
        job["message"] = "运行 Beat This! (DBN) 提取拍点与强拍…"
        bg_path = work / "beat_grid.json"
        bg = arrange_mod.detect_beats(src, bg_path, input_kind=actual_kind, gpu=self.default_gpu)
        if bg.get("bpm") and not song.get("bpm_user_set"):
            song["bpm"] = float(bg["bpm"])
        prof = self.get_music_profile(song, rebuild=True)

        track = structure.read(work)
        if track and not track["manual"] and not job.get("cancelled"):
            structure.align(track["segments"], track["duration"], bg)
            try:
                structure.commit(work, track, track["revision"])
            except structure.RevisionConflict:
                pass  # A simultaneous manual edit takes priority.

        # If user hasn't manually edited chords yet, re-align initial chords to new downbeats
        chords_path = work / "chords.json"
        existing_src = ""
        if chords_path.is_file():
            try:
                existing_src = str(json.loads(chords_path.read_text(encoding="utf-8")).get("source") or "")
            except Exception:
                pass
        if existing_src != "user_edited":
            dur = float(song.get("duration") or bg.get("duration_s") or 1.0)
            init_chords = arrange_mod.init_chords_from_profile(prof, bg, dur)
            chords_path.write_text(json.dumps(init_chords, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        self._save_song(song)
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = f"已识别 {bg.get('bpm')} BPM · {len(bg.get('downbeats') or [])} 个小节强拍"

    def start_arrange_harmonize(
        self,
        song_id: str,
        *,
        chord_style: str = "POP_STANDARD",
        key: str = "auto",
        mode: str = "major",
        chords_per_bar: int = 1,
    ) -> str:
        job = self._new_job("arrange_harmonize", song_id, stage="analyze")
        job["arrange_cfg"] = {
            "chord_style": chord_style,
            "key": key,
            "mode": mode,
            "chords_per_bar": int(chords_per_bar),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_harmonize))
        return job["id"]

    def _do_arrange_harmonize(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        cfg = job.get("arrange_cfg") or {}
        vocals = self.active_vocals_path(song)
        bg_path = work / "beat_grid.json"
        if not bg_path.is_file():
            job["progress"] = 18
            job["message"] = "先运行 Beat This! 提取拍点…"
            src = (work / "audio.wav") if (self.orig_accompaniment_path(song) and (work / "audio.wav").is_file()) else self.orig_vocals_path(song)
            arrange_mod.detect_beats(src, bg_path, input_kind="mix" if src.name == "audio.wav" else "vocals", gpu=self.default_gpu)

        key_val = str(cfg.get("key") or "auto")
        mode_val = str(cfg.get("mode") or "major")
        if key_val == "auto":
            prof = self.get_music_profile(song) or {}
            k_obj = prof.get("key") or {}
            if k_obj.get("tonic"):
                key_val = str(k_obj["tonic"])
                mode_val = str(k_obj.get("mode") or "major")

        job["progress"] = 45
        job["message"] = f"运行 GAME + AccoMontage2 生成和弦（{cfg.get('chord_style')}）…"
        chords_path = work / "chords.json"
        with tempfile.TemporaryDirectory(dir=work, prefix=".harm_") as td:
            mapped_grid, _ = _arrange_timeline(song, Path(td), bg_path)
            result_path = Path(td) / "chords.json"
            res = arrange_mod.harmonize_chords(
                vocals,
                mapped_grid,
                result_path,
                key=key_val,
                mode=mode_val,
                chord_style=str(cfg.get("chord_style") or "POP_STANDARD"),
                chords_per_bar=int(cfg.get("chords_per_bar") or 1),
                gpu=self.default_gpu,
            )
            if mapped_grid != bg_path:
                inverse = _word_time_mapper(song, song["sentencesFixed"], inverse=True)
                _map_chord_times(res, inverse)
                result_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
            result_path.replace(chords_path)
        job["status"] = "done"
        job["stage"] = "ready"
        job["progress"] = 100
        job["message"] = f"已生成 {len(res.get('segments') or [])} 段新和弦进行"

    def start_arrange_generate(
        self,
        song_id: str,
        *,
        prompt: str = "pop_ballad",
        start: Optional[float] = None,
        end: Optional[float] = None,
        use_prefix_context: bool = True,
        structure_revision: Optional[str] = None,
        snap_to_bars: bool = True,
        steps: int = 50,
        seed: int = 42,
    ) -> str:
        job = self._new_job("arrange_generate", song_id, stage="fix")
        job["arrange_cfg"] = {
            "prompt": prompt,
            "start": start,
            "end": end,
            "use_prefix_context": bool(use_prefix_context),
            "structure_revision": structure_revision,
            "snap_to_bars": bool(snap_to_bars),
            "steps": int(steps),
            "seed": int(seed),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_generate))
        return job["id"]

    def _generate_backing(
        self, song: Dict[str, Any], job: Dict[str, Any], cfg: Dict[str, Any],
        tmp_dir: Path, out_wav: Path,
    ) -> arrange_mod.ArrangeResult:
        """只生成临时伴奏，调用方在全部处理完成后发布一个版本。"""
        work = Path(song["work_dir"])
        vocals = self.active_vocals_path(song)
        cur_accomp = self.accompaniment_path(song)
        bg_path = work / "beat_grid.json"
        if not bg_path.is_file():
            job["progress"] = 15
            job["message"] = "自动提取 Beat This! 拍点网格…"
            src = (work / "audio.wav") if (self.orig_accompaniment_path(song) and (work / "audio.wav").is_file()) else self.orig_vocals_path(song)
            arrange_mod.detect_beats(src, bg_path, input_kind="mix" if src.name == "audio.wav" else "vocals", gpu=self.default_gpu)

        self._load_or_init_chords(song)
        chords_path = work / "chords.json"

        job["progress"] = 32
        job["message"] = "运行 MIDI-SAG 生成高保真伴奏…"
        bg_path, chords_path = _arrange_timeline(song, tmp_dir, bg_path, chords_path)
        if cfg.get("structure_revision"):
            track = structure.read(work)
            if not track or track["revision"] != cfg["structure_revision"]:
                raise RuntimeError("歌曲结构已更新，请重新加载后再生成")
            # Project only the reviewed music cuts into the temporary worker input.
            mapped = _word_time_mapper(song, song.get("sentencesFixed") or [])
            chords = json.loads(chords_path.read_text(encoding="utf-8"))
            chords["sections"] = [
                {"start": max(0.0, mapped(r["editStart"])) if i else 0.0, "label": r["label"]}
                for i, r in enumerate(track["segments"])
            ]
            chords_path = tmp_dir / "guided_chords.json"
            chords_path.write_text(json.dumps(chords), encoding="utf-8")
        return arrange_mod.generate_accompaniment_sag(
            vocals,
            bg_path,
            chords_path,
            out_wav,
            prompt=str(cfg.get("prompt") or "pop_ballad"),
            base_accomp_path=cur_accomp,
            start_s=cfg.get("start"),
            end_s=cfg.get("end"),
            use_prefix_context=bool(cfg.get("use_prefix_context", True)),
            snap_to_bars=bool(cfg.get("snap_to_bars", True)),
            steps=int(cfg.get("steps") or 50),
            seed=int(cfg.get("seed") or 42),
            gpu=self.default_gpu,
        )

    def _do_arrange_generate(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        cfg = job.get("arrange_cfg") or {}
        vocals = self.active_vocals_path(song)

        tmp_dir = work / f".arr_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            out_wav = tmp_dir / "accompaniment_fixed.wav"
            res = self._generate_backing(song, job, cfg, tmp_dir, out_wav)

            preset_label = next(
                (p["label"] for p in arrange_mod.ARRANGE_STYLE_PRESETS if p["id"] == cfg.get("prompt")),
                str(cfg.get("prompt") or "")[:24],
            )
            is_region = cfg.get("start") is not None and cfg.get("end") is not None
            span_tag = f"{res.start_s:.1f}–{res.end_s:.1f}s" if is_region else "整曲"
            summary = f"智能重编（MIDI-SAG）：{preset_label}（{span_tag}）"

            f0_cand = work / "f0_fixed.npy"
            if not f0_cand.is_file():
                f0_cand = work / "f0_orig.npy"

            job["progress"] = 86
            job["message"] = "保存伴奏版本快照…"
            self._finalize_version(
                song,
                job,
                operation="arrange",
                summary=summary,
                edited_vocals=vocals,
                accompaniment_wav=res.output_wav,
                f0_fixed_path=f0_cand if f0_cand.is_file() else None,
                sentences_fixed=song.get("sentencesFixed"),
                regions=[[res.start_s, res.end_s]] if is_region else (),
                type_counts={"智能重编": 1},
                extra_meta={
                    "engine": res.engine,
                    "prompt": cfg.get("prompt"),
                    "interval": [res.start_s, res.end_s],
                    "elapsed_s": res.elapsed_s,
                    "seed": cfg.get("seed"),
                    "use_prefix_context": cfg.get("use_prefix_context"),
                    "structure_revision": cfg.get("structure_revision"),
                    "sections": res.receipt.get("sections", []),
                    "windows": res.receipt.get("windows", []),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def start_arrange_restyle(
        self,
        song_id: str,
        *,
        prompt: str = "cinematic_strings",
        model: str = "medium",
        noise_level: float = 0.45,
        start: Optional[float] = None,
        end: Optional[float] = None,
        snap_to_bars: bool = True,
        seed: int = 42,
    ) -> str:
        job = self._new_job("arrange_restyle", song_id, stage="fix")
        job["arrange_cfg"] = {
            "prompt": prompt,
            "model": model,
            "noise_level": float(noise_level),
            "start": start,
            "end": end,
            "snap_to_bars": bool(snap_to_bars),
            "seed": int(seed),
        }
        job["_task"] = asyncio.create_task(self._run_locked(job, self._do_arrange_restyle))
        return job["id"]

    def _do_arrange_restyle(self, job: Dict[str, Any]) -> None:
        song = self.get_song(job["song_id"])
        if song is None:
            raise RuntimeError("歌曲不存在")
        work = Path(song["work_dir"])
        cfg = job.get("arrange_cfg") or {}
        cur_accomp = self.accompaniment_path(song)
        vocals = self.active_vocals_path(song)
        start, end = cfg.get("start"), cfg.get("end")
        snap = bool(cfg.get("snap_to_bars", True))
        tmp_dir = work / f".sa3_{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            model_tag = str(cfg.get("model") or "medium")
            out_wav = tmp_dir / "accompaniment_fixed.wav"
            bg_path, _ = _arrange_timeline(song, tmp_dir, work / "beat_grid.json")
            beats = []
            if snap and bg_path.is_file():
                beats = json.loads(bg_path.read_text(encoding="utf-8")).get("downbeats", [])
            generated = not arrange_mod.has_usable_backing(
                cur_accomp, vocals, start=start, end=end, downbeats=beats,
            )
            if generated:
                cur_accomp = tmp_dir / "initial.wav"
                initial = self._generate_backing(
                    song, job, {**cfg, "use_prefix_context": False}, tmp_dir, cur_accomp,
                )
                if job.get("cancelled"):
                    raise _JobCancelled()
                if start is not None:
                    start, end = initial.start_s, initial.end_s
                snap = False  # 两步必须处理同一段，避免重复吸附。
            job["progress"] = 63 if generated else 30
            job["message"] = f"运行 Stable Audio 3 ({model_tag}) 伴奏风格润色…"
            res = arrange_mod.restyle_accompaniment_sa3(
                cur_accomp,
                out_wav,
                prompt=str(cfg.get("prompt") or "cinematic_strings"),
                model=model_tag,
                noise_level=float(cfg.get("noise_level", 0.45)),
                start_s=start,
                end_s=end,
                beat_grid_path=bg_path if bg_path.is_file() else None,
                snap_to_bars=snap,
                seed=int(cfg.get("seed") or 42),
                gpu=self.default_gpu,
            )

            if generated:
                res.elapsed_s += initial.elapsed_s
                res.engine = f"{initial.engine}+{res.engine}"
            preset_label = next(
                (p["label"] for p in arrange_mod.ARRANGE_STYLE_PRESETS if p["id"] == cfg.get("prompt")),
                str(cfg.get("prompt") or "")[:24],
            )
            is_region = cfg.get("start") is not None and cfg.get("end") is not None
            span_tag = f"{res.start_s:.1f}–{res.end_s:.1f}s" if is_region else "整曲"
            summary = f"音色润色（SA3-{model_tag}）：{preset_label}（{span_tag} · 强度 {cfg.get('noise_level', 0.45):.2f}）"

            if generated:
                summary = "MIDI-SAG 配伴奏 + " + summary
            f0_cand = work / "f0_fixed.npy"
            if not f0_cand.is_file():
                f0_cand = work / "f0_orig.npy"

            job["progress"] = 86
            job["message"] = "保存伴奏版本快照…"
            self._finalize_version(
                song,
                job,
                operation="restyle",
                summary=summary,
                edited_vocals=vocals,
                accompaniment_wav=res.output_wav,
                f0_fixed_path=f0_cand if f0_cand.is_file() else None,
                sentences_fixed=song.get("sentencesFixed"),
                regions=[[res.start_s, res.end_s]] if is_region else (),
                type_counts={"音色润色": 1},
                extra_meta={
                    "engine": res.engine,
                    "prompt": cfg.get("prompt"),
                    "noise_level": cfg.get("noise_level"),
                    "interval": [res.start_s, res.end_s],
                    "elapsed_s": res.elapsed_s,
                    "seed": cfg.get("seed"),
                },
            )
            job["status"] = "done"
            job["stage"] = "ready"
            job["progress"] = 100
            job["message"] = summary
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def activate_version(self, song_id: str, run_id: str) -> Dict[str, Any]:
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        manifest = versions.activate_run(work_dir, run_id)
        # 重新从磁盘水合激活后的状态（含时长，便于回退伸缩版本）
        for key in ("f0Fixed", "melFixed", "sentencesFixed", "issues", "duration"):
            song.pop(key, None)
        self.hydrate(song)
        song["repair_run_id"] = run_id
        self._save_song(song)
        return manifest

    def _reset_song_state(self, song: Dict[str, Any]) -> None:
        song.pop("repair_run_id", None)
        song.pop("sentencesFixed", None)
        song.pop("melFixed", None)
        if song.get("f0Orig"):
            song["f0Fixed"] = {
                "hopSec": song["f0Orig"].get("hopSec", beautify.HOP_SEC),
                "hz": list(song["f0Orig"].get("hz") or []),
            }
        else:
            song.pop("f0Fixed", None)
        for iss in song.get("issues") or []:
            iss["fixed"] = False
        orig_wav = Path(song.get("wav_path") or "")
        if orig_wav.is_file():
            try:
                song["duration"] = float(sf.info(str(orig_wav)).duration)
            except Exception:
                pass
        self._save_song(song)

    def reset_to_original(self, song_id: str) -> None:
        """回退到原始未编辑状态（保留所有历史版本，随时可再次切换回去）。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        versions.deactivate_current(work_dir)
        self._reset_song_state(song)

    def delete_version(self, song_id: str, run_id: str) -> Optional[str]:
        """删除单个历史版本快照；若删的是当前激活版本，则自动回退到前一步或原始状态。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        was_current, fallback_run_id = versions.delete_run(work_dir, run_id)
        exports_dir = work_dir / "exports"
        if exports_dir.is_dir():
            for fp in list(exports_dir.iterdir()):
                if run_id in fp.name and fp.is_file():
                    fp.unlink(missing_ok=True)
        if was_current:
            if fallback_run_id:
                self.activate_version(song_id, fallback_run_id)
                return fallback_run_id
            self._reset_song_state(song)
            return None
        cur = versions.load_current(work_dir)
        return str(cur["run_id"]) if cur and cur.get("run_id") else None

    def clear_history(self, song_id: str) -> int:
        """清空全部历史版本快照与导出缓存，并回到原始未编辑状态。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")
        if self.running_jobs_for(song_id):
            raise RuntimeError("song has a running job")
        work_dir = Path(song["work_dir"])
        removed = versions.clear_all_runs(work_dir)
        exports_dir = work_dir / "exports"
        if exports_dir.is_dir():
            shutil.rmtree(exports_dir, ignore_errors=True)
        self._reset_song_state(song)
        return removed

    def update_word_timings(
        self,
        song_id: str,
        *,
        variant: str,
        updates: Sequence[Mapping[str, Any]],
    ) -> List[Dict[str, Any]]:
        """微调指定版本（orig 或 fixed）的逐字起止时间并持久化到磁盘与当前版本快照。"""
        song = self.get_song(song_id)
        if song is None:
            raise FileNotFoundError("song not found")

        v = str(variant or "orig").strip().lower()
        if v not in ("orig", "fixed"):
            raise ValueError(f"不支持的 variant：{variant!r}（仅支持 orig / fixed）")

        use_fixed = v == "fixed" and bool(song.get("sentencesFixed"))
        raw_sents = song.get("sentencesFixed") if use_fixed else (song.get("sentencesOrig") or song.get("sentences"))
        if not raw_sents:
            raise ValueError("歌曲尚未提取歌词时间轴")

        sents: List[Dict[str, Any]] = copy.deepcopy(list(raw_sents))
        by_idx: Dict[int, int] = {}
        for pos, s in enumerate(sents):
            idx_val = s.get("index")
            if idx_val is not None:
                by_idx[int(idx_val)] = pos

        duration = float(song.get("duration") or 0.0)
        touched_positions: set[int] = set()

        for upd in updates:
            s_idx = int(upd["sentence_index"])
            w_idx = int(upd["word_index"])
            pos = by_idx.get(s_idx, s_idx)
            if not (0 <= pos < len(sents)):
                raise ValueError(f"句子下标越界：{s_idx}")
            words = sents[pos].get("words") or []
            if not (0 <= w_idx < len(words)):
                raise ValueError(f"字下标越界：sentence={s_idx}, word={w_idx}")

            ns = float(upd["start"])
            ne = float(upd["end"])
            if ns < 0:
                raise ValueError("字起点不能为负")
            if duration > 0:
                ns = min(ns, max(0.0, duration - 0.02))
                ne = min(ne, duration)
            if ne < ns + 0.02 - 1e-6:
                raise ValueError(f"字时长至少 0.02s：{ns:.3f}–{ne:.3f}s")

            words[w_idx]["start"] = round(ns, 4)
            words[w_idx]["end"] = round(ne, 4)
            touched_positions.add(pos)

        for pos in touched_positions:
            words = sents[pos].get("words") or []
            valid = [w for w in words if float(w.get("end", 0.0)) > float(w.get("start", 0.0))]
            if valid:
                sents[pos]["start"] = round(min(float(w["start"]) for w in valid), 4)
                sents[pos]["end"] = round(max(float(w["end"]) for w in valid), 4)

        if use_fixed:
            song["sentencesFixed"] = sents
            work = Path(song["work_dir"])
            try:
                cur = versions.load_current(work)
            except (OSError, json.JSONDecodeError):
                cur = None
            if cur and cur.get("run_id"):
                try:
                    ed_path = versions.artifact_path(work, str(cur["run_id"]), "result/editor.json")
                    ed = json.loads(ed_path.read_text(encoding="utf-8"))
                    ed["sentencesFixed"] = sents
                    tmp = ed_path.with_name(f".{ed_path.name}.{os.getpid()}.tmp")
                    tmp.write_text(json.dumps(ed, ensure_ascii=False), encoding="utf-8")
                    os.replace(tmp, ed_path)
                except (FileNotFoundError, OSError, json.JSONDecodeError):
                    pass
        else:
            song["sentencesOrig"] = sents
            song["sentences"] = copy.deepcopy(sents)

        self._save_song(song)
        return sents
