"""歌曲乐理画像：调性、速度、人声音域、按小节的和弦进行。

只用已有产物（人声 F0、分轨 MIDI、BPM/拍号），纯 numpy 计算，毫秒级，
不跑任何模型。结果有两种形态：

- ``build_music_profile`` 返回完整字典（含逐段和弦），供工具按区间查询；
- ``profile_prompt_lines`` 压成几行中文摘要，直接塞进 system prompt。

估计都是启发式的（Krumhansl 调性模板 + 三和弦模板匹配），只用来给模型
「大致是什么调、这里伴奏是什么和弦」的方向感，不追求乐理分析级精度。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

NOTE_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")

# Krumhansl-Kessler 调性轮廓
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

MAJOR_SCALE = (0, 2, 4, 5, 7, 9, 11)
MINOR_SCALE = (0, 2, 3, 5, 7, 8, 10)

_DRUM_KINDS = {"drums", "drum", "percussion"}
_VOCAL_KINDS = {"vocals", "vocal"}
MAX_CHORD_SEGMENTS_IN_PROMPT = 32


def midi_name(m: float) -> str:
    n = int(round(m))
    return f"{NOTE_NAMES[n % 12]}{n // 12 - 1}"


def _hz_to_midi(hz: np.ndarray) -> np.ndarray:
    return 69.0 + 12.0 * np.log2(hz / 440.0)


# --------------------------------------------------------------------------
# 调性
# --------------------------------------------------------------------------
def estimate_key(chroma: np.ndarray) -> dict[str, Any] | None:
    """24 个大小调模板做皮尔逊相关，取最大者。"""
    c = np.asarray(chroma, dtype=float)
    if c.shape != (12,) or not np.isfinite(c).all() or c.sum() <= 1e-9:
        return None
    scores: list[tuple[float, int, str]] = []
    for tonic in range(12):
        for mode, prof in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
            r = np.corrcoef(c, np.roll(prof, tonic))[0, 1]
            scores.append((float(r) if np.isfinite(r) else -1.0, tonic, mode))
    scores.sort(reverse=True)
    best, second = scores[0], scores[1]
    tonic, mode = best[1], best[2]
    scale = MAJOR_SCALE if mode == "major" else MINOR_SCALE
    return {
        "tonic": NOTE_NAMES[tonic],
        "tonic_pc": tonic,
        "mode": mode,
        "name": f"{NOTE_NAMES[tonic]} {'大调' if mode == 'major' else '小调'}",
        "scale": [NOTE_NAMES[(tonic + s) % 12] for s in scale],
        "scale_pcs": sorted((tonic + s) % 12 for s in scale),
        "confidence": round(max(0.0, best[0]), 3),
        "margin": round(best[0] - second[0], 3),
    }


def _chroma_from_f0(f0_hz: Sequence[float] | np.ndarray, hop_sec: float) -> np.ndarray:
    hz = np.asarray(f0_hz if f0_hz is not None else [], dtype=float)
    chroma = np.zeros(12)
    voiced = hz[np.isfinite(hz) & (hz > 40.0)]
    if voiced.size == 0:
        return chroma
    pcs = np.mod(np.rint(_hz_to_midi(voiced)).astype(int), 12)
    np.add.at(chroma, pcs, float(hop_sec))
    return chroma


def _pitched_notes(stem_midis: Mapping[str, Mapping[str, Any]] | None) -> list[tuple[float, float, int, float]]:
    """把所有非鼓、非人声分轨的音符拍平成 (start, end, midi, weight)。

    同时存在 accompaniment 与细分乐器轨时只用细分轨，避免同一份伴奏算两遍。
    """
    if not stem_midis:
        return []
    usable = {
        k: v for k, v in stem_midis.items()
        if isinstance(v, Mapping)
        and not v.get("is_drum")
        and str(v.get("kind") or k).lower() not in _DRUM_KINDS | _VOCAL_KINDS
    }
    if len(usable) > 1 and "accompaniment" in usable:
        usable.pop("accompaniment")
    out: list[tuple[float, float, int, float]] = []
    for data in usable.values():
        for n in data.get("notes") or []:
            try:
                s, e, m = float(n["start"]), float(n["end"]), int(n["midi"])
            except (KeyError, TypeError, ValueError):
                continue
            if e <= s or not (0 <= m <= 127):
                continue
            vel = float(n.get("velocity") or 80) / 127.0
            out.append((s, e, m, max(0.05, vel)))
    return out


def _chroma_from_notes(notes: Iterable[tuple[float, float, int, float]], lo: float | None = None,
                       hi: float | None = None, bass_boost: bool = False) -> np.ndarray:
    chroma = np.zeros(12)
    active: list[tuple[float, int, float]] = []
    for s, e, m, w in notes:
        a = s if lo is None else max(s, lo)
        b = e if hi is None else min(e, hi)
        if b > a:
            active.append((b - a, m, w))
    lowest = min((m for _d, m, _w in active), default=None) if bass_boost else None
    for dur, m, w in active:
        weight = dur * w
        if lowest is not None and m <= lowest + 2:
            weight *= 1.6  # 低音更能决定和弦根音
        chroma[m % 12] += weight
    return chroma


# --------------------------------------------------------------------------
# 和弦
# --------------------------------------------------------------------------
_CHORD_TEMPLATES: list[tuple[str, int, tuple[int, ...]]] = []
for _root in range(12):
    _CHORD_TEMPLATES.append((f"{NOTE_NAMES[_root]}", _root, (0, 4, 7)))
    _CHORD_TEMPLATES.append((f"{NOTE_NAMES[_root]}m", _root, (0, 3, 7)))


def estimate_chord(chroma: np.ndarray, min_energy: float = 1e-3) -> str | None:
    c = np.asarray(chroma, dtype=float)
    total = c.sum()
    if total <= min_energy:
        return None
    c = c / total
    best_name, best_score = None, -math.inf
    for name, root, ivs in _CHORD_TEMPLATES:
        pcs = [(root + i) % 12 for i in ivs]
        inside = sum(c[p] for p in pcs)
        # 惩罚模板外能量；根音额外加一点权重，打破关系大小调的平局
        score = inside - 0.35 * (1.0 - inside) + 0.15 * c[root]
        if score > best_score:
            best_name, best_score = name, score
    if best_score < 0.25:
        return None
    return best_name


def _beats_per_bar(time_signature: str | None) -> int:
    try:
        num = int(str(time_signature or "4/4").split("/")[0])
        return num if 1 <= num <= 12 else 4
    except (TypeError, ValueError):
        return 4


def estimate_chords(
    notes: Sequence[tuple[float, float, int, float]],
    *,
    bpm: float,
    time_signature: str | None,
    duration_s: float,
) -> list[dict[str, Any]]:
    """按小节估计和弦，合并相邻同名小节。"""
    if not notes or duration_s <= 0:
        return []
    bpm = float(bpm) if bpm and bpm > 30 else 120.0
    bar = _beats_per_bar(time_signature) * 60.0 / bpm
    n_bars = max(1, int(math.ceil(duration_s / bar)))
    segs: list[dict[str, Any]] = []
    for i in range(n_bars):
        lo, hi = i * bar, min(duration_s, (i + 1) * bar)
        chord = estimate_chord(_chroma_from_notes(notes, lo, hi, bass_boost=True))
        if segs and segs[-1]["chord"] == chord:
            segs[-1]["end"] = round(hi, 2)
            segs[-1]["bars"] += 1
        else:
            segs.append({"start": round(lo, 2), "end": round(hi, 2), "chord": chord, "bars": 1})
    return [s for s in segs if s["chord"] is not None]


# --------------------------------------------------------------------------
# 汇总
# --------------------------------------------------------------------------
def vocal_range(f0_hz: Sequence[float] | np.ndarray) -> dict[str, Any] | None:
    hz = np.asarray(f0_hz if f0_hz is not None else [], dtype=float)
    voiced = hz[np.isfinite(hz) & (hz > 40.0)]
    if voiced.size < 10:
        return None
    m = _hz_to_midi(voiced)
    lo, med, hi = (float(np.percentile(m, p)) for p in (3, 50, 97))
    return {
        "low": int(round(lo)), "median": int(round(med)), "high": int(round(hi)),
        "low_name": midi_name(lo), "median_name": midi_name(med), "high_name": midi_name(hi),
    }


def build_music_profile(
    *,
    f0_hz: Sequence[float] | None,
    hop_sec: float,
    bpm: float | None,
    time_signature: str | None,
    duration_s: float,
    stem_midis: Mapping[str, Mapping[str, Any]] | None = None,
    has_accompaniment: bool = False,
) -> dict[str, Any]:
    notes = _pitched_notes(stem_midis)
    f0_in = f0_hz if f0_hz is not None else []
    vocal_chroma = _chroma_from_f0(f0_in, hop_sec)
    acc_chroma = _chroma_from_notes(notes)

    def _norm(c: np.ndarray) -> np.ndarray:
        s = c.sum()
        return c / s if s > 0 else c

    # 伴奏更能代表调性中心；人声给一半权重
    if acc_chroma.sum() > 0:
        combined = _norm(acc_chroma) + 0.5 * _norm(vocal_chroma)
        key_source = "accompaniment+vocals"
    else:
        combined = _norm(vocal_chroma)
        key_source = "vocals"
    key = estimate_key(combined)
    chords = estimate_chords(notes, bpm=bpm or 120.0, time_signature=time_signature, duration_s=duration_s)
    return {
        "key": key,
        "key_source": key_source if key else None,
        "bpm": round(float(bpm), 1) if bpm else None,
        "time_signature": time_signature or "4/4",
        "duration_s": round(float(duration_s), 2),
        "vocal_range": vocal_range(f0_in),
        "has_accompaniment": bool(has_accompaniment),
        "chords": chords,
    }


def chords_in(profile: Mapping[str, Any] | None, start: float | None, end: float | None) -> list[dict[str, Any]]:
    rows = list((profile or {}).get("chords") or [])
    if start is None or end is None:
        return rows
    return [c for c in rows if c["end"] > start and c["start"] < end]


def profile_prompt_lines(profile: Mapping[str, Any] | None,
                         start: float | None = None, end: float | None = None) -> list[str]:
    if not profile:
        return ["- 暂无乐理画像（歌曲尚未完成特征提取）"]
    lines: list[str] = []
    key = profile.get("key")
    if key:
        conf = key.get("confidence") or 0
        tag = "" if conf >= 0.6 else "（置信度一般，仅供参考）"
        lines.append(f"- 调性：{key['name']}，调内音 {' '.join(key['scale'])}{tag}")
    else:
        lines.append("- 调性：未能估计")
    meter = f"{profile.get('bpm') or '未知'} BPM，{profile.get('time_signature') or '4/4'}"
    lines.append(f"- 速度/拍号：{meter}")
    vr = profile.get("vocal_range")
    if vr:
        lines.append(
            f"- 人声音域：{vr['low_name']}–{vr['high_name']}（MIDI {vr['low']}–{vr['high']}，中位 {vr['median_name']}）"
        )
    chords = profile.get("chords") or []
    if chords:
        if start is not None and end is not None:
            local = chords_in(profile, start, end)
            if local:
                lines.append("- 选区内和弦：" + " → ".join(f"{c['chord']}({c['start']:.1f}s)" for c in local[:12]))
        shown = chords[:MAX_CHORD_SEGMENTS_IN_PROMPT]
        more = "…" if len(chords) > len(shown) else ""
        lines.append("- 全曲和弦（按小节估计）：" + " ".join(f"{c['chord']}@{c['start']:.0f}s" for c in shown) + more)
    elif profile.get("has_accompaniment"):
        lines.append("- 和弦：伴奏 MIDI 未提取，暂无和弦信息")
    return lines


def out_of_scale(pitches: Iterable[int], key: Mapping[str, Any] | None) -> list[int]:
    if not key:
        return []
    pcs = set(key.get("scale_pcs") or [])
    return [p for p in pitches if (p % 12) not in pcs]
