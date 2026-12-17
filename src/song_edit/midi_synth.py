"""符号级伴奏 MIDI 编辑：编配生成、CPU 渲染（可选 pysfizz/pedalboard + 内置物理/FM合成）与融合。

主包保持零重依赖：仅需 numpy + soundfile（+ 可选 scipy/pysfizz/pedalboard）。
"""
from __future__ import annotations

import importlib.util
import io
import logging
import math
import os
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from .runtime import REPO

log = logging.getLogger(__name__)

SFZ_DIR = REPO / "pretrained" / "sfz"

DEFAULT_SR = 44100
BLEND_MODES: Tuple[str, ...] = ("layer", "replace_region", "replace_stem")

INSTRUMENTS: Dict[str, Dict[str, Any]] = {
    "piano": {"id": "piano", "label": "原声钢琴", "program": 0, "is_drum": False, "pan": 0.0},
    "epiano": {"id": "epiano", "label": "电钢琴", "program": 4, "is_drum": False, "pan": -0.08},
    "strings": {"id": "strings", "label": "弦乐铺底", "program": 48, "is_drum": False, "pan": 0.05},
    "bass": {"id": "bass", "label": "电贝斯", "program": 33, "is_drum": False, "pan": 0.0},
    "guitar": {"id": "guitar", "label": "木吉他", "program": 25, "is_drum": False, "pan": 0.14},
    "eguitar_clean": {"id": "eguitar_clean", "label": "清音电吉他", "program": 27, "is_drum": False, "pan": 0.16},
    "eguitar_dist": {"id": "eguitar_dist", "label": "失真电吉他", "program": 30, "is_drum": False, "pan": -0.16},
    "drums": {"id": "drums", "label": "鼓组", "program": 0, "is_drum": True, "pan": 0.0},
}

PATTERNS: Dict[str, Dict[str, Any]] = {
    "piano_chords": {"id": "piano_chords", "label": "钢琴柱式和弦", "instrument": "piano"},
    "piano_arp": {"id": "piano_arp", "label": "钢琴分解琶音", "instrument": "piano"},
    "strings_pad": {"id": "strings_pad", "label": "弦乐长音铺底", "instrument": "strings"},
    "bass_root": {"id": "bass_root", "label": "贝斯根音律动", "instrument": "bass"},
    "guitar_strum": {"id": "guitar_strum", "label": "木吉他扫弦分解", "instrument": "guitar"},
    "eguitar_arp": {"id": "eguitar_arp", "label": "清音电吉他分解", "instrument": "eguitar_clean"},
    "eguitar_power": {"id": "eguitar_power", "label": "失真电吉他强力和弦", "instrument": "eguitar_dist"},
    "drums_pop": {"id": "drums_pop", "label": "流行基础鼓组", "instrument": "drums"},
}

_NOTE_PC: Dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "DB": 1,
    "D": 2,
    "D#": 3, "EB": 3,
    "E": 4, "FB": 4,
    "F": 5, "E#": 5,
    "F#": 6, "GB": 6,
    "G": 7,
    "G#": 8, "AB": 8,
    "A": 9,
    "A#": 10, "BB": 10,
    "B": 11, "CB": 11,
}

_STEM_TO_INSTRUMENT = {
    "piano": "piano",
    "keys": "epiano",
    "strings": "strings",
    "bass": "bass",
    "guitar": "guitar",
    "eguitar": "eguitar_clean",
    "electric_guitar": "eguitar_clean",
    "clean_guitar": "eguitar_clean",
    "dist_guitar": "eguitar_dist",
    "distortion_guitar": "eguitar_dist",
    "rock_guitar": "eguitar_dist",
    "drums": "drums",
    "percussion": "drums",
    "other": "strings",
    "accompaniment": "piano",
}


def resolve_instrument(name: Optional[str], *, pattern: Optional[str] = None, fallback: str = "piano") -> str:
    if name:
        k = str(name).strip().lower()
        if k in INSTRUMENTS:
            return k
        if k in _STEM_TO_INSTRUMENT:
            return _STEM_TO_INSTRUMENT[k]
    if pattern and str(pattern).strip().lower() in PATTERNS:
        return PATTERNS[str(pattern).strip().lower()]["instrument"]
    return fallback if fallback in INSTRUMENTS else "piano"


# --------------------------------------------------------------------------
# 标准 MIDI 文件写入（零第三方库依赖）
# --------------------------------------------------------------------------
def _vlq(val: int) -> bytes:
    val = max(0, int(val))
    buf = [val & 0x7F]
    val >>= 7
    while val:
        buf.append((val & 0x7F) | 0x80)
        val >>= 7
    return bytes(reversed(buf))


def write_midi_file(
    notes: Sequence[Mapping[str, Any]],
    out_path: Path | str,
    *,
    bpm: float = 120.0,
    program: int = 0,
    is_drum: bool = False,
) -> Path:
    """将音符列表写入标准 SMF Type 0 `.mid` 文件。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tpq = 480
    bpm = max(30.0, min(300.0, float(bpm or 120.0)))
    us_per_beat = int(round(60_000_000.0 / bpm))
    ch = 9 if is_drum else 0
    prog = max(0, min(127, int(program)))

    events: List[Tuple[int, int, bytes]] = [
        (0, 0, b"\xFF\x51\x03" + us_per_beat.to_bytes(3, "big")),
        (0, 1, bytes([0xC0 | ch, prog])),
    ]
    for n in notes:
        try:
            s = max(0.0, float(n["start"]))
            e = max(s + 0.02, float(n["end"]))
            m = max(0, min(127, int(round(float(n["midi"])))))
            vel = max(1, min(127, int(round(float(n.get("velocity", 84))))))
        except (KeyError, TypeError, ValueError):
            continue
        t_on = int(round(s * (bpm / 60.0) * tpq))
        t_off = max(t_on + 1, int(round(e * (bpm / 60.0) * tpq)))
        events.append((t_on, 3, bytes([0x90 | ch, m, vel])))
        events.append((t_off, 2, bytes([0x80 | ch, m, 0])))

    events.sort(key=lambda x: (x[0], x[1]))
    track = bytearray()
    prev_tick = 0
    for tick, _prio, msg in events:
        track.extend(_vlq(tick - prev_tick))
        track.extend(msg)
        prev_tick = tick
    track.extend(b"\x00\xFF\x2F\x00")

    header = b"MThd" + struct.pack(">IHHH", 6, 0, 1, tpq)
    trk_hdr = b"MTrk" + struct.pack(">I", len(track))
    out.write_bytes(header + trk_hdr + bytes(track))
    return out


# --------------------------------------------------------------------------
# 和弦解析与自动编配生成
# --------------------------------------------------------------------------
def _parse_chord_pcs(name: str) -> Tuple[int, List[int]]:
    raw = str(name or "C").strip()
    m = re.match(r"^([A-Ga-g])([#b]?)(.*)$", raw)
    if not m:
        return 0, [0, 4, 7]
    root_str = (m.group(1) + m.group(2)).upper()
    root = _NOTE_PC.get(root_str, 0)
    qual = m.group(3).split("/")[0].lower()
    if "dim" in qual:
        ivs = [0, 3, 6]
    elif "aug" in qual:
        ivs = [0, 4, 8]
    elif "sus4" in qual:
        ivs = [0, 5, 7]
    elif "sus2" in qual:
        ivs = [0, 2, 7]
    elif qual.startswith("m") and not qual.startswith("maj"):
        ivs = [0, 3, 7, 10] if "7" in qual else [0, 3, 7]
    elif "maj7" in qual:
        ivs = [0, 4, 7, 11]
    elif "7" in qual:
        ivs = [0, 4, 7, 10]
    else:
        ivs = [0, 4, 7]
    return root, [(root + iv) % 12 for iv in ivs]


def _chord_voicing(chord_name: str, base_octave: int = 4) -> Tuple[int, List[int]]:
    root, pcs = _parse_chord_pcs(chord_name)
    base_root = 12 * (base_octave + 1) + root
    voicing = [base_root]
    for pc in pcs[1:]:
        p = 12 * (base_octave + 1) + pc
        while p <= voicing[-1]:
            p += 12
        voicing.append(p)
    return base_root, voicing


def _chord_at(chords: Sequence[Mapping[str, Any]], t: float, fallback_chord: str) -> Tuple[str, float]:
    for c in chords:
        cs = float(c.get("start", 0.0))
        ce = float(c.get("end", cs))
        if cs - 1e-4 <= t < ce - 1e-4:
            return str(c.get("chord") or fallback_chord), ce
    for c in chords:
        if float(c.get("start", 0.0)) >= t:
            return str(c.get("chord") or fallback_chord), float(c.get("end", t + 2.0))
    return fallback_chord, t + 4.0


def generate_arrangement_notes(
    chords: Sequence[Mapping[str, Any]] | None,
    *,
    start: float,
    end: float,
    bpm: float = 120.0,
    time_signature: str = "4/4",
    pattern: str = "strings_pad",
    key: Optional[Mapping[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """按和弦进行与拍号在 [start, end] 内生成紧贴律动的 MIDI 编配音符。"""
    pat = str(pattern or "strings_pad").strip().lower()
    if pat not in PATTERNS:
        raise ValueError(f"不支持的编配织体：{pattern!r}，可选 {tuple(PATTERNS)}")

    s0 = max(0.0, float(start))
    e0 = max(s0 + 0.05, float(end))
    bpm = max(30.0, min(300.0, float(bpm or 120.0)))
    beat = 60.0 / bpm
    try:
        beats_per_bar = max(1, min(12, int(str(time_signature or "4/4").split("/")[0])))
    except (TypeError, ValueError):
        beats_per_bar = 4

    fallback = "C"
    if key and key.get("tonic"):
        fallback = f"{key['tonic']}{'m' if key.get('mode') == 'minor' else ''}"
    chord_list = list(chords or [])
    notes: List[Dict[str, Any]] = []

    def _add(t_on: float, t_off: float, midi: int, vel: int) -> None:
        a = max(s0, t_on)
        b = min(e0, t_off)
        if b - a >= 0.03:
            notes.append({
                "start": round(a, 4),
                "end": round(b, 4),
                "midi": max(0, min(127, int(midi))),
                "velocity": max(1, min(127, int(vel))),
            })

    if pat == "strings_pad":
        t = s0
        while t < e0 - 0.04:
            cname, seg_end = _chord_at(chord_list, t, fallback)
            seg_end = min(e0, max(t + beat, seg_end))
            _root, voicing = _chord_voicing(cname, base_octave=4)
            for idx, m in enumerate(voicing[:3]):
                _add(t, seg_end, m, 74 - idx * 4)
            t = seg_end

    elif pat == "piano_chords":
        t = s0
        step_idx = 0
        while t < e0 - 0.04:
            cname, _ = _chord_at(chord_list, t, fallback)
            root, voicing = _chord_voicing(cname, base_octave=4)
            dur = min(beat * 0.92, e0 - t)
            vel = 84 if (step_idx % beats_per_bar == 0) else 68
            _add(t, t + dur, root - 12, vel)
            for m in voicing[:3]:
                _add(t, t + dur, m, vel - 6)
            t += beat
            step_idx += 1

    elif pat == "piano_arp":
        sub = beat * 0.5
        t = s0
        idx = 0
        while t < e0 - 0.03:
            cname, _ = _chord_at(chord_list, t, fallback)
            root, voicing = _chord_voicing(cname, base_octave=4)
            seq = [root - 12] + voicing[:3] + [voicing[0] + 12] + list(reversed(voicing[:2]))
            m = seq[idx % len(seq)]
            vel = 82 if (idx % (beats_per_bar * 2) == 0) else 68
            _add(t, t + sub * 1.35, m, vel)
            t += sub
            idx += 1

    elif pat == "bass_root":
        t = s0
        idx = 0
        while t < e0 - 0.04:
            cname, _ = _chord_at(chord_list, t, fallback)
            root, voicing = _chord_voicing(cname, base_octave=2)
            in_bar = idx % beats_per_bar
            if in_bar == 0:
                _add(t, t + beat * 0.9, root, 96)
            elif in_bar == 2 and beats_per_bar >= 4:
                fifth = voicing[2] - 12 if len(voicing) > 2 else root + 7
                _add(t, t + beat * 0.75, fifth, 82)
            else:
                _add(t + beat * 0.5, t + beat * 0.95, root, 74)
            t += beat
            idx += 1

    elif pat == "guitar_strum":
        sub = beat * 0.5
        t = s0
        idx = 0
        while t < e0 - 0.03:
            cname, _ = _chord_at(chord_list, t, fallback)
            root, voicing = _chord_voicing(cname, base_octave=3)
            pool = [root] + voicing[:3] + [voicing[0] + 12]
            if idx % 2 == 0:
                for k, m in enumerate(pool):
                    _add(t + k * 0.012, t + sub * 1.6, m, 80 - k * 4)
            else:
                for k, m in enumerate(pool[1:]):
                    _add(t + k * 0.01, t + sub * 1.1, m, 66 - k * 3)
            t += sub
            idx += 1

    elif pat == "eguitar_arp":
        sub = beat * 0.5
        t = s0
        idx = 0
        while t < e0 - 0.03:
            cname, _ = _chord_at(chord_list, t, fallback)
            root, voicing = _chord_voicing(cname, base_octave=3)
            third = voicing[1] if len(voicing) > 1 else root + 4
            fifth = voicing[2] if len(voicing) > 2 else root + 7
            seq = [root, fifth, root + 12, third]
            m = seq[idx % len(seq)]
            vel = 84 if (idx % (beats_per_bar * 2) == 0) else 70
            _add(t, t + sub * 1.45, m, vel)
            t += sub
            idx += 1

    elif pat == "eguitar_power":
        sub = beat * 0.5
        t = s0
        idx = 0
        while t < e0 - 0.03:
            cname, _ = _chord_at(chord_list, t, fallback)
            root, _voicing = _chord_voicing(cname, base_octave=2)
            power = [root, root + 7, root + 12]
            vel = 96 if (idx % 2 == 0) else 78
            for m in power:
                _add(t, t + sub * 0.88, m, vel)
            t += sub
            idx += 1

    elif pat == "drums_pop":
        sub = beat * 0.5
        t = s0
        step = 0
        steps_per_bar = beats_per_bar * 2
        while t < e0 - 0.02:
            pos = step % steps_per_bar
            # 踩镲八分音符打底
            _add(t, t + min(0.14, sub * 0.9), 42, 76 if pos % 2 == 0 else 58)
            # 底鼓：第1拍与第3拍反拍
            if pos == 0 or pos == 5 or (beats_per_bar >= 4 and pos == 4):
                _add(t, t + 0.22, 36, 102 if pos == 0 else 86)
            # 军鼓：2、4 拍
            if pos == 2 or (beats_per_bar >= 4 and pos == 6):
                _add(t, t + 0.20, 38, 96)
            # 小节头偶加吊镲
            if pos == 0 and step == 0:
                _add(t, t + min(0.8, e0 - t), 49, 88)
            t += sub
            step += 1

    notes.sort(key=lambda x: (x["start"], x["midi"]))
    return notes


# --------------------------------------------------------------------------
# 立体声物理 / FM 乐器音色合成 + 可选 pysfizz / pedalboard
# --------------------------------------------------------------------------
def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((float(midi) - 69.0) / 12.0))


def _env_adsr(n_samples: int, sr: int, a: float, d: float, s: float, r: float, note_samples: int) -> np.ndarray:
    a_n = max(1, int(round(a * sr)))
    d_n = max(1, int(round(d * sr)))
    r_n = max(1, int(round(r * sr)))
    env = np.empty(n_samples, dtype=np.float32)

    body_end = max(1, min(n_samples, note_samples))
    i = 0
    if a_n > 0:
        n1 = min(a_n, body_end)
        env[:n1] = np.linspace(0.0, 1.0, n1, dtype=np.float32)
        i = n1
    if i < body_end:
        n2 = min(d_n, body_end - i)
        if n2 > 0:
            env[i : i + n2] = np.linspace(1.0, s, n2, dtype=np.float32)
            i += n2
    if i < body_end:
        env[i:body_end] = s
    if body_end < n_samples:
        rem = n_samples - body_end
        start_val = float(env[body_end - 1]) if body_end > 0 else s
        if rem <= r_n:
            env[body_end:] = np.linspace(start_val, 0.0, rem, dtype=np.float32)
        else:
            env[body_end : body_end + r_n] = np.linspace(start_val, 0.0, r_n, dtype=np.float32)
            env[body_end + r_n :] = 0.0
    return env


def _stereo_pan(mono: np.ndarray, pan: float) -> np.ndarray:
    p = max(-1.0, min(1.0, float(pan)))
    ang = (p + 1.0) * (math.pi / 4.0)
    out = np.empty((mono.shape[0], 2), dtype=np.float32)
    out[:, 0] = mono * math.cos(ang)
    out[:, 1] = mono * math.sin(ang)
    return out


def _synth_pitched_note(instrument: str, midi: int, velocity: int, dur_s: float, sr: int) -> np.ndarray:
    amp = 0.24 * ((max(1, min(127, velocity)) / 127.0) ** 1.25)
    f0 = _midi_to_hz(midi)
    nyq = 0.45 * sr

    tail_s = {
        "piano": 0.45,
        "epiano": 0.35,
        "strings": 0.35,
        "bass": 0.14,
        "guitar": 0.35,
        "eguitar_clean": 0.40,
        "eguitar_dist": 0.35,
    }.get(instrument, 0.25)
    note_n = max(1, int(round(dur_s * sr)))
    total_n = note_n + int(round(tail_s * sr))
    t = np.arange(total_n, dtype=np.float32) / float(sr)

    if instrument == "piano":
        sig = np.zeros(total_n, dtype=np.float32)
        # 多泛音 + 轻微弦刚性偏移（Inharmonicity）与音高相关衰减
        bright = max(0.35, min(1.1, (90.0 - midi) / 50.0 + 0.5))
        for k, g in ((1, 1.0), (2, 0.45 * bright), (3, 0.24 * bright), (4, 0.12 * bright), (5, 0.06 * bright)):
            fk = f0 * k * (1.0 + 0.00018 * k * k)
            if fk >= nyq:
                break
            decay = np.exp(-t * (1.1 + 0.85 * k * (f0 / 261.6) ** 0.35)).astype(np.float32)
            sig += float(g) * np.sin(2.0 * math.pi * fk * t) * decay
        # 击弦锤音瞬间脉冲
        sig += 0.08 * np.sin(2.0 * math.pi * min(nyq, f0 * 7.5) * t) * np.exp(-t * 95.0)
        env = _env_adsr(total_n, sr, 0.004, 0.18, 0.72, 0.28, note_n)
        pan = max(-0.45, min(0.45, (midi - 60) / 48.0))
        return _stereo_pan(sig * env * amp, pan)

    if instrument == "epiano":
        mod = np.sin(2.0 * math.pi * (f0 * 7.0) * t) * np.exp(-t * 14.0) * (1.6 * (velocity / 127.0))
        carrier = np.sin(2.0 * math.pi * f0 * t + mod)
        warm = 0.55 * np.sin(2.0 * math.pi * f0 * t) + 0.22 * np.sin(2.0 * math.pi * (f0 * 2.0) * t) * np.exp(-t * 4.5)
        trem = 1.0 + 0.08 * np.sin(2.0 * math.pi * 4.5 * t)
        env = _env_adsr(total_n, sr, 0.006, 0.25, 0.65, 0.26, note_n)
        return _stereo_pan((0.65 * carrier + warm) * trem * env * amp, -0.06)

    if instrument == "strings":
        lfo = 0.003 * np.sin(2.0 * math.pi * 5.2 * t)
        sig_l = np.zeros(total_n, dtype=np.float32)
        sig_r = np.zeros(total_n, dtype=np.float32)
        for detune, pan_l, pan_r in ((-0.0045, 0.72, 0.36), (0.0, 0.6, 0.6), (0.0048, 0.36, 0.72)):
            f = f0 * (1.0 + detune)
            voice = np.zeros(total_n, dtype=np.float32)
            for k in range(1, 8):
                fk = f * k
                if fk >= nyq:
                    break
                amp_k = (1.0 / (k ** 1.15)) * (1.0 if k % 2 == 1 else 0.72)
                voice += float(amp_k) * np.sin(2.0 * math.pi * fk * (t + lfo))
            sig_l += voice * float(pan_l)
            sig_r += voice * float(pan_r)
        env = _env_adsr(total_n, sr, 0.16, 0.22, 0.85, 0.32, note_n)
        out = np.column_stack((sig_l, sig_r)).astype(np.float32)
        return out * (env[:, None] * (amp * 0.42))

    if instrument == "bass":
        sig = (
            1.0 * np.sin(2.0 * math.pi * f0 * t)
            + 0.42 * np.sin(2.0 * math.pi * min(nyq, f0 * 2.0) * t) * np.exp(-t * 5.5)
            + 0.16 * np.sin(2.0 * math.pi * min(nyq, f0 * 3.0) * t) * np.exp(-t * 11.0)
        ).astype(np.float32)
        env = _env_adsr(total_n, sr, 0.006, 0.14, 0.75, 0.10, note_n)
        return _stereo_pan(sig * env * (amp * 1.15), 0.0)

    # guitar / eguitar_clean / eguitar_dist: Karplus-Strong 物理拨弦模型（优先走 scipy.signal.lfilter 向量化 C 内核）
    period = max(2, int(round(sr / max(50.0, f0))))
    rng = np.random.default_rng(midi * 131 + total_n)
    noise_burst = rng.uniform(-1.0, 1.0, period).astype(np.float32)
    damp_base = 0.996 if instrument in ("eguitar_clean", "eguitar_dist") else 0.992
    damp = float(damp_base - min(0.06, (midi - 40) * 0.001))
    buf: Optional[np.ndarray] = None
    if importlib.util.find_spec("scipy") is not None:
        try:
            from scipy import signal as sp_signal

            excitation = np.zeros(total_n, dtype=np.float32)
            excitation[:period] = noise_burst
            a = np.zeros(period + 2, dtype=np.float64)
            a[0] = 1.0
            a[period] = -0.5 * damp
            a[period + 1] = -0.5 * damp
            buf = sp_signal.lfilter([1.0], a, excitation.astype(np.float64)).astype(np.float32)
        except Exception:
            buf = None
    if buf is None:
        buf = np.zeros(total_n, dtype=np.float32)
        buf[:period] = noise_burst
        half_damp = np.float32(0.5 * damp)
        for i in range(period, total_n):
            buf[i] = half_damp * (buf[i - period] + buf[i - period - 1])
    if instrument == "eguitar_dist":
        buf = np.tanh(4.2 * buf).astype(np.float32) * np.float32(0.65)
    env = _env_adsr(total_n, sr, 0.002, 0.2, 0.78, 0.24, note_n)
    pan = INSTRUMENTS.get(instrument, {}).get("pan", 0.14)
    return _stereo_pan(buf * env * (amp * 1.1), float(pan))


def _synth_drum_note(midi: int, velocity: int, sr: int, rng: np.random.Generator) -> np.ndarray:
    amp = 0.34 * ((max(1, min(127, velocity)) / 127.0) ** 1.15)
    if midi in (35, 36):  # Kick
        n = int(0.32 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        freq = 48.0 + 115.0 * np.exp(-t * 38.0)
        phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
        sig = np.sin(phase).astype(np.float32) * np.exp(-t * 9.5)
        sig += 0.25 * np.sin(2.0 * math.pi * 160.0 * t) * np.exp(-t * 65.0)
        return _stereo_pan(sig * (amp * 1.15), 0.0)

    if midi in (38, 40):  # Snare
        n = int(0.24 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        body = np.sin(2.0 * math.pi * 185.0 * t) * np.exp(-t * 22.0)
        nz = rng.standard_normal(n).astype(np.float32)
        hp = np.diff(nz, prepend=0.0)
        snare = (0.42 * body + 0.58 * hp * np.exp(-t * 16.0)).astype(np.float32)
        return _stereo_pan(snare * amp, -0.05)

    if midi in (42, 44):  # Closed Hi-Hat
        n = int(0.09 * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        nz = rng.standard_normal(n).astype(np.float32)
        metal = np.diff(np.diff(nz, prepend=0.0), prepend=0.0)
        sig = metal * np.exp(-t * 48.0)
        return _stereo_pan(sig.astype(np.float32) * (amp * 0.45), 0.22)

    if midi in (46, 49, 51, 52, 55, 57):  # Open HH / Crash / Ride
        dur = 0.42 if midi == 46 else 0.95
        n = int(dur * sr)
        t = np.arange(n, dtype=np.float32) / float(sr)
        nz = rng.standard_normal(n).astype(np.float32)
        metal = np.diff(np.diff(nz, prepend=0.0), prepend=0.0)
        sig = metal * np.exp(-t * (6.5 if midi == 46 else 3.2))
        return _stereo_pan(sig.astype(np.float32) * (amp * 0.42), -0.25 if midi == 49 else 0.25)

    # Toms / Percussion
    n = int(0.28 * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    base_f = 75.0 + max(0, midi - 41) * 8.0
    freq = base_f + base_f * 0.7 * np.exp(-t * 28.0)
    phase = 2.0 * math.pi * np.cumsum(freq) / float(sr)
    sig = np.sin(phase).astype(np.float32) * np.exp(-t * 11.0)
    return _stereo_pan(sig * amp, 0.1)


def _builtin_reverb_and_limit(stereo: np.ndarray, sr: int, reverb: float) -> np.ndarray:
    """轻量立体声梳状延迟混响 + 柔和防削波。"""
    amt = max(0.0, min(1.0, float(reverb)))
    if amt > 0.01:
        wet = np.zeros_like(stereo)
        for d_ms, g_l, g_r in ((29.7, 0.42, 0.28), (43.1, 0.26, 0.40), (67.3, 0.22, 0.24)):
            d = int(round((d_ms / 1000.0) * sr))
            if 0 < d < stereo.shape[0]:
                wet[d:, 0] += stereo[:-d, 0] * g_l + stereo[:-d, 1] * (g_r * 0.35)
                wet[d:, 1] += stereo[:-d, 1] * g_r + stereo[:-d, 0] * (g_l * 0.35)
        stereo = stereo * (1.0 - 0.15 * amt) + wet * (0.28 * amt)
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak > 0.96:
        stereo = stereo * (0.96 / peak)
    return np.clip(stereo, -0.98, 0.98).astype(np.float32)


def _postprocess_audio(stereo: np.ndarray, sr: int, reverb: float) -> Tuple[np.ndarray, str]:
    amt = max(0.0, min(1.0, float(reverb)))
    if importlib.util.find_spec("pedalboard") is not None:
        try:
            import pedalboard  # type: ignore[import-not-found]

            board = pedalboard.Pedalboard([
                pedalboard.HighpassFilter(cutoff_frequency_hz=35.0),
                pedalboard.Reverb(room_size=0.35 + 0.4 * amt, wet_level=0.28 * amt, dry_level=1.0 - 0.12 * amt),
                pedalboard.Limiter(threshold_db=-0.5),
            ])
            proc = board(stereo.T.copy(), sr)
            return np.clip(proc.T, -0.98, 0.98).astype(np.float32), "pedalboard"
        except Exception as exc:
            log.debug("pedalboard 后处理失败，回退内置混响限幅：%s", exc)
    return _builtin_reverb_and_limit(stereo, sr, amt), "builtin"


def _find_sfz(instrument: str, sfz_path: Optional[Path | str] = None) -> Optional[Path]:
    if sfz_path:
        p = Path(sfz_path)
        if p.is_file():
            return p
    env_dir = os.environ.get("SONG_EDIT_SFZ_DIR")
    for base in ([Path(env_dir)] if env_dir else []) + [SFZ_DIR]:
        cand = base / f"{instrument}.sfz"
        if cand.is_file():
            return cand
    return None


def _map_playable_key(midi: int, playable: List[int], playable_set: set[int], *, is_drum: bool) -> int:
    if not playable_set or midi in playable_set:
        return midi
    if not is_drum:
        cands = [k for k in playable if (k % 12) == (midi % 12)]
        if cands:
            return min(cands, key=lambda k: abs(k - midi))
    return min(playable, key=lambda k: abs(k - midi))


def _render_with_pysfizz(
    notes: Sequence[Mapping[str, Any]],
    *,
    duration_s: float,
    sfz: Path,
    sr: int,
    is_drum: bool = False,
) -> Optional[np.ndarray]:
    if importlib.util.find_spec("pysfizz") is None:
        return None
    try:
        from pysfizz import _sfizz as sfizz_core  # type: ignore[import-not-found]
        from pysfizz.synth import suppress_stderr  # type: ignore[import-not-found]

        sfz_real = str(Path(sfz).resolve())
        block_size = 512
        core = sfizz_core.Synth(int(sr), block_size)
        core.enable_freewheeling()
        core.set_num_voices(128)
        with suppress_stderr():
            ok = core.load_sfz_file(sfz_real)
        if not ok or core.get_num_regions() <= 0:
            return None

        playable = [i for i in range(128) if len(core.get_regions_for_note(i)) > 0]
        playable_set = set(playable)
        total_n = max(1, int(round(duration_s * sr)))
        out = np.zeros((total_n, 2), dtype=np.float32)

        # 构建采样精确时间轴事件：(sample_idx, prio, is_on, pitch, vel) —— 先关再开防止同键抢音
        events: List[Tuple[int, int, bool, int, int]] = []
        for n in notes:
            try:
                s = max(0.0, float(n["start"]))
                e = max(s + 0.03, float(n["end"]))
                m = max(0, min(127, int(round(float(n["midi"])))))
                vel = max(1, min(127, int(round(float(n.get("velocity", 84))))))
            except (KeyError, TypeError, ValueError):
                continue
            if s >= duration_s:
                continue
            pitch = _map_playable_key(m, playable, playable_set, is_drum=is_drum)
            i_on = max(0, min(total_n - 1, int(round(s * sr))))
            i_off = int(round(e * sr))
            events.append((i_on, 1, True, pitch, vel))
            if i_off < total_n:
                events.append((max(i_on + 1, i_off), 0, False, pitch, 0))

        events.sort(key=lambda ev: (ev[0], ev[1]))
        ev_idx = 0
        n_ev = len(events)

        for pos in range(0, total_n, block_size):
            end_pos = min(total_n, pos + block_size)
            while ev_idx < n_ev and events[ev_idx][0] < end_pos:
                ev_s, _prio, is_on, pitch, vel = events[ev_idx]
                delay = max(0, ev_s - pos)
                if is_on:
                    core.note_on(delay, pitch, vel)
                else:
                    core.note_off(delay, pitch, 0)
                ev_idx += 1
            left, right = core.render_block()
            cnt = end_pos - pos
            out[pos:end_pos, 0] = left[:cnt]
            out[pos:end_pos, 1] = right[:cnt]
        return out
    except Exception:
        return None


def render_midi_notes(
    notes: Sequence[Mapping[str, Any]],
    *,
    duration_s: float,
    instrument: str = "piano",
    sr: int = DEFAULT_SR,
    sfz_path: Optional[Path | str] = None,
    reverb: float = 0.2,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """将 MIDI 音符列表离线渲染为立体声 `(N, 2)` float32 数组。"""
    inst = resolve_instrument(instrument)
    inst_info = INSTRUMENTS[inst]
    total_n = max(1, int(round(max(0.1, float(duration_s)) * sr)))
    buf = np.zeros((total_n, 2), dtype=np.float32)

    sfz = _find_sfz(inst, sfz_path)
    engine = "builtin"
    rendered = (
        _render_with_pysfizz(
            notes,
            duration_s=duration_s,
            sfz=sfz,
            sr=sr,
            is_drum=bool(inst_info["is_drum"]),
        )
        if sfz
        else None
    )
    if rendered is not None:
        buf = rendered
        engine = "pysfizz"
    else:
        rng = np.random.default_rng(42)
        is_drum = bool(inst_info["is_drum"])
        for n in notes:
            try:
                s = max(0.0, float(n["start"]))
                e = max(s + 0.03, float(n["end"]))
                m = max(0, min(127, int(round(float(n["midi"])))))
                vel = max(1, min(127, int(round(float(n.get("velocity", 84))))))
            except (KeyError, TypeError, ValueError):
                continue
            if s >= duration_s:
                continue
            chunk = (
                _synth_drum_note(m, vel, sr, rng)
                if is_drum
                else _synth_pitched_note(inst, m, vel, e - s, sr)
            )
            idx = int(round(s * sr))
            end_idx = min(total_n, idx + chunk.shape[0])
            if end_idx > idx:
                buf[idx:end_idx] += chunk[: end_idx - idx]

    buf, fx_engine = _postprocess_audio(buf, sr, reverb=reverb)
    return buf, {
        "engine": engine,
        "fx_engine": fx_engine,
        "instrument": inst,
        "note_count": len(notes),
        "sr": sr,
        "duration": round(total_n / float(sr), 4),
    }


def render_midi_preview_wav(
    notes: Sequence[Mapping[str, Any]],
    *,
    instrument: str = "piano",
    start: float = 0.0,
    end: Optional[float] = None,
    reverb: float = 0.2,
    sr: int = DEFAULT_SR,
    max_duration_s: float = 30.0,
) -> Tuple[bytes, Dict[str, Any]]:
    """截取指定时间窗内的 MIDI 音符，使用 SFZ + Pedalboard 渲染并编码为内存 WAV 字节。"""
    win_start = max(0.0, float(start or 0.0))
    if end is None:
        max_note_end = win_start + 0.5
        for n in notes:
            try:
                max_note_end = max(max_note_end, float(n["end"]))
            except (KeyError, TypeError, ValueError):
                continue
        win_end = max_note_end
    else:
        win_end = float(end)
    if win_end <= win_start:
        raise ValueError("预听区间无效：end 必须大于 start")

    span = min(float(max_duration_s), max(0.1, win_end - win_start))
    eff_end = win_start + span

    shifted: List[Dict[str, Any]] = []
    for n in notes:
        try:
            ns = float(n["start"])
            ne = float(n["end"])
            midi_val = int(round(float(n["midi"])))
            vel = max(1, min(127, int(round(float(n.get("velocity", 84))))))
        except (KeyError, TypeError, ValueError):
            continue
        if ne <= win_start or ns >= eff_end:
            continue
        local_s = max(0.0, ns - win_start)
        local_e = min(span, ne - win_start)
        if local_e <= local_s + 0.005:
            continue
        shifted.append({
            "start": local_s,
            "end": local_e,
            "midi": max(0, min(127, midi_val)),
            "velocity": vel,
        })

    if not shifted:
        raise ValueError("当前区间内没有可预听的 MIDI 音符")

    amt = max(0.0, min(1.0, float(reverb)))
    tail_s = min(1.2, 0.45 + 0.65 * amt)
    audio, meta = render_midi_notes(
        shifted,
        duration_s=span + tail_s,
        instrument=instrument,
        sr=sr,
        reverb=amt,
    )
    bio = io.BytesIO()
    sf.write(bio, np.clip(audio, -0.99, 0.99).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return bio.getvalue(), meta


# --------------------------------------------------------------------------
# 与原伴奏融合导出
# --------------------------------------------------------------------------
def _to_stereo_aligned(wav_path: Path, target_len: int, target_sr: int) -> np.ndarray:
    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if int(sr) != target_sr and data.shape[0] > 1:
        old_idx = np.linspace(0.0, 1.0, data.shape[0], endpoint=False)
        new_n = max(1, int(round(data.shape[0] * target_sr / float(sr))))
        new_idx = np.linspace(0.0, 1.0, new_n, endpoint=False)
        ch0 = np.interp(new_idx, old_idx, data[:, 0])
        ch1 = np.interp(new_idx, old_idx, data[:, 1])
        data = np.column_stack((ch0, ch1)).astype(np.float32)
    out = np.zeros((target_len, 2), dtype=np.float32)
    n = min(target_len, data.shape[0])
    out[:n] = data[:n]
    return out


def mask_wav_region(
    src_wav: Path,
    dst_wav: Path,
    region: Sequence[float],
    *,
    fade_s: float = 0.04,
) -> Path:
    """将指定区间 [rs, re] 内的音频用余弦包络平滑淡出至静音，区间外原样保留。"""
    data, sr = sf.read(str(src_wav), dtype="float32", always_2d=True)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    sr = int(sr)
    total_n = data.shape[0]
    rs = max(0.0, float(region[0]))
    re_t = min(float(total_n) / float(sr), float(region[1]))
    i0 = max(0, int(round(rs * sr)))
    i1 = min(total_n, int(round(re_t * sr)))
    out = data.copy()
    if i1 > i0:
        mask = np.zeros(total_n, dtype=np.float32)
        mask[i0:i1] = 1.0
        fade = min(int(fade_s * sr), (i1 - i0) // 2)
        if fade > 1:
            ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade))).astype(np.float32)
            mask[i0 : i0 + fade] = ramp
            mask[i1 - fade : i1] = ramp[::-1]
        out *= (1.0 - mask[:, None])
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), np.clip(out, -0.98, 0.98).astype(np.float32), sr, subtype="PCM_16")
    return dst_wav


def mix_wav_tracks(
    base_wav: Optional[Path],
    add_wav: Path,
    dst_wav: Path,
) -> Path:
    """将新增音轨叠加到基础音轨（或直接作为新音轨输出）。"""
    add_arr, sr = sf.read(str(add_wav), dtype="float32", always_2d=True)
    if add_arr.shape[1] == 1:
        add_arr = np.repeat(add_arr, 2, axis=1)
    elif add_arr.shape[1] > 2:
        add_arr = add_arr[:, :2]
    sr = int(sr)
    if base_wav is not None and Path(base_wav).is_file():
        base_arr = _to_stereo_aligned(Path(base_wav), add_arr.shape[0], sr)
        out = base_arr + add_arr
    else:
        out = add_arr.copy()
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), np.clip(out, -0.98, 0.98).astype(np.float32), sr, subtype="PCM_16")
    return dst_wav


def write_silence_like(ref_wav: Path, dst_wav: Path) -> Path:
    """按参考音频的长度与采样率写出静音立体声 WAV。"""
    info = sf.info(str(ref_wav))
    sr = int(info.samplerate or DEFAULT_SR)
    frames = max(1, int(info.frames or sr))
    dst_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(dst_wav), np.zeros((frames, 2), dtype=np.float32), sr, subtype="PCM_16")
    return dst_wav


def render_and_blend_accompaniment(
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
    """渲染 MIDI 音符并按指定模式融回原伴奏，输出新伴奏 WAV。"""
    mode = str(blend_mode or "layer").strip().lower()
    if mode not in BLEND_MODES:
        raise ValueError(f"不支持的伴奏融合模式：{blend_mode!r}，可选 {BLEND_MODES}")

    base, sr = sf.read(str(accompaniment_wav), dtype="float32", always_2d=True)
    if base.shape[1] == 1:
        base = np.repeat(base, 2, axis=1)
    elif base.shape[1] > 2:
        base = base[:, :2]
    sr = int(sr)
    total_n = base.shape[0]
    duration_s = float(total_n) / float(sr)

    active_notes = list(notes)
    if mode == "replace_region" and region is not None and len(region) == 2:
        rs, re_t = float(region[0]), float(region[1])
        active_notes = [n for n in active_notes if float(n.get("end", 0.0)) > rs and float(n.get("start", 0.0)) < re_t]

    synth, meta = render_midi_notes(
        active_notes,
        duration_s=duration_s,
        instrument=instrument,
        sr=sr,
        reverb=reverb,
    )
    gain_lin = float(10.0 ** (max(-36.0, min(18.0, float(gain_db))) / 20.0))
    synth *= gain_lin
    if synth_out_wav is not None:
        synth_out_wav = Path(synth_out_wav)
        synth_out_wav.parent.mkdir(parents=True, exist_ok=True)
        sf.write(
            str(synth_out_wav),
            np.clip(synth, -0.98, 0.98).astype(np.float32),
            sr,
            subtype="PCM_16",
        )

    out = base.copy()
    if mode == "layer":
        out = out + synth

    elif mode == "replace_region":
        if region is not None and len(region) == 2:
            rs = max(0.0, float(region[0]))
            re_t = min(duration_s, float(region[1]))
        else:
            rs, re_t = 0.0, duration_s
        i0 = max(0, int(round(rs * sr)))
        i1 = min(total_n, int(round(re_t * sr)))
        if i1 > i0:
            mask = np.zeros(total_n, dtype=np.float32)
            mask[i0:i1] = 1.0
            fade = min(int(0.04 * sr), (i1 - i0) // 2)
            if fade > 1:
                ramp = (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, fade))).astype(np.float32)
                mask[i0 : i0 + fade] = ramp
                mask[i1 - fade : i1] = ramp[::-1]
            if orig_stem_wav is not None and Path(orig_stem_wav).is_file():
                stem_arr = _to_stereo_aligned(Path(orig_stem_wav), total_n, sr)
                out = out - stem_arr * mask[:, None]
            else:
                # 未指定单轨时，平滑淡出选区内的全部原伴奏，再放入新乐器
                out = out * (1.0 - mask[:, None])
        out = out + synth

    elif mode == "replace_stem":
        if orig_stem_wav is not None and Path(orig_stem_wav).is_file():
            stem_arr = _to_stereo_aligned(Path(orig_stem_wav), total_n, sr)
            out = out - stem_arr + synth
        else:
            # 未指定单轨时，整曲伴奏全部替换为新渲染轨
            out = synth.copy()

    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 0.98:
        out = out * (0.98 / peak)

    out_wav = Path(out_wav)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), np.clip(out, -0.99, 0.99).astype(np.float32), sr, subtype="PCM_16")

    return {
        "accompaniment_fixed": str(out_wav),
        "engine": meta["engine"],
        "fx_engine": meta["fx_engine"],
        "instrument": meta["instrument"],
        "blend_mode": mode,
        "gain_db": round(float(gain_db), 2),
        "note_count": len(active_notes),
        "duration": round(duration_s, 4),
    }


def describe_capabilities() -> Dict[str, Any]:
    sfz_ready = {
        k: (_find_sfz(k) is not None) for k in INSTRUMENTS
    }
    return {
        "instruments": list(INSTRUMENTS.values()),
        "patterns": list(PATTERNS.values()),
        "blend_modes": [
            {"id": "layer", "label": "叠加新轨"},
            {"id": "replace_region", "label": "局部替换"},
            {"id": "replace_stem", "label": "整轨替换"},
        ],
        "has_pysfizz": importlib.util.find_spec("pysfizz") is not None,
        "has_pedalboard": importlib.util.find_spec("pedalboard") is not None,
        "sfz_available": sfz_ready,
    }
