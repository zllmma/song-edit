#!/usr/bin/env python3
"""非人声分轨 Audio → MIDI 转录 worker —— 运行在 envs/separate 中。

- 音高乐器轨（piano / guitar / bass / other / accompaniment 等）：
  调用 Spotify basic-pitch（ONNX 后端，复音和弦转录），按乐器设定合理音域与最小音符时长；
- 打击乐轨（drums）：
  基于多频段瞬态能量检测映射到标准 GM 鼓组音高（Kick 36 / Snare 38 / Hi-Hat 42 / Tom 45 / Crash 49）。

每条分轨同时落盘 `<out-dir>/<stem_id>.mid` 与 `<out-dir>/<stem_id>.midi.json`，
stdout 最后一行输出 JSON 收据。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np
import pretty_midi
import soundfile as sf
from scipy import signal as scipy_signal

if __package__:
    from ._common import make_logger, rms
else:
    _workers_dir = str(Path(__file__).resolve().parent)
    _added = _workers_dir not in sys.path
    if _added:
        sys.path.insert(0, _workers_dir)
    try:
        from _common import make_logger, rms
    finally:
        if _added and sys.path and sys.path[0] == _workers_dir:
            sys.path.pop(0)

log = make_logger("stem_midi")


# 按乐器设定基础参数：(min_hz, max_hz, min_note_ms, onset_thresh, frame_thresh, gm_program)
INSTRUMENT_CFG: Dict[str, Tuple[float, float, float, float, float, int]] = {
    "bass": (32.7, 392.0, 80.0, 0.50, 0.30, 33),          # Electric Bass (finger)
    "guitar": (73.4, 1318.5, 65.0, 0.50, 0.30, 25),       # Acoustic Guitar (steel)
    "piano": (27.5, 4186.0, 58.0, 0.48, 0.30, 0),         # Acoustic Grand Piano
    "keys": (27.5, 4186.0, 58.0, 0.48, 0.30, 0),
    "strings": (55.0, 2637.0, 90.0, 0.50, 0.30, 48),      # String Ensemble 1
    "other": (45.0, 2200.0, 70.0, 0.52, 0.32, 80),        # Lead / Synth / Other
    "accompaniment": (36.7, 2637.0, 65.0, 0.52, 0.32, 0),
}

DRUM_LABELS: Dict[int, str] = {
    36: "Kick",
    38: "Snare",
    42: "Hi-Hat",
    45: "Tom",
    49: "Crash",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="非人声分轨批量 Audio → MIDI 转录")
    p.add_argument("--stems-json", required=True, help="JSON 文件：[{id, kind, path}, ...]")
    p.add_argument("--out-dir", required=True, help="输出目录")
    return p.parse_args()


def _load_mono(wav_path: Path, target_sr: int = 22050) -> Tuple[np.ndarray, int]:
    y, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = np.mean(y, axis=1, dtype=np.float32)
    if sr != target_sr and y.size > 0:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        sr = target_sr
    return np.ascontiguousarray(y, dtype=np.float32), int(sr)


def _rms_db(y: np.ndarray) -> float:
    if y.size == 0:
        return -120.0
    return 20.0 * math.log10(max(rms(y), 1e-8))


def _bandpass(y: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    nyq = 0.5 * sr
    lo_n = max(1e-4, min(0.99, lo / nyq))
    hi_n = max(lo_n + 1e-4, min(0.995, hi / nyq))
    sos = scipy_signal.butter(4, [lo_n, hi_n], btype="bandpass", output="sos")
    return scipy_signal.sosfiltfilt(sos, y).astype(np.float32)


def _transcribe_drums(wav_path: Path) -> Tuple[List[Dict[str, Any]], pretty_midi.PrettyMIDI]:
    """多频段瞬态鼓点检测，输出 GM 鼓组 MIDI 事件（Kick/Snare/Hi-Hat/Tom/Crash）。"""
    y, sr = _load_mono(wav_path, target_sr=22050)
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    pm.instruments.append(inst)

    if y.size < sr * 0.1 or _rms_db(y) < -52.0:
        return [], pm

    hop = 256
    # 4 个频段：底鼓 / 军鼓中频 / 桶鼓低中 / 踩镲与吊镲高频
    y_kick = _bandpass(y, sr, 35.0, 130.0)
    y_tom = _bandpass(y, sr, 130.0, 320.0)
    y_snare = _bandpass(y, sr, 280.0, 2600.0)
    y_hat = _bandpass(y, sr, 5000.0, 10500.0)

    duration = float(y.size) / float(sr)
    notes: List[Dict[str, Any]] = []

    def detect_band(
        sig: np.ndarray,
        midi_note: int,
        *,
        delta: float,
        min_gap_s: float,
        hit_dur_s: float,
        rel_floor: float,
    ) -> List[Dict[str, Any]]:
        if _rms_db(sig) < -54.0:
            return []
        env = librosa.onset.onset_strength(y=sig, sr=sr, hop_length=hop)
        if env.size < 4 or float(np.max(env)) <= 1e-6:
            return []
        env_norm = env / (float(np.percentile(env, 99.5)) + 1e-6)
        wait_frames = max(1, int(round(min_gap_s * sr / hop)))
        peaks = librosa.util.peak_pick(
            env_norm,
            pre_max=2,
            post_max=2,
            pre_avg=4,
            post_avg=4,
            delta=delta,
            wait=wait_frames,
        )
        out: List[Dict[str, Any]] = []
        win = max(128, int(0.035 * sr))
        peak_global = float(np.max(np.abs(sig))) + 1e-8
        for f in peaks:
            t = float(f * hop) / float(sr)
            s0 = int(round(t * sr))
            seg = sig[s0 : min(sig.size, s0 + win)]
            amp = float(np.max(np.abs(seg))) / peak_global if seg.size else 0.0
            if amp < rel_floor:
                continue
            vel = int(round(np.clip(35 + amp * 90, 35, 127)))
            out.append({
                "start": round(t, 4),
                "end": round(min(duration, t + hit_dur_s), 4),
                "midi": midi_note,
                "velocity": vel,
            })
        return out

    kicks = detect_band(y_kick, 36, delta=0.18, min_gap_s=0.09, hit_dur_s=0.10, rel_floor=0.14)
    snares = detect_band(y_snare, 38, delta=0.22, min_gap_s=0.10, hit_dur_s=0.10, rel_floor=0.16)
    hats = detect_band(y_hat, 42, delta=0.16, min_gap_s=0.06, hit_dur_s=0.07, rel_floor=0.12)
    toms = detect_band(y_tom, 45, delta=0.28, min_gap_s=0.11, hit_dur_s=0.11, rel_floor=0.22)

    # 避免同一瞬态同时触发 Kick + Tom 或 Snare + Tom（Tom 仅保留不与 Kick/Snare 重合的击打）
    kick_times = [n["start"] for n in kicks]
    snare_times = [n["start"] for n in snares]
    toms_filtered = [
        n for n in toms
        if all(abs(n["start"] - kt) > 0.04 for kt in kick_times)
        and all(abs(n["start"] - st) > 0.04 for st in snare_times)
    ]

    # 高能长尾高频击打升级为 Crash (49)
    for h in hats:
        s0 = int(round(h["start"] * sr))
        tail = y_hat[min(y_hat.size, s0 + int(0.05 * sr)) : min(y_hat.size, s0 + int(0.28 * sr))]
        head = y_hat[s0 : min(y_hat.size, s0 + int(0.05 * sr))]
        if tail.size > 64 and head.size > 64:
            ratio = float(np.sqrt(np.mean(tail ** 2))) / (float(np.sqrt(np.mean(head ** 2))) + 1e-8)
            if h["velocity"] >= 100 and ratio >= 0.45:
                h["midi"] = 49
                h["end"] = round(min(duration, h["start"] + 0.25), 4)

    notes = sorted(kicks + snares + hats + toms_filtered, key=lambda n: (n["start"], n["midi"]))
    for n in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=int(n["velocity"]),
                pitch=int(n["midi"]),
                start=float(n["start"]),
                end=float(n["end"]),
            )
        )
    return notes, pm


def _load_basic_pitch_model():
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model

    # 优先使用 ONNX 模型（免 TensorFlow，轻量且支持 CPU/CUDA）
    model_path = Path(str(ICASSP_2022_MODEL_PATH))
    onnx_candidate = model_path.with_suffix(".onnx")
    if onnx_candidate.is_file():
        return Model(onnx_candidate)
    if model_path.is_dir():
        for cand in model_path.parent.glob("*.onnx"):
            return Model(cand)
    return Model(ICASSP_2022_MODEL_PATH)


def _transcribe_pitched(
    wav_path: Path,
    kind: str,
    bp_model: Any,
) -> Tuple[List[Dict[str, Any]], pretty_midi.PrettyMIDI]:
    from basic_pitch.inference import predict

    cfg = INSTRUMENT_CFG.get(kind.lower(), INSTRUMENT_CFG["other"])
    min_hz, max_hz, min_ms, onset_th, frame_th, gm_program = cfg

    pm_empty = pretty_midi.PrettyMIDI()
    pm_empty.instruments.append(pretty_midi.Instrument(program=gm_program, is_drum=False, name=kind))

    y, _sr = _load_mono(wav_path, target_sr=22050)
    if y.size < 2205 or _rms_db(y) < -55.0:
        return [], pm_empty

    _model_out, _midi_data, note_events = predict(
        str(wav_path),
        model_or_model_path=bp_model,
        onset_threshold=onset_th,
        frame_threshold=frame_th,
        minimum_note_length=min_ms,
        minimum_frequency=min_hz,
        maximum_frequency=max_hz,
        melodia_trick=True,
    )

    notes: List[Dict[str, Any]] = []
    pm = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=gm_program, is_drum=False, name=kind)
    pm.instruments.append(inst)

    for ev in note_events:
        # basic-pitch note_events tuple: (start_s, end_s, pitch_midi, amplitude, pitch_bends)
        start_s = max(0.0, float(ev[0]))
        end_s = max(start_s + 0.02, float(ev[1]))
        pitch = int(np.clip(int(round(float(ev[2]))), 21, 108))
        amp = float(ev[3]) if len(ev) > 3 else 0.7
        vel = int(round(np.clip(amp * 127.0, 24.0, 127.0)))
        notes.append({
            "start": round(start_s, 4),
            "end": round(end_s, 4),
            "midi": pitch,
            "velocity": vel,
        })
        inst.notes.append(pretty_midi.Note(velocity=vel, pitch=pitch, start=start_s, end=end_s))

    notes.sort(key=lambda n: (n["start"], n["midi"]))
    return notes, pm


def main() -> int:
    args = parse_args()
    stems = json.loads(Path(args.stems_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    need_bp = any(
        str(item.get("kind") or item.get("id") or "").lower() not in ("drums", "percussion")
        for item in stems
    )
    bp_model = None
    if need_bp:
        log("加载 basic-pitch 模型")
        bp_model = _load_basic_pitch_model()

    results: Dict[str, Any] = {}
    for item in stems:
        stem_id = str(item["id"])
        kind = str(item.get("kind") or stem_id).lower()
        wav_path = Path(item["path"]).resolve()
        if not wav_path.is_file():
            log(f"跳过不存在的分轨：{stem_id} -> {wav_path}")
            continue
        ts = time.time()
        is_drum = kind in ("drums", "percussion")
        if is_drum:
            notes, pm = _transcribe_drums(wav_path)
            engine = "multiband_drum_onset"
        else:
            notes, pm = _transcribe_pitched(wav_path, kind, bp_model)
            engine = "basic_pitch_onnx"

        mid_path = out_dir / f"{stem_id}.mid"
        json_path = out_dir / f"{stem_id}.midi.json"
        pm.write(str(mid_path))

        if notes:
            lo = min(int(n["midi"]) for n in notes)
            hi = max(int(n["midi"]) for n in notes)
            midi_range = [lo, hi]
        else:
            midi_range = [36, 52] if is_drum else [48, 72]

        payload: Dict[str, Any] = {
            "stem_id": stem_id,
            "kind": kind,
            "is_drum": is_drum,
            "engine": engine,
            "notes": notes,
            "midi_range": midi_range,
            "note_count": len(notes),
            "midi_path": str(mid_path),
        }
        if is_drum:
            payload["drum_labels"] = {str(k): v for k, v in DRUM_LABELS.items()}

        json_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        log(f"  {stem_id} ({kind}): {len(notes)} notes ({time.time() - ts:.1f}s)")
        results[stem_id] = {
            "json": str(json_path),
            "mid": str(mid_path),
            "note_count": len(notes),
            "is_drum": is_drum,
        }

    receipt = {
        "results": results,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
