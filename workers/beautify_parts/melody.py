"""基于 NSF-HiFiGAN 的快速 F0 改旋律子命令（移调 / 镜像 / 倒影 / 音符重映射）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from .audio_io import (
    F0_CEIL,
    F0_FLOOR,
    HOP_SEC,
    _ensure_beautify_path,
    _extract_local_f0_rmvpe,
    _load_mono_44k,
    _load_or_extract_f0,
    _notes_from_f0_fallback,
    _resolve_device,
    _synthesize_f0_regions,
)

VALID_MELODY_MODES = ("transpose", "invert", "retrograde", "notes")


def _apply_f0_melody(
    f0: np.ndarray,
    start_sec: float,
    end_sec: float,
    *,
    mode: str,
    transpose: float = 0.0,
    note_targets: Optional[Sequence[Any]] = None,
    hop_sec: float = HOP_SEC,
) -> Tuple[np.ndarray, bool, Dict[str, Any]]:
    """对 [start_sec, end_sec] 按相对半音偏移曲线修改 F0（保留原唱颤音/滑音/微表情）。

    支持四种模式：
      - transpose: 选区内整体移调 transpose 半音（边界连续有声时短余弦过渡）
      - invert: 以选区中位音高为轴镜像音符块（单音符时按帧镜像）
      - retrograde: 选区内音符块中位音高序列倒序
      - notes:
          a) 时间对象列表 [{"start", "end", "orig"?, "new"}, ...]（相对整曲秒数）
          b) 纯数字 MIDI 列表 [60, 62, ...]（按选区检测出的音符块一一对应）
    """
    from scipy.ndimage import gaussian_filter1d

    m = str(mode or "").strip().lower()
    if m not in VALID_MELODY_MODES:
        raise ValueError(f"不支持的改旋律模式：{mode!r}（支持：{VALID_MELODY_MODES}）")

    out = np.asarray(f0, dtype=np.float64).copy()
    n = out.size
    if n == 0:
        return out, False, {}
    i0 = max(0, int(round(start_sec / hop_sec)))
    i1 = min(n, int(round(end_sec / hop_sec)))
    if i1 - i0 < 4:
        return out, False, {}

    seg = out[i0:i1].copy()
    valid = np.isfinite(seg) & (seg > 0.0)
    if int(np.count_nonzero(valid)) < 4:
        return out, False, {}

    orig_midi_frames = np.full(seg.size, np.nan, dtype=np.float64)
    orig_midi_frames[valid] = 69.0 + 12.0 * np.log2(seg[valid] / 440.0)
    delta_semi = np.zeros(seg.size, dtype=np.float64)
    notes_detail: List[Dict[str, Any]] = []

    if m == "transpose":
        shift = float(transpose)
        if abs(shift) < 1e-6:
            return out, False, {}
        delta_semi[:] = shift
        # 若区间首尾刚好落在持续发声中间，做 2~3 帧短过渡防止拼缝跳变
        left_voiced = i0 > 0 and np.isfinite(out[i0 - 1]) and out[i0 - 1] > 0.0
        right_voiced = i1 < n and np.isfinite(out[i1]) and out[i1] > 0.0
        edge = min(3, max(1, seg.size // 8))
        if left_voiced and edge >= 2:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, edge, endpoint=False)))
            delta_semi[:edge] *= ramp
        if right_voiced and edge >= 2:
            ramp = 0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, edge, endpoint=False)))
            delta_semi[-edge:] *= ramp
        blocks = _notes_from_f0_fallback(seg, hop_sec)
        for idx_b, b in enumerate(blocks):
            om = int(b["midi"])
            notes_detail.append({
                "i": idx_b,
                "start": round(start_sec + float(b["start"]), 4),
                "end": round(start_sec + float(b["end"]), 4),
                "orig": om,
                "new": int(round(om + shift)),
            })

    elif m == "notes" and note_targets and isinstance(note_targets[0], dict):
        # 时间对齐对象列表：[{"start", "end", "orig"?, "new"}, ...]
        for idx_t, row in enumerate(note_targets):
            s_t = float(row.get("start", start_sec))
            e_t = float(row.get("end", s_t))
            new_m = float(row["new"])
            f_a = max(0, int(round((s_t - start_sec) / hop_sec)))
            f_b = min(seg.size, int(round((e_t - start_sec) / hop_sec)))
            if f_b <= f_a:
                continue
            sub_valid = valid[f_a:f_b]
            if row.get("orig") is not None and float(row["orig"]) > 0:
                orig_m = float(row["orig"])
            elif np.any(sub_valid):
                orig_m = float(np.median(orig_midi_frames[f_a:f_b][sub_valid]))
            else:
                continue
            delta_semi[f_a:f_b] = new_m - orig_m
            notes_detail.append({
                "i": idx_t,
                "start": round(s_t, 4),
                "end": round(e_t, 4),
                "orig": int(round(orig_m)),
                "new": int(round(new_m)),
            })
        if seg.size >= 6:
            delta_semi = gaussian_filter1d(delta_semi, sigma=1.2, mode="nearest")

    else:
        blocks = _notes_from_f0_fallback(seg, hop_sec)
        if not blocks:
            return out, False, {}
        orig_midis = [float(b["midi"]) for b in blocks]
        if m == "invert":
            if len(blocks) == 1:
                med = float(np.median(orig_midi_frames[valid]))
                delta_semi[valid] = 2.0 * (med - orig_midi_frames[valid])
                new_midis = [orig_midis[0]]
            else:
                axis = float(np.median(orig_midis))
                new_midis = [round(2.0 * axis - om) for om in orig_midis]
        elif m == "retrograde":
            new_midis = list(reversed(orig_midis))
        else:  # notes (list of ints)
            if not note_targets:
                raise ValueError("notes 模式必须提供目标音高列表")
            target_vals = [float(x) for x in note_targets]
            if len(target_vals) != len(blocks):
                raise ValueError(
                    f"音符数量不匹配：选区内检测到 {len(blocks)} 个音符块，收到 {len(target_vals)} 个目标音高"
                )
            new_midis = target_vals

        if not (m == "invert" and len(blocks) == 1):
            for idx_b, (b, om, nm) in enumerate(zip(blocks, orig_midis, new_midis)):
                f_a = max(0, int(round(float(b["start"]) / hop_sec)))
                f_b = min(seg.size, int(round(float(b["end"]) / hop_sec)))
                if f_b > f_a:
                    delta_semi[f_a:f_b] = nm - om
                notes_detail.append({
                    "i": idx_b,
                    "start": round(start_sec + float(b["start"]), 4),
                    "end": round(start_sec + float(b["end"]), 4),
                    "orig": int(round(om)),
                    "new": int(round(nm)),
                })
            if seg.size >= 6:
                delta_semi = gaussian_filter1d(delta_semi, sigma=1.5, mode="nearest")

    max_abs_shift = float(np.max(np.abs(delta_semi[valid]))) if np.any(valid) else 0.0
    if max_abs_shift < 1e-4:
        return out, False, {
            "max_abs_shift_semitones": 0.0,
            "n_notes": len(notes_detail),
            "notes": notes_detail,
        }

    new_seg = seg.copy()
    new_seg[valid] = np.clip(seg[valid] * np.exp2(delta_semi[valid] / 12.0), F0_FLOOR, F0_CEIL)
    out[i0:i1] = new_seg

    new_midi_frames = 69.0 + 12.0 * np.log2(new_seg[valid] / 440.0)
    orig_v = orig_midi_frames[valid]
    orig_med = float(np.median(orig_v))
    new_med = float(np.median(new_midi_frames))
    stats: Dict[str, Any] = {
        "max_abs_shift_semitones": round(max_abs_shift, 3),
        "orig_range": [int(round(float(np.min(orig_v)))), int(round(float(np.max(orig_v))))],
        "new_range": [int(round(float(np.min(new_midi_frames)))), int(round(float(np.max(new_midi_frames))))],
        "orig_median": round(orig_med, 2),
        "new_median": round(new_med, 2),
        "delta_median": round(new_med - orig_med, 2),
        "n_notes": len(notes_detail),
        "notes": notes_detail,
    }
    return out, True, stats


def cmd_melody(args: argparse.Namespace) -> int:
    beautify_root = _ensure_beautify_path()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)

    mode = str(args.mode).strip().lower()
    if mode not in VALID_MELODY_MODES:
        raise ValueError(f"不支持的改旋律模式：{mode!r}（支持：{VALID_MELODY_MODES}）")

    wav_path = Path(args.wav).resolve()
    audio, sr = _load_mono_44k(wav_path)
    duration = float(audio.size) / float(sr)
    start_sec = max(0.0, float(args.start))
    end_sec = min(duration, float(args.end))
    if end_sec <= start_sec + 0.08:
        raise ValueError(
            f"选区时长过短或超出音频范围：[{start_sec:.3f}, {end_sec:.3f}]（总长 {duration:.2f}s）"
        )

    note_targets = None
    if args.notes_json:
        note_targets = json.loads(Path(args.notes_json).read_text(encoding="utf-8"))

    # 优先复用已有整曲 F0；若没有（如 CLI 单独跑），仅对局部选区窗口跑 RMVPE，省去整曲耗时
    f0_base = _load_or_extract_f0(
        audio,
        sr,
        start_sec,
        end_sec,
        beautify_root,
        work_dir,
        device,
        f0_path_arg=args.f0_path or "",
        extract_if_missing=True,
    )

    f0_fixed, changed, stats = _apply_f0_melody(
        f0_base,
        start_sec,
        end_sec,
        mode=mode,
        transpose=float(args.transpose),
        note_targets=note_targets,
        hop_sec=HOP_SEC,
    )
    if not changed:
        raise ValueError("当前选区内未检测到有效可改旋律的人声片段（或音高无实际变化），请调整选区或参数。")

    if args.dry_run:
        Path(args.out_json).write_text(
            json.dumps(
                {
                    "dry_run": True,
                    "mode": mode,
                    "regions": [[round(start_sec, 4), round(end_sec, 4)]],
                    "stats": stats,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return 0

    fixed_audio = _synthesize_f0_regions(audio, f0_fixed, [(start_sec, end_sec)], device)
    out_wav = Path(args.out_wav).resolve() if args.out_wav else (work_dir / "audio_fixed.wav")
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    out_f0 = work_dir / "f0_fixed.npy"
    sf.write(str(out_wav), np.clip(fixed_audio, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    np.save(out_f0, f0_fixed.astype(np.float32))

    Path(args.out_json).write_text(
        json.dumps(
            {
                "audio_fixed": str(out_wav),
                "f0_fixed": str(out_f0),
                "regions": [[round(start_sec, 4), round(end_sec, 4)]],
                "mode": mode,
                "stats": stats,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


__all__ = [
    "VALID_MELODY_MODES",
    "_apply_f0_melody",
    "_extract_local_f0_rmvpe",
    "cmd_melody",
]
