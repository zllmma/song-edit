"""用户选区歌唱技巧处理子命令（颤音 / 滑音 / 稳音 / 起音 / 气口 / 齿音）。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import soundfile as sf

from .audio_io import (
    HOP_SEC,
    _cosine_window,
    _ensure_beautify_path,
    _load_mono_44k,
    _load_or_extract_f0,
    _resolve_device,
    _synthesize_f0_regions,
)


VALID_TECHNIQUES = {
    "vibrato": ("add", "reduce"),
    "glissando": ("up", "down", "smooth"),
    "pitch_stabilize": ("stabilize",),
    "onset": ("soft", "punch"),
    "breath": ("reduce", "boost"),
    "sibilance": ("deess",),
}


def _find_voiced_runs(f0_slice: np.ndarray, max_gap_frames: int = 2) -> List[Tuple[int, int]]:
    """返回 f0_slice 中有声连续段 [(start_idx, end_idx), ...]，自动桥接极短断帧。"""
    n = int(f0_slice.size)
    if n == 0:
        return []
    voiced = np.isfinite(f0_slice) & (f0_slice > 0.0)
    # 桥接 <= max_gap_frames 的短无声缝隙
    raw_runs: List[Tuple[int, int]] = []
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        j = i + 1
        while j < n and voiced[j]:
            j += 1
        if raw_runs and i - raw_runs[-1][1] <= max_gap_frames:
            raw_runs[-1] = (raw_runs[-1][0], j)
        else:
            raw_runs.append((i, j))
        i = j
    return raw_runs


def _apply_f0_technique(
    f0: np.ndarray,
    start_sec: float,
    end_sec: float,
    *,
    technique: str,
    mode: str,
    strength: float,
    rate_hz: float = 5.4,
    semitones: float = 1.8,
    hop_sec: float = HOP_SEC,
) -> Tuple[np.ndarray, bool]:
    """对 [start_sec, end_sec] 施加音高类歌唱技巧，返回 (new_f0, changed)。"""
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d

    out = np.asarray(f0, dtype=np.float64).copy()
    n = out.size
    if n == 0 or strength <= 0.0:
        return out, False
    i0 = max(0, int(round(start_sec / hop_sec)))
    i1 = min(n, int(round(end_sec / hop_sec)))
    if i1 - i0 < 4:
        return out, False

    seg = out[i0:i1]
    runs = _find_voiced_runs(seg, max_gap_frames=2)
    if not runs:
        return out, False

    s = float(np.clip(strength, 0.0, 1.0))
    changed = False

    if technique == "vibrato":
        if mode == "add":
            # 深度上限 95 cents（不超过 native MAX_VIBRATO_CENTS=110）
            depth_cents = 18.0 + 77.0 * s
            rate = float(np.clip(rate_hz, 3.0, 8.5))
            for ra, rb in runs:
                length = rb - ra
                if length < 6:
                    continue
                t = np.arange(length, dtype=np.float64) * hop_sec
                dur = length * hop_sec
                # 真实歌手起音先稳一下再自然渐入颤音，尾音平滑淡出
                delay = min(0.12, dur * 0.16)
                attack = min(0.18, max(0.04, dur * 0.28))
                release = min(0.12, max(0.03, dur * 0.16))
                env = np.ones(length, dtype=np.float64)
                for k, tk in enumerate(t):
                    if tk < delay:
                        env[k] = 0.0
                    elif tk < delay + attack:
                        u = (tk - delay) / max(attack, 1e-6)
                        env[k] = 0.5 * (1.0 - np.cos(np.pi * u))
                    rem = dur - tk
                    if rem < release:
                        u = rem / max(release, 1e-6)
                        env[k] *= 0.5 * (1.0 - np.cos(np.pi * u))
                delta = depth_cents * env * np.sin(2.0 * np.pi * rate * np.maximum(0.0, t - delay))
                sub = seg[ra:rb]
                valid = np.isfinite(sub) & (sub > 0.0)
                if np.any(valid):
                    sub[valid] = sub[valid] * np.exp2(delta[valid] / 1200.0)
                    seg[ra:rb] = sub
                    changed = True
        else:  # reduce
            win = max(5, int(round(0.22 / hop_sec)) | 1)
            for ra, rb in runs:
                length = rb - ra
                if length < 6:
                    continue
                sub = seg[ra:rb]
                valid = np.isfinite(sub) & (sub > 0.0)
                if int(np.count_nonzero(valid)) < 6:
                    continue
                idx = np.arange(length)
                cents = np.interp(idx, idx[valid], 1200.0 * np.log2(sub[valid]))
                trend = uniform_filter1d(cents, size=min(win, max(3, length | 1)), mode="nearest")
                fade = _cosine_window(length, max(2, min(8, length // 5)))
                new_cents = cents - s * (cents - trend) * fade
                sub[valid] = np.exp2(new_cents[valid] / 1200.0)
                seg[ra:rb] = sub
                changed = True

    elif technique == "glissando":
        excursion_cents = float(np.clip(semitones, 0.3, 5.0)) * 100.0 * (0.35 + 0.65 * s)
        if mode == "up":
            # 对选区首段及明显换气后的起音段做上滑起音
            target_runs = [runs[0]]
            for prev, cur in zip(runs, runs[1:]):
                if (cur[0] - prev[1]) * hop_sec >= 0.12:
                    target_runs.append(cur)
            for ra, rb in target_runs:
                length = rb - ra
                if length < 4:
                    continue
                glide_len = max(4, min(length, int(round(min(0.32, length * hop_sec * 0.45) / hop_sec))))
                u = np.linspace(0.0, 1.0, glide_len, dtype=np.float64)
                # 从 -excursion 平滑上滑到 0
                curve = -excursion_cents * (0.5 * (1.0 + np.cos(np.pi * u))) ** 1.25
                sub = seg[ra : ra + glide_len]
                valid = np.isfinite(sub) & (sub > 0.0)
                if np.any(valid):
                    sub[valid] = sub[valid] * np.exp2(curve[valid] / 1200.0)
                    seg[ra : ra + glide_len] = sub
                    changed = True
        elif mode == "down":
            # 对选区末尾（及明显停顿前）的收尾做下滑收音
            target_runs = []
            for cur, nxt in zip(runs, runs[1:]):
                if (nxt[0] - cur[1]) * hop_sec >= 0.12:
                    target_runs.append(cur)
            target_runs.append(runs[-1])
            for ra, rb in target_runs:
                length = rb - ra
                if length < 4:
                    continue
                glide_len = max(4, min(length, int(round(min(0.34, length * hop_sec * 0.45) / hop_sec))))
                u = np.linspace(0.0, 1.0, glide_len, dtype=np.float64)
                # 从 0 平滑下滑到 -excursion
                curve = -excursion_cents * (0.5 * (1.0 - np.cos(np.pi * u))) ** 1.35
                sub = seg[rb - glide_len : rb]
                valid = np.isfinite(sub) & (sub > 0.0)
                if np.any(valid):
                    sub[valid] = sub[valid] * np.exp2(curve[valid] / 1200.0)
                    seg[rb - glide_len : rb] = sub
                    changed = True
        else:  # smooth portamento transition
            sigma = 1.5 + 5.5 * s
            for ra, rb in runs:
                length = rb - ra
                if length < 6:
                    continue
                sub = seg[ra:rb]
                valid = np.isfinite(sub) & (sub > 0.0)
                if int(np.count_nonzero(valid)) < 6:
                    continue
                idx = np.arange(length)
                cents = np.interp(idx, idx[valid], 1200.0 * np.log2(sub[valid]))
                smoothed = gaussian_filter1d(cents, sigma=sigma, mode="nearest")
                fade = _cosine_window(length, max(2, min(6, length // 5)))
                new_cents = cents * (1.0 - s * fade) + smoothed * (s * fade)
                sub[valid] = np.exp2(new_cents[valid] / 1200.0)
                seg[ra:rb] = sub
                changed = True

    elif technique == "pitch_stabilize":
        # 按局部音符块平滑贴近最近半音中心
        for ra, rb in runs:
            length = rb - ra
            if length < 4:
                continue
            sub = seg[ra:rb]
            valid = np.isfinite(sub) & (sub > 0.0)
            if int(np.count_nonzero(valid)) < 4:
                continue
            midi = np.full(length, np.nan, dtype=np.float64)
            midi[valid] = 69.0 + 12.0 * np.log2(sub[valid] / 440.0)
            # 在当前连续段内按 >0.75 半音跳变切出局部音符块
            k = 0
            while k < length:
                if not valid[k]:
                    k += 1
                    continue
                m = k + 1
                vals = [float(midi[k])]
                med = vals[0]
                while m < length:
                    if not valid[m]:
                        break
                    if abs(float(midi[m]) - med) > 0.75:
                        break
                    vals.append(float(midi[m]))
                    med = float(np.median(vals))
                    m += 1
                if m - k >= 3:
                    target_midi = round(med)
                    # 防止大偏差误拉：单块修正上限 ±1.5 半音
                    diff_semi = np.clip(target_midi - midi[k:m], -1.5, 1.5)
                    fade = _cosine_window(m - k, max(1, min(4, (m - k) // 4)))
                    new_midi = midi[k:m] + s * diff_semi * fade
                    sub[k:m] = 440.0 * np.exp2((new_midi - 69.0) / 12.0)
                    changed = True
                k = m
            seg[ra:rb] = sub

    out[i0:i1] = seg
    return out, changed


def _apply_waveform_technique(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    *,
    technique: str,
    mode: str,
    strength: float,
) -> Tuple[np.ndarray, bool]:
    """对 [start_sec, end_sec] 施加波形/动态类歌唱技巧，返回 (new_audio, changed)。"""
    out = np.asarray(audio, dtype=np.float32).copy()
    s0 = max(0, int(round(start_sec * sr)))
    s1 = min(out.size, int(round(end_sec * sr)))
    seg_len = s1 - s0
    if seg_len < 128 or strength <= 0.0:
        return out, False

    s = float(np.clip(strength, 0.0, 1.0))
    seg = out[s0:s1].astype(np.float64)
    fade = min(int(0.018 * sr), max(16, seg_len // 5))
    env = _cosine_window(seg_len, fade)

    if technique == "onset":
        # 寻找选区内的实际发声起点
        win = max(64, int(0.01 * sr))
        sq = seg * seg
        cs = np.cumsum(np.insert(sq, 0, 0.0))
        local_rms = np.sqrt(np.maximum(0.0, (cs[win:] - cs[:-win]) / win))
        peak_rms = float(local_rms.max()) if local_rms.size else 0.0
        onset_idx = 0
        if peak_rms > 1e-5:
            above = np.flatnonzero(local_rms >= peak_rms * 0.16)
            if above.size:
                onset_idx = int(above[0])
        if mode == "soft":
            ramp_len = min(int((0.045 + 0.175 * s) * sr), max(32, int((seg_len - onset_idx) * 0.55)))
            gain = np.ones(seg_len, dtype=np.float64)
            u = np.linspace(0.0, 1.0, ramp_len, dtype=np.float64)
            # 从 (1 - 0.88*s) 柔和拉升至 1.0
            floor_g = max(0.08, 1.0 - 0.88 * s)
            ramp = floor_g + (1.0 - floor_g) * (0.5 * (1.0 - np.cos(np.pi * u)))
            gain[onset_idx : onset_idx + ramp_len] = ramp
            if onset_idx > 0:
                lead = min(onset_idx, int(0.012 * sr))
                gain[onset_idx - lead : onset_idx] = np.linspace(1.0, floor_g, lead)
            processed = seg * gain
        else:  # punch
            accent_len = min(int((0.035 + 0.085 * s) * sr), max(32, int((seg_len - onset_idx) * 0.45)))
            boost_db = 1.5 + 5.0 * s
            boost_lin = 10.0 ** (boost_db / 20.0)
            gain = np.ones(seg_len, dtype=np.float64)
            u = np.linspace(0.0, 1.0, accent_len, dtype=np.float64)
            bell = np.sin(np.pi * u) ** 1.2
            gain[onset_idx : onset_idx + accent_len] = 1.0 + (boost_lin - 1.0) * bell
            processed = np.tanh(seg * gain * 1.02) / np.tanh(1.02)
        out[s0:s1] = (seg * (1.0 - env) + processed * env).astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32), True

    if technique == "breath":
        if mode == "reduce":
            atten_db = 3.0 + 12.0 * s  # -3 dB .. -15 dB
            gain = 10.0 ** (-atten_db / 20.0)
            processed = seg * gain
        else:  # boost: 轻度提升气声并补充 3.5kHz 以上空气感
            boost_db = 1.5 + 5.0 * s
            base_gain = 10.0 ** (boost_db / 20.0)
            spec = np.fft.rfft(seg)
            freqs = np.fft.rfftfreq(seg_len, d=1.0 / sr)
            air = np.ones_like(freqs)
            mask = freqs >= 3000.0
            ramp = np.clip((freqs[mask] - 3000.0) / 2500.0, 0.0, 1.0)
            air[mask] = 1.0 + 0.45 * s * ramp
            processed = np.fft.irfft(spec * air, n=seg_len) * base_gain
            peak = float(np.max(np.abs(processed))) if processed.size else 0.0
            if peak > 0.96:
                processed *= 0.96 / peak
        out[s0:s1] = (seg * (1.0 - env) + processed * env).astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32), True

    if technique == "sibilance":
        # 频带柔化 4.2kHz - 12kHz 刺耳齿音，完整保留人声主体
        spec = np.fft.rfft(seg)
        freqs = np.fft.rfftfreq(seg_len, d=1.0 / sr)
        atten_db = 3.0 + 11.0 * s  # -3 dB .. -14 dB
        min_gain = 10.0 ** (-atten_db / 20.0)
        lo_ramp = np.clip((freqs - 4000.0) / 1200.0, 0.0, 1.0)
        hi_ramp = np.clip((13500.0 - freqs) / 1500.0, 0.0, 1.0)
        band = lo_ramp * hi_ramp
        gain_curve = 1.0 - band * (1.0 - min_gain)
        processed = np.fft.irfft(spec * gain_curve, n=seg_len)
        out[s0:s1] = (seg * (1.0 - env) + processed * env).astype(np.float32)
        return np.clip(out, -1.0, 1.0).astype(np.float32), True

    return out, False


def cmd_technique(args: argparse.Namespace) -> int:
    beautify_root = _ensure_beautify_path()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(args.device)

    technique = str(args.technique).strip().lower()
    if technique not in VALID_TECHNIQUES:
        raise ValueError(f"不支持的技巧类型：{technique!r}（支持：{sorted(VALID_TECHNIQUES)}）")
    allowed_modes = VALID_TECHNIQUES[technique]
    mode = str(args.mode or allowed_modes[0]).strip().lower()
    if mode not in allowed_modes:
        raise ValueError(f"技巧 {technique} 不支持模式 {mode!r}（支持：{allowed_modes}）")
    strength = float(np.clip(float(args.strength), 0.05, 1.0))

    wav_path = Path(args.wav).resolve()
    audio, sr = _load_mono_44k(wav_path)
    duration = float(audio.size) / float(sr)
    start_sec = max(0.0, float(args.start))
    end_sec = min(duration, float(args.end))
    if end_sec <= start_sec + 0.05:
        raise ValueError(
            f"选区时长过短或超出音频范围：[{start_sec:.3f}, {end_sec:.3f}]（总长 {duration:.2f}s）"
        )

    needs_f0 = technique in ("vibrato", "glissando", "pitch_stabilize")
    f0_base = _load_or_extract_f0(
        audio,
        sr,
        start_sec,
        end_sec,
        beautify_root,
        work_dir,
        device,
        f0_path_arg=args.f0_path or "",
        extract_if_missing=needs_f0,
    )

    f0_fixed = f0_base.copy()
    fixed_audio = audio.copy()
    applied = False

    if needs_f0:
        f0_fixed, applied = _apply_f0_technique(
            f0_base,
            start_sec,
            end_sec,
            technique=technique,
            mode=mode,
            strength=strength,
            rate_hz=float(args.rate_hz),
            semitones=float(args.semitones),
            hop_sec=HOP_SEC,
        )
        if applied:
            fixed_audio = _synthesize_f0_regions(audio, f0_fixed, [(start_sec, end_sec)], device)
        else:
            raise ValueError("当前选区内未检测到有效人声有声段，请调整选区后重试。")
    else:
        fixed_audio, applied = _apply_waveform_technique(
            audio,
            sr,
            start_sec,
            end_sec,
            technique=technique,
            mode=mode,
            strength=strength,
        )
        if not applied:
            raise ValueError("当前选区过短，无法施加波形技巧处理。")

    out_wav = work_dir / "audio_fixed.wav"
    out_f0 = work_dir / "f0_fixed.npy"
    sf.write(str(out_wav), np.clip(fixed_audio, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_16")
    np.save(out_f0, f0_fixed.astype(np.float32))

    Path(args.out_json).write_text(
        json.dumps(
            {
                "audio_fixed": str(out_wav),
                "f0_fixed": str(out_f0),
                "regions": [[round(start_sec, 4), round(end_sec, 4)]],
                "technique": technique,
                "mode": mode,
                "strength": round(strength, 3),
                "applied": bool(applied),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


__all__ = [
    "VALID_TECHNIQUES",
    "_apply_f0_technique",
    "_apply_waveform_technique",
    "_find_voiced_runs",
    "cmd_technique",
]
