"""美化 worker 的基础常量、路径解析、音频/F0 IO、通用 DSP 与 NSF-HiFiGAN 局部合成。"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

# 兼容包导入（workers.beautify_parts）与直接执行/按文件路径动态加载（beautify_parts）
if __package__ and "." in __package__:
    from .._common import hz_to_midi, make_logger, resolve_device
    from ..rhythm_grid import beat_targets, load_beats
else:
    _workers_dir = str(Path(__file__).resolve().parents[1])
    _added = _workers_dir not in sys.path
    if _added:
        sys.path.insert(0, _workers_dir)
    try:
        from _common import hz_to_midi, make_logger, resolve_device
        from rhythm_grid import beat_targets, load_beats
    finally:
        if _added and sys.path and sys.path[0] == _workers_dir:
            sys.path.pop(0)

log = make_logger("beautify_worker")

SAMPLE_RATE = 44100
HOP_SIZE = 512
HOP_SEC = HOP_SIZE / float(SAMPLE_RATE)
F0_FLOOR = 65.0
F0_CEIL = 1100.0

_ENGINE_CACHE: Dict[str, Any] = {}
_MSQP_CACHE: Optional[Any] = None


def _ensure_beautify_path() -> Path:
    root = Path(os.environ.get("HUAWEI_BEAUTIFY_ROOT", "")).expanduser()
    if not root.is_dir():
        root = Path(__file__).resolve().parents[2] / "libs" / "huawei_beautify_project"
    root = root.resolve()
    os.environ.setdefault("MUSIC_PIPELINE_ROOT", str(root))
    os.environ.setdefault("MUSIC_PIPELINE_STARS_ROOT", str(root / "STARS_infer"))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    stars_root = root / "STARS_infer"
    if stars_root.is_dir() and str(stars_root) not in sys.path:
        sys.path.insert(0, str(stars_root))
    return root


def _resolve_device(requested: Optional[str]) -> str:
    return resolve_device(requested)


def _load_msqp() -> Any:
    global _MSQP_CACHE
    if _MSQP_CACHE is None:
        import musicbert_stars_quantize_pipeline as msqp

        _MSQP_CACHE = msqp
    return _MSQP_CACHE


def _load_engine(device: str) -> Any:
    cached = _ENGINE_CACHE.get(device)
    if cached is not None:
        return cached
    import pipeline_common as common

    engine = common.load_stars_main_fix(device)
    _ENGINE_CACHE[device] = engine
    return engine


def _load_mono_44k(wav_path: Path) -> Tuple[np.ndarray, int]:
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        sr = SAMPLE_RATE
    return np.ascontiguousarray(audio, dtype=np.float32), int(sr)


def _hz_to_midi(hz: np.ndarray) -> np.ndarray:
    return hz_to_midi(hz)


def _notes_from_f0_fallback(f0: np.ndarray, hop_sec: float) -> List[Dict[str, Any]]:
    """当完整 pitch_note_detection 不可用时，按半音聚类生成音符块。"""
    midi = _hz_to_midi(f0)
    valid = np.isfinite(midi)
    n = len(f0)
    notes: List[Dict[str, Any]] = []
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i + 1
        cur_vals = [float(midi[i])]
        cur_med = float(midi[i])
        while j < n:
            if not valid[j]:
                gap = 0
                while j + gap < n and not valid[j + gap] and gap < 4:
                    gap += 1
                if j + gap < n and valid[j + gap] and abs(float(midi[j + gap]) - cur_med) <= 0.65:
                    j += gap
                    continue
                break
            if abs(float(midi[j]) - cur_med) > 0.75:
                break
            cur_vals.append(float(midi[j]))
            cur_med = float(np.median(cur_vals))
            j += 1
        start = i * hop_sec
        end = j * hop_sec
        if end - start >= 0.08 and cur_vals:
            notes.append({
                "start": round(float(start), 4),
                "end": round(float(end), 4),
                "midi": int(round(float(np.median(cur_vals)))),
            })
        i = j
    return notes


def _extract_f0_rmvpe(wav_path: Path, beautify_root: Path, device: str) -> np.ndarray:
    models_root = Path(
        os.environ.get("VOCALSTUDIO_MODELS_ROOT", str(beautify_root / "models"))
    ).expanduser().resolve()
    ckpt = models_root / "rmvpe.pt"
    if not ckpt.is_file():
        ckpt = beautify_root / "rmvpe.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(f"RMVPE 权重不存在：{ckpt}")

    import rmvpe

    extractor = rmvpe.F0Extractor(
        model_path=str(ckpt),
        device=device,
        is_half=False,
        input_sr=16000,
        target_sr=SAMPLE_RATE,
        hop_size=HOP_SIZE,
        max_duration=3600.0,
        thred=0.03,
        verbose=False,
    )
    f0 = np.asarray(extractor.process(str(wav_path), verbose=False), dtype=np.float64).reshape(-1)
    f0[~np.isfinite(f0)] = 0.0
    f0[(f0 < F0_FLOOR) | (f0 > F0_CEIL)] = 0.0
    return f0


def _extract_local_f0_rmvpe(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    beautify_root: Path,
    work_dir: Path,
    device: str,
    pad_sec: float = 0.5,
) -> np.ndarray:
    """只对 [start - pad, end + pad] 局部窗口提取 RMVPE F0，并放入整曲长度数组。"""
    duration = float(audio.size) / float(sr) if sr else 0.0
    total_frames = max(1, int(round(duration / HOP_SEC)))
    w0 = max(0.0, float(start_sec) - pad_sec)
    w1 = min(duration, float(end_sec) + pad_sec)
    s0 = int(round(w0 * sr))
    s1 = int(round(w1 * sr))
    if s1 - s0 < HOP_SIZE * 4:
        return np.zeros(total_frames, dtype=np.float64)
    tmp_clip = work_dir / "_tmp_local_rmvpe.wav"
    try:
        sf.write(str(tmp_clip), np.asarray(audio[s0:s1], dtype=np.float32), sr, subtype="PCM_16")
        sub_f0 = _extract_f0_rmvpe(tmp_clip, beautify_root, device)
    finally:
        tmp_clip.unlink(missing_ok=True)
    full = np.zeros(total_frames, dtype=np.float64)
    f0_i0 = max(0, int(round(w0 / HOP_SEC)))
    n_copy = min(sub_f0.size, total_frames - f0_i0)
    if n_copy > 0:
        full[f0_i0 : f0_i0 + n_copy] = sub_f0[:n_copy]
    return full


def _load_or_extract_f0(
    audio: np.ndarray,
    sr: int,
    start_sec: float,
    end_sec: float,
    beautify_root: Path,
    work_dir: Path,
    device: str,
    *,
    f0_path_arg: str = "",
    extract_if_missing: bool = True,
) -> np.ndarray:
    """优先复用已有整曲 F0（参数指定 -> f0_fixed.npy -> f0_orig.npy），缺失时按需局部现提。"""
    duration = float(audio.size) / float(sr) if sr else 0.0
    expected_frames = max(1, int(round(duration / HOP_SEC)))
    f0_candidates: List[Path] = []
    if f0_path_arg:
        f0_candidates.append(Path(f0_path_arg))
    f0_candidates.extend([work_dir / "f0_fixed.npy", work_dir / "f0_orig.npy"])
    for cand in f0_candidates:
        if cand.is_file():
            arr = np.load(cand, allow_pickle=False).astype(np.float64).reshape(-1)
            if abs(arr.size - expected_frames) <= max(15, int(expected_frames * 0.02)):
                return arr
    if extract_if_missing:
        return _extract_local_f0_rmvpe(
            audio, sr, start_sec, end_sec, beautify_root, work_dir, device
        )
    return np.zeros(expected_frames, dtype=np.float64)


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _sentence_index_for(t: float, sentences: Sequence[Dict[str, Any]]) -> int:
    if not sentences:
        return 0
    best_idx = int(sentences[0].get("index", 0))
    best_dist = float("inf")
    for s in sentences:
        a = float(s.get("start", 0.0))
        b = float(s.get("end", a))
        if a <= t <= b:
            return int(s.get("index", 0))
        dist = min(abs(t - a), abs(t - b))
        if dist < best_dist:
            best_dist = dist
            best_idx = int(s.get("index", 0))
    return best_idx


def _word_label_for(start: float, end: float, sentences: Sequence[Dict[str, Any]]) -> str:
    best_text = ""
    best_overlap = 0.0
    for s in sentences:
        for w in s.get("words") or []:
            wa = float(w.get("start", 0.0))
            wb = float(w.get("end", wa))
            ov = min(end, wb) - max(start, wa)
            if ov > best_overlap:
                best_overlap = ov
                best_text = str(w.get("text") or "").strip()
    return best_text


def _estimate_bpm(
    sentences: Sequence[Dict[str, Any]],
    notes: Sequence[Dict[str, Any]],
    given: Optional[float],
) -> float:
    if given is not None and 40.0 <= float(given) <= 240.0:
        return float(given)
    onsets = [float(w["start"]) for s in sentences for w in (s.get("words") or []) if "start" in w]
    if len(onsets) < 4:
        onsets = [float(n["start"]) for n in notes if "start" in n]
    if len(onsets) < 4:
        return 120.0
    onsets.sort()
    ioi = np.diff(np.asarray(onsets, dtype=np.float64))
    ioi = ioi[(ioi > 0.16) & (ioi < 1.1)]
    if ioi.size == 0:
        return 120.0
    bpm = 60.0 / float(np.median(ioi))
    while bpm < 70.0:
        bpm *= 2.0
    while bpm > 160.0:
        bpm /= 2.0
    return round(float(bpm), 1)


def _fmt_time(sec: float) -> str:
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m}:{s:05.2f}"


def _cosine_window(length: int, ramp: int) -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float64)
    w = np.ones(length, dtype=np.float64)
    r = min(ramp, length // 2)
    if r > 0:
        t = np.linspace(0.0, math.pi, r, endpoint=False)
        fade = 0.5 * (1.0 - np.cos(t))
        w[:r] = fade
        w[-r:] = fade[::-1]
    return w


def _splice_audio_intervals(
    base_mono: np.ndarray,
    processed_mono: np.ndarray,
    intervals_sec: Sequence[Tuple[float, float]],
    sr: int,
    fade_ms: float = 6.0,
) -> np.ndarray:
    """将 processed_mono 中指定时间区段以余弦淡入淡出拼回 base_mono，其余采样位保持逐样本一致。"""
    out = base_mono.copy()
    n = min(out.size, processed_mono.size)
    fade_samples = max(4, int(round(fade_ms * 0.001 * sr)))
    for a, b in intervals_sec:
        s0 = max(0, int(round(a * sr)))
        s1 = min(n, int(round(b * sr)))
        if s1 <= s0:
            continue
        env = _cosine_window(s1 - s0, min(fade_samples, (s1 - s0) // 3)).astype(np.float32)
        out[s0:s1] = out[s0:s1] * (1.0 - env) + processed_mono[s0:s1] * env
    return out


def _synthesize_f0_regions(
    audio: np.ndarray,
    f0_fixed: np.ndarray,
    regions: Sequence[Tuple[float, float]],
    device: str,
) -> np.ndarray:
    """使用 pitch_modifier (NSF-HiFiGAN) 对修改过的 F0 区段局部合成并淡入淡出拼回。"""
    import torch

    out = audio.copy()
    if not regions:
        return out

    merged: List[Tuple[float, float]] = []
    for a, b in sorted(regions):
        if merged and a <= merged[-1][1] + 0.25:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    import pitch_modifier as pm

    pm._nsf_device = torch.device(device)
    nsf_config = pm.load_nsf_config()
    model = pm.load_nsf_hifigan()
    model = model.to(pm._nsf_device)
    pm._nsf_hifigan_model = model

    hop = int(nsf_config["hop_size"])
    sr = int(nsf_config["sr"])
    pad_sec = 0.18
    fade_samples = int(0.03 * sr)
    # 滑窗分块推理（每块 ~44s，重叠 ~0.51s 线性交叉淡入淡出），支持整曲长区间且防显存 OOM
    chunk_frames = 3800
    overlap_frames = 44
    overlap_samples = overlap_frames * hop

    def _infer_nsf_chunked(mel_np: np.ndarray, f0_np: np.ndarray) -> np.ndarray:
        total_f = int(mel_np.shape[1])
        if total_f <= chunk_frames:
            with torch.no_grad():
                mel_t = torch.FloatTensor(mel_np).unsqueeze(0).to(pm._nsf_device)
                f0_t = torch.FloatTensor(f0_np).unsqueeze(0).to(pm._nsf_device)
                return model(mel_t, f0_t).squeeze().cpu().numpy().astype(np.float32)

        y_out = np.array([], dtype=np.float32)
        pos = 0
        with torch.no_grad():
            while pos < total_f:
                end_f = min(pos + chunk_frames, total_f)
                mel_t = torch.FloatTensor(mel_np[:, pos:end_f]).unsqueeze(0).to(pm._nsf_device)
                f0_t = torch.FloatTensor(f0_np[pos:end_f]).unsqueeze(0).to(pm._nsf_device)
                part = model(mel_t, f0_t).squeeze().cpu().numpy().astype(np.float32)
                if y_out.size == 0:
                    y_out = part
                else:
                    ov = min(overlap_samples, y_out.size, part.size)
                    if ov > 0:
                        w_in = np.linspace(0.0, 1.0, ov, dtype=np.float32)
                        mixed = y_out[-ov:] * (1.0 - w_in) + part[:ov] * w_in
                        y_out = np.concatenate([y_out[:-ov], mixed, part[ov:]])
                    else:
                        y_out = np.concatenate([y_out, part])
                if pm._nsf_device.type == "cuda":
                    torch.cuda.empty_cache()
                if end_f >= total_f:
                    break
                pos = end_f - overlap_frames
        return y_out

    for a, b in merged:
        w0 = max(0.0, a - pad_sec)
        w1 = min(float(audio.size) / float(sr), b + pad_sec)
        s0 = int(round(w0 * sr))
        s1 = int(round(w1 * sr))
        if s1 - s0 < hop * 4:
            continue
        clip = audio[s0:s1]
        mel = pm.extract_mel_spectrum_safe(y=clip.astype(np.float32), nsf_config=nsf_config)
        n_frames = mel.shape[1]
        f0_i0 = max(0, int(round(w0 / HOP_SEC)))
        f0_slice = f0_fixed[f0_i0 : f0_i0 + n_frames]
        if f0_slice.size < n_frames:
            f0_slice = np.pad(f0_slice, (0, n_frames - f0_slice.size), mode="edge")
        elif f0_slice.size > n_frames:
            f0_slice = f0_slice[:n_frames]
        f0_prep = pm.prepare_f0_for_nsf(
            f0_slice.astype(np.float64), nsf_config, max_gap_ms=80.0, smooth_sigmas=(1.0,)
        )
        synth = _infer_nsf_chunked(mel, f0_prep)
        if synth.size < clip.size:
            synth = np.pad(synth, (0, clip.size - synth.size))
        else:
            synth = synth[: clip.size]

        inner0 = max(0, int(round((a - w0) * sr)))
        inner1 = min(clip.size, int(round((b - w0) * sr)))
        if inner1 <= inner0:
            continue
        mask = np.zeros(clip.size, dtype=np.float32)
        mask[inner0:inner1] = _cosine_window(inner1 - inner0, fade_samples).astype(np.float32)
        blended = clip * (1.0 - mask) + synth * mask
        out[s0:s1] = blended

    return np.clip(out, -1.0, 1.0).astype(np.float32)


__all__ = [
    "F0_CEIL",
    "F0_FLOOR",
    "HOP_SEC",
    "HOP_SIZE",
    "SAMPLE_RATE",
    "_ENGINE_CACHE",
    "_MSQP_CACHE",
    "_cosine_window",
    "_ensure_beautify_path",
    "_estimate_bpm",
    "_extract_f0_rmvpe",
    "_extract_local_f0_rmvpe",
    "_finite_or_none",
    "_fmt_time",
    "_hz_to_midi",
    "_load_engine",
    "_load_mono_44k",
    "_load_msqp",
    "_load_or_extract_f0",
    "_notes_from_f0_fallback",
    "_resolve_device",
    "_sentence_index_for",
    "_splice_audio_intervals",
    "_synthesize_f0_regions",
    "_word_label_for",
    "beat_targets",
    "load_beats",
    "log",
]
