#!/usr/bin/env python3
"""歌声美化子进程 Worker（运行在 stars 环境中，隔离 PyTorch / CUDA 依赖）。

通过原生调用 libs/huawei_beautify_project 各算法模块，提供三个子命令：
  - extract: RMVPE F0 提取 + pitch_note_detection 音符/过渡/滑音/颤音检测
  - detect:  调用原生检测器完成四类问题检测：
      1) 音高：pitch_center+pitch_drift (apply_pitch_controls + build_pitch_control_note_predictions)
      2) 技巧：note_vibrato_control (分类+规则度门控) + apply_glissando_to_control_f0 (滑音平滑度门控) + 长音漂移
      3) 音质：note_breathe_control (气口) + sibilance_a_control/note_sibilance_control (齿音) + note_onset_control (起音能量)
      4) 节奏：Beat This! 实测网格，回退 quantize_note_boundaries (IOI 网格推断 + Silence Align) + detect_repeated_phrase_duration_scales (重复句快慢)
  - fix:     严格按用户勾选的 issues 子集，调用对应原生修复器（NSF-HiFiGAN / 波形控制 / WSOLA）局部修复并拼回
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import traceback
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

if __package__:
    from .rhythm_grid import beat_targets, load_beats
else:
    # 直接执行或由 importlib 按文件加载时均从同一 Worker 目录解析。
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from rhythm_grid import beat_targets, load_beats
    finally:
        sys.path.pop(0)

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
        root = Path(__file__).resolve().parents[1] / "libs" / "huawei_beautify_project"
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
    import torch

    if requested and requested != "auto":
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return requested
    return "cuda:0" if torch.cuda.is_available() else "cpu"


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
    out = np.full(hz.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(hz) & (hz > 0)
    out[mask] = 69.0 + 12.0 * np.log2(hz[mask] / 440.0)
    return out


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


def _try_technique_predictions(wav_path: Path, work_dir: Path, device: str) -> Optional[Dict[str, Any]]:
    cache_file = work_dir / "techniques" / "song_prediction_cache.json"
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("status") == "ok":
                return cached
        except Exception:
            pass
    try:
        import technique_predictions as tp

        pred = tp.predict_song(wav_path, work_dir / "techniques", device=device)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(pred, ensure_ascii=False), encoding="utf-8")
        return pred
    except Exception as exc:
        print(f"[beautify_worker] technique_predictions skipped: {exc}", file=sys.stderr, flush=True)
        return None


def _run_stage1_native(
    wav_path: Path,
    f0: np.ndarray,
    duration: float,
    work_dir: Path,
    device: str,
) -> Tuple[Optional[Any], Optional[Dict[str, np.ndarray]], Optional[Dict[str, Any]], Path]:
    """运行原生 Stage 1 音符/过渡/滑音/颤音候选检测并写出 stage1_notes.TextGrid。"""
    tech_pred = _try_technique_predictions(wav_path, work_dir, device)
    textgrid_path = work_dir / "stage1_notes.TextGrid"
    try:
        import pitch_note_detection as pnd

        msqp = _load_msqp()
        pnd_args = msqp.build_arg_parser().parse_args([])
        pnd_args.dry_run = tech_pred is None
        pnd_args._model_technique_prediction = tech_pred
        pnd_args.mel_mode = "off"
        wf_feat = pnd.extract_pitch_aligned_waveform_features(
            wav_path,
            sample_rate=SAMPLE_RATE,
            hop_size=HOP_SIZE,
            n_frames=len(f0),
            envelope_smooth_ms=float(getattr(pnd_args, "pitch_note_waveform_envelope_smooth_ms", 35.0)),
        )
        res = pnd.detect_notes_from_f0(
            source_f0=f0,
            raw_f0=f0,
            duration=duration,
            frame_step=HOP_SEC,
            args=pnd_args,
            waveform_features=wf_feat,
            textgrid_path=textgrid_path,
        )
        return res, wf_feat, tech_pred, textgrid_path
    except Exception as exc:
        print(f"[beautify_worker] pitch_note_detection failed: {exc}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        return None, None, tech_pred, textgrid_path


def _ui_notes_from_stage1(res: Optional[Any], f0: np.ndarray) -> List[Dict[str, Any]]:
    if res is not None and getattr(res, "notes", None):
        notes: List[Dict[str, Any]] = []
        for n in res.notes:
            start = float(getattr(n, "start", 0.0))
            end = float(getattr(n, "end", start))
            if end <= start + 0.03:
                continue
            i0 = max(0, int(round(start / HOP_SEC)))
            i1 = min(len(f0), int(round(end / HOP_SEC)))
            seg = f0[i0:i1]
            voiced = seg[seg > 0]
            if voiced.size:
                midi_val = int(round(float(np.median(_hz_to_midi(voiced)))))
            else:
                midi_val = int(round(float(getattr(n, "midi_median", getattr(n, "midi", 60)))))
            notes.append({
                "start": round(start, 4),
                "end": round(end, 4),
                "midi": midi_val,
            })
        if notes:
            return notes
    return _notes_from_f0_fallback(f0, HOP_SEC)


def _finite_or_none(value: Any) -> Optional[float]:
    try:
        v = float(value)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _build_native_item(
    *,
    wav_path: Path,
    res: Any,
    tech_pred: Optional[Dict[str, Any]],
    textgrid_path: Path,
    bpm: float,
    msqp: Any,
) -> Dict[str, Any]:
    """构造满足 huawei_beautify_project 各原生控制模块契约的 item 字典。"""
    import pitch_note_detection as pnd

    note_events: List[Dict[str, Any]] = []
    rhythm_notes: List[Dict[str, Any]] = []
    for idx, n in enumerate(res.notes or [], start=1):
        n_index = int(getattr(n, "index", idx))
        start_sec = float(getattr(n, "start", 0.0))
        end_sec = float(getattr(n, "end", start_sec))
        midi_med = _finite_or_none(getattr(n, "midi_median", None))
        f0_med = _finite_or_none(getattr(n, "f0_median", None))
        label = str(getattr(n, "label", f"N{n_index:03d}"))
        row = {
            "index": n_index,
            "note_index": n_index,
            "start_sec": start_sec,
            "end_sec": end_sec,
            "f0_min": _finite_or_none(getattr(n, "f0_min", None)),
            "f0_max": _finite_or_none(getattr(n, "f0_max", None)),
            "f0_median": f0_med,
            "midi_median": midi_med,
            "label": label,
        }
        note_events.append(row)
        rhythm_notes.append({
            "index": n_index,
            "kind": "voiced_note",
            "start_sec": start_sec,
            "end_sec": end_sec,
            "pitch": int(round(midi_med)) if midi_med is not None else 60,
            "midi_median": midi_med,
            "label": label,
        })

    trans_preds = msqp.build_pitch_control_transition_predictions(res.transitions or [])
    for row in trans_preds:
        row["index"] = row["transition_index"]

    gliss_preds = msqp.build_pitch_control_transition_predictions(res.glissando_transitions or [])
    for row in gliss_preds:
        row["index"] = row["transition_index"]

    vib_det = getattr(res, "vibrato_detection", None) or {}
    vib_candidates = [dict(c) for c in (vib_det.get("candidates") or [])]
    vib_report = (getattr(res, "debug", None) or {}).get("vibrato_detection") or {}

    item: Dict[str, Any] = {
        "item_name": wav_path.stem,
        "wav_fn": str(wav_path),
        "stage1_preview_wav": str(wav_path),
        "stage1_quantized_wav": str(wav_path),
        "breathe_emotion_analysis_wav": str(wav_path),
        "note_schema_version": 2,
        "stage1_note_timeline_source": "stage1_rmvpe_post_rhythm",
        "stage1_note_textgrid": str(textgrid_path),
        "stage1_note_phrase_context": {
            "known_song_end": True,
            "next_note_gap_sec": None,
            "reason": "known_song_end",
        },
        "stage1_note_events": note_events,
        "stage1_note_transitions": trans_preds,
        "stage1_glissando_transitions": gliss_preds,
        "stage1_vibrato_candidates": vib_candidates,
        "stage1_vibrato_detection": vib_report,
        "stage1_vibrato_detection_version": pnd.VIBRATO_DETECTION_VERSION,
        "notes": rhythm_notes,
        "transitions": trans_preds,
        "glissando_transitions": gliss_preds,
        "bpm": float(bpm),
    }
    if tech_pred and tech_pred.get("status") == "ok":
        item["technique_prediction"] = tech_pred
        item["stage1_technique_prediction"] = tech_pred
    return item


def _build_rhythm_context(song_id: str, bpm: float, duration: float, msqp: Any) -> Any:
    beat_dur = 60.0 / max(float(bpm), 30.0)
    song_cfg = msqp.RhythmSongConfig(
        song_id=song_id,
        bpm=float(bpm),
        time_signature_numerator=4,
        time_signature_denominator=4,
        beat_duration_sec=beat_dur,
        grid_note_duration_sec=beat_dur,
        bar_duration_sec=beat_dur * 4.0,
        bpm_source="estimated_or_user",
        time_signature_source="default_4_4",
    )
    return msqp.RhythmItemContext(
        song_id=song_id,
        song_start_sec=0.0,
        item_duration_sec=float(duration),
        song_config=song_cfg,
    )


def _rhythm_args_namespace() -> Any:
    msqp = _load_msqp()
    ns = msqp.build_arg_parser().parse_args([])
    ns.rhythm_quantize_mode = "auto"
    ns.rhythm_grid_subdivision = 4
    ns.rhythm_phrase_correction = False
    ns.rhythm_phrase_tempo = False
    return ns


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


# --------------------------------------------------------------------------
# Subcommand: extract
# --------------------------------------------------------------------------
def cmd_extract(args: argparse.Namespace) -> int:
    beautify_root = _ensure_beautify_path()
    device = _resolve_device(args.device)
    wav_path = Path(args.wav).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    info = sf.info(str(wav_path))
    duration = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0

    print(f"[beautify_worker] extract RMVPE F0 on {device}", file=sys.stderr, flush=True)
    f0 = _extract_f0_rmvpe(wav_path, beautify_root, device)
    f0_path = work_dir / "f0_orig.npy"
    np.save(f0_path, f0.astype(np.float32))

    print("[beautify_worker] run native pitch_note_detection + technique_predictions", file=sys.stderr, flush=True)
    res, _wf_feat, tech_pred, textgrid_path = _run_stage1_native(wav_path, f0, duration, work_dir, device)
    notes = _ui_notes_from_stage1(res, f0)

    meta = {
        "duration": duration,
        "hop_sec": HOP_SEC,
        "notes": notes,
        "has_techniques": bool(tech_pred and tech_pred.get("status") == "ok"),
        "has_stage1_textgrid": textgrid_path.is_file(),
    }
    (work_dir / "pitch_notes_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_payload = {
        "f0_path": str(f0_path),
        "hop_sec": HOP_SEC,
        "duration": duration,
        "notes": notes,
    }
    Path(args.out_json).write_text(json.dumps(out_payload, ensure_ascii=False), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------
# Subcommand: detect (Native huawei_beautify_project Detectors)
# --------------------------------------------------------------------------
def cmd_detect(args: argparse.Namespace) -> int:
    beautify_root = _ensure_beautify_path()
    device = _resolve_device(args.device)
    wav_path = Path(args.wav).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    sentences = json.loads(Path(args.sentences_json).read_text(encoding="utf-8"))

    f0_path = work_dir / "f0_orig.npy"
    if f0_path.is_file():
        f0 = np.load(f0_path, allow_pickle=False).astype(np.float64)
    else:
        f0 = _extract_f0_rmvpe(wav_path, beautify_root, device)
        np.save(f0_path, f0.astype(np.float32))

    audio, sr = _load_mono_44k(wav_path)
    duration = float(audio.size) / float(sr) if sr else float(len(f0)) * HOP_SEC
    audio_2d = audio[:, None].astype(np.float32)

    msqp = _load_msqp()
    engine = _load_engine(device)

    print("[beautify_worker] detect: Stage 1 note & technique analysis", file=sys.stderr, flush=True)
    res, wf_feat, tech_pred, textgrid_path = _run_stage1_native(wav_path, f0, duration, work_dir, device)
    ui_notes = _ui_notes_from_stage1(res, f0)
    bpm_used = _estimate_bpm(sentences, ui_notes, args.bpm)

    issues: List[Dict[str, Any]] = []
    seq = 0
    detector_stats: Dict[str, Any] = {}

    def add_issue(
        *,
        category: str,
        itype: str,
        severity: str,
        start: float,
        end: float,
        value: float,
        unit: str,
        layer: str,
        title: str,
        detail: str,
        suggestion: str,
        midi: Optional[int] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        nonlocal seq
        a = max(0.0, min(duration, float(start)))
        b = max(a + 0.01, min(duration, float(end)))
        seq += 1
        row: Dict[str, Any] = {
            "id": f"iss_{seq:04d}",
            "category": category,
            "type": itype,
            "severity": severity,
            "sentenceIndex": _sentence_index_for((a + b) * 0.5, sentences),
            "start": round(a, 4),
            "end": round(b, 4),
            "value": round(float(value), 2),
            "unit": unit,
            "layer": layer,
            "title": title,
            "detail": detail,
            "suggestion": suggestion,
            "fixable": True,
            "fixed": False,
        }
        if midi is not None:
            row["midi"] = int(midi)
        if meta:
            row["meta"] = meta
        issues.append(row)

    item: Optional[Dict[str, Any]] = None
    adjusted_f0 = f0.copy()
    if res is not None:
        item = _build_native_item(
            wav_path=wav_path,
            res=res,
            tech_pred=tech_pred,
            textgrid_path=textgrid_path,
            bpm=bpm_used,
            msqp=msqp,
        )

    # ------------------------------------------------------------------
    # 1. 原生音高中心 & 音高漂移检测 (pitch_center+pitch_drift)
    # ------------------------------------------------------------------
    if res is not None and res.notes:
        try:
            import pitch_note_detection as pnd

            analyzer = pnd._analyzer()
            drift_f0, adjusted_f0, note_adjustments = analyzer.apply_pitch_controls(
                f0,
                res.notes,
                res.transitions,
                HOP_SEC,
                pitch_center=100.0,
                pitch_drift=100.0,
                pitch_drift_max_cents=50.0,
                pitch_drift_center="box",
            )
            note_preds = msqp.build_pitch_control_note_predictions(
                pitch_module=analyzer,
                notes=res.notes,
                source_f0=f0,
                drift_f0=drift_f0,
                target_f0=adjusted_f0,
                note_adjustments=note_adjustments,
                frame_step=HOP_SEC,
                tolerance=1e-6,
            )
            pitch_center_cnt = 0
            pitch_drift_cnt = 0
            for pred in note_preds:
                a = float(pred["start_sec"])
                b = float(pred["end_sec"])
                dur = b - a
                if dur < 0.08:
                    continue
                n_idx = int(pred["note_index"])
                sf_i = int(pred["start_frame"])
                ef_i = int(pred["end_frame"])
                target_midi_f = pred.get("pitch_center_target_midi")
                target_midi = int(round(float(target_midi_f))) if target_midi_f is not None else None
                center_st = float(pred.get("pitch_center_shift_semitones") or 0.0)
                center_cents = center_st * 100.0
                if bool(pred.get("f0_applied")) and 18.0 <= abs(center_cents) <= 120.0:
                    sev = "high" if abs(center_cents) >= 38.0 else "mid"
                    direction = "偏低" if center_cents > 0 else "偏高"
                    note_label = pred.get("note_name") or (f"MIDI {target_midi}" if target_midi is not None else "")
                    add_issue(
                        category="pitch",
                        itype="音高偏离",
                        severity=sev,
                        start=a,
                        end=b,
                        value=center_cents,
                        unit="cents",
                        layer="f0",
                        midi=target_midi,
                        title=f"音高{direction} {abs(center_cents):.0f}¢ ({_fmt_time(a)})",
                        detail=(
                            f"原生音高中心检测（{note_label}）：相对标准音高偏离约 {abs(center_cents):.0f} 音分。"
                        ),
                        suggestion=f"通过原生 Pitch Center 曲线平滑修正 {center_cents:+.0f} 音分。",
                        meta={
                            "native_kind": "pitch_center",
                            "note_index": n_idx,
                            "start_frame": sf_i,
                            "end_frame": ef_i,
                            "target_midi": target_midi,
                        },
                    )
                    pitch_center_cnt += 1

                # 长音漂移检测：比较原生 drift_f0 与原始 f0 在该音符内的最大漂移修正量
                src_seg = f0[sf_i:ef_i]
                drf_seg = drift_f0[sf_i:ef_i]
                valid = (src_seg > 0.0) & (drf_seg > 0.0) & np.isfinite(src_seg) & np.isfinite(drf_seg)
                if dur >= 0.45 and int(np.count_nonzero(valid)) >= 12:
                    delta_arr = 1200.0 * np.log2(drf_seg[valid] / src_seg[valid])
                    peak_idx = int(np.argmax(np.abs(delta_arr)))
                    peak_signed = float(delta_arr[peak_idx])
                    p90_abs = float(np.percentile(np.abs(delta_arr), 90))
                    if abs(peak_signed) >= 25.0 and p90_abs >= 16.0:
                        add_issue(
                            category="technique",
                            itype="长音",
                            severity="high" if abs(peak_signed) >= 42.0 else "mid",
                            start=a,
                            end=b,
                            value=peak_signed,
                            unit="cents",
                            layer="f0",
                            midi=target_midi,
                            title=f"长音漂移 {abs(peak_signed):.0f}¢ ({_fmt_time(a)})",
                            detail=(
                                f"原生音高漂移检测：持续 {dur:.2f}s 的音符存在内部漂移（峰值修正 {peak_signed:+.0f} 音分）。"
                            ),
                            suggestion="应用原生 Pitch Drift 曲线拉平长音内部音高漂移。",
                            meta={
                                "native_kind": "pitch_drift",
                                "note_index": n_idx,
                                "start_frame": sf_i,
                                "end_frame": ef_i,
                                "target_midi": target_midi,
                            },
                        )
                        pitch_drift_cnt += 1
            detector_stats["pitch"] = {
                "engine": "native_apply_pitch_controls",
                "notes": len(note_preds),
                "pitch_center_issues": pitch_center_cnt,
                "pitch_drift_issues": pitch_drift_cnt,
            }
        except Exception as exc:
            print(f"[beautify_worker] native pitch detect failed: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)

    # ------------------------------------------------------------------
    # 2. 原生滑音 & 颤音检测 (apply_glissando_to_control_f0 + note_vibrato_control)
    # ------------------------------------------------------------------
    if item is not None:
        gliss_mask = np.zeros(len(adjusted_f0), dtype=bool)
        after_gliss = adjusted_f0.copy()
        try:
            after_gliss, gliss_mask, gliss_events = msqp.apply_glissando_to_control_f0(
                item=item,
                base_f0=adjusted_f0,
                frame_step_sec=HOP_SEC,
                main_fix=engine,
            )
            gliss_cnt = 0
            for ev in gliss_events:
                if not ev.get("applied"):
                    continue
                a = float(ev["start_sec"])
                b = float(ev["end_sec"])
                peak_delta = float(ev.get("peak_delta_cents") or 0.0)
                if peak_delta < 12.0:
                    continue
                add_issue(
                    category="technique",
                    itype="滑音不流畅",
                    severity="mid" if peak_delta >= 45.0 else "low",
                    start=a,
                    end=b,
                    value=peak_delta,
                    unit="cents",
                    layer="f0",
                    title=f"滑音不流畅 {peak_delta:.0f}¢ ({_fmt_time(a)})",
                    detail=(
                        f"原生滑音平滑度门控检出非自然抖动过渡（最大平滑修正 {peak_delta:.0f} 音分）。"
                    ),
                    suggestion="使用原生滑音平滑曲线修正过渡段 F0。",
                    meta={
                        "native_kind": "glissando",
                        "transition_index": ev.get("transition_index"),
                    },
                )
                gliss_cnt += 1
            detector_stats["glissando"] = {
                "engine": "native_apply_glissando_to_control_f0",
                "total_events": len(gliss_events),
                "issues": gliss_cnt,
            }
        except Exception as exc:
            print(f"[beautify_worker] native glissando detect failed: {exc}", file=sys.stderr, flush=True)

        try:
            env_db = (
                np.asarray(wf_feat["envelope_db"], dtype=np.float64).reshape(-1)
                if wf_feat is not None and "envelope_db" in wf_feat
                else None
            )
            _after_vib, vib_events = msqp.apply_vibrato_to_control_f0(
                item=item,
                base_f0=after_gliss,
                frame_step_sec=HOP_SEC,
                gliss_mask=gliss_mask,
                main_fix=engine,
                raw_source_f0=f0,
                waveform_envelope_db=env_db,
            )
            vib_cnt = 0
            auto_vib_cnt = 0
            for ev in vib_events:
                if not ev.get("applied"):
                    continue
                a = float(ev["start_sec"])
                b = float(ev["end_sec"])
                is_auto = bool(ev.get("auto", False))
                reg = ev.get("regularity") or {}
                depth = float(ev.get("depth_cents") or reg.get("fitted_depth_cents") or 30.0)
                rate = float(ev.get("rate_hz") or reg.get("dominant_rate_hz") or 5.2)
                reasons = [str(r) for r in (reg.get("reason_codes") or [])]
                if not is_auto:
                    reason_text = f"（未通过规则度检查：{', '.join(reasons[:3])}）" if reasons else ""
                    add_issue(
                        category="technique",
                        itype="颤音不平稳",
                        severity="mid",
                        start=a,
                        end=b,
                        value=depth,
                        unit="cents",
                        layer="f0",
                        title=f"颤音不平稳 ({_fmt_time(a)})",
                        detail=(
                            f"原生颤音分类器确认为真颤音但周期/振幅不规则{reason_text}，建议按 {rate:.1f}Hz / {depth:.0f}¢ 规整。"
                        ),
                        suggestion="应用原生颤音规整算法，按实测频率与相位平滑波形。",
                        meta={
                            "native_kind": "vibrato",
                            "auto": False,
                            "source": ev.get("source"),
                            "rate_hz": round(rate, 3),
                            "depth_cents": round(depth, 2),
                        },
                    )
                    vib_cnt += 1
                else:
                    add_issue(
                        category="technique",
                        itype="长音",
                        severity="low",
                        start=a,
                        end=b,
                        value=depth,
                        unit="cents",
                        layer="f0",
                        title=f"长音尾音可加自然颤音 ({_fmt_time(a)})",
                        detail=(
                            f"原生稳定长音检测：持续 {b - a:.2f}s 的平稳长音缺乏颤音修饰，可加入 {rate:.1f}Hz 轻度自然颤音。"
                        ),
                        suggestion="应用原生稳定长音渐入式颤音控制。",
                        meta={
                            "native_kind": "vibrato_auto",
                            "auto": True,
                            "source": ev.get("source"),
                            "rate_hz": round(rate, 3),
                            "depth_cents": round(depth, 2),
                        },
                    )
                    auto_vib_cnt += 1
            detector_stats["vibrato"] = {
                "engine": "native_note_vibrato_control",
                "total_events": len(vib_events),
                "irregular_issues": vib_cnt,
                "auto_long_note_issues": auto_vib_cnt,
            }
        except Exception as exc:
            print(f"[beautify_worker] native vibrato detect failed: {exc}", file=sys.stderr, flush=True)

    # ------------------------------------------------------------------
    # 3. 原生音质/波形问题检测（气口 / 齿音 / 起音能量）
    # ------------------------------------------------------------------
    if item is not None and tech_pred and tech_pred.get("status") == "ok":
        # 3a. 原生气口检测 (note_breathe_control + engine.apply_breathe_volume_reduction)
        try:
            import note_breathe_control as nbc
            import technique_strength as strengths

            breathe_strength = float(strengths.DEFAULTS["breathe"])
            plan, b_report = nbc.prepare_plan(item, engine, strength=breathe_strength)
            breath_cnt = 0
            if plan and b_report.get("status") == "ok" and b_report.get("accepted_intervals"):
                with nbc.configured(engine, breathe_strength):
                    _fixed_b, b_events, _b_debug = engine.apply_breathe_volume_reduction(
                        audio_2d.copy(), sr, item, plan
                    )
                for ev in b_events or []:
                    if not ev.get("changed"):
                        continue
                    a = float(ev.get("start_sec", ev.get("start_sample", 0) / float(sr)))
                    b = float(ev.get("end_sec", ev.get("end_sample", 0) / float(sr)))
                    gain_db = float(ev.get("applied_gain_db") or ev.get("gain_db") or -6.0)
                    if abs(gain_db) < 0.8 or b <= a + 0.02:
                        continue
                    add_issue(
                        category="timbre",
                        itype="气口过强",
                        severity="high" if abs(gain_db) >= 8.0 else "mid",
                        start=a,
                        end=b,
                        value=gain_db,
                        unit="dB",
                        layer="mel",
                        title=f"气口偏强 {gain_db:+.1f}dB ({_fmt_time(a)})",
                        detail=(
                            f"原生气口模型检测并结合全曲响度评估：建议衰减 {abs(gain_db):.1f} dB。"
                        ),
                        suggestion=f"使用原生气口控制平滑衰减 {abs(gain_db):.1f} dB，保留自然呼吸感。",
                        meta={
                            "native_kind": "breath",
                            "applied_gain_db": round(gain_db, 2),
                        },
                    )
                    breath_cnt += 1
            detector_stats["breath"] = {
                "engine": "native_note_breathe_control",
                "issues": breath_cnt,
            }
        except Exception as exc:
            print(f"[beautify_worker] native breath detect failed: {exc}", file=sys.stderr, flush=True)

        # 3b. 原生齿音检测 (sibilance_a_control + fallback note_sibilance_control)
        try:
            import sibilance_a_control as sac

            _after_sib, sib_report, sib_events = sac.analyze_audio(
                item, audio_2d.copy(), sr, engine, strength=sac.DEFAULT_STRENGTH
            )
            sib_cnt = 0
            for ev in sib_events or []:
                if not ev.get("changed"):
                    continue
                a = float(ev.get("start_sec", ev.get("start_sample", 0) / float(sr)))
                b = float(ev.get("end_sec", ev.get("end_sample", 0) / float(sr)))
                deess_db = float(ev.get("deess_db_applied") or ev.get("applied_attenuation_db") or 4.0)
                if b <= a + 0.01:
                    continue
                add_issue(
                    category="timbre",
                    itype="齿音爆破",
                    severity="high" if abs(deess_db) >= 6.0 else "mid",
                    start=a,
                    end=b,
                    value=-abs(deess_db),
                    unit="dB",
                    layer="mel",
                    title=f"齿音偏刺 -{abs(deess_db):.1f}dB ({_fmt_time(a)})",
                    detail=(
                        f"原生齿音 Method A 声学检测：高频能量尖刺突出，建议高频柔化衰减 {abs(deess_db):.1f} dB。"
                    ),
                    suggestion="使用原生多频段柔性去齿音滤波局部衰减。",
                    meta={
                        "native_kind": "sibilance_a",
                        "deess_db": round(abs(deess_db), 2),
                    },
                )
                sib_cnt += 1
            if sib_cnt == 0 and item.get("stage1_note_transitions"):
                import note_sibilance_control as nsc

                _after_ns, _ns_rep, ns_events = nsc.analyze_audio(
                    item, audio_2d.copy(), sr, engine, strength=nsc.DEFAULT_STRENGTH
                )
                for ev in ns_events or []:
                    if not ev.get("changed"):
                        continue
                    a = float(ev.get("start_sec", ev.get("start_sample", 0) / float(sr)))
                    b = float(ev.get("end_sec", ev.get("end_sample", 0) / float(sr)))
                    deess_db = float(ev.get("deess_db_applied") or 4.0)
                    if b <= a + 0.01:
                        continue
                    add_issue(
                        category="timbre",
                        itype="齿音爆破",
                        severity="high" if abs(deess_db) >= 6.0 else "mid",
                        start=a,
                        end=b,
                        value=-abs(deess_db),
                        unit="dB",
                        layer="mel",
                        title=f"齿音偏刺 -{abs(deess_db):.1f}dB ({_fmt_time(a)})",
                        detail=(
                            f"原生音符过渡齿音检测：高频尖刺突出，建议衰减 {abs(deess_db):.1f} dB。"
                        ),
                        suggestion="使用原生高频去齿音算法局部衰减。",
                        meta={
                            "native_kind": "sibilance_note",
                            "deess_db": round(abs(deess_db), 2),
                        },
                    )
                    sib_cnt += 1
            detector_stats["sibilance"] = {
                "engine": "native_sibilance_a_control",
                "status": sib_report.get("status"),
                "issues": sib_cnt,
            }
        except Exception as exc:
            print(f"[beautify_worker] native sibilance detect failed: {exc}", file=sys.stderr, flush=True)

        # 3c. 原生起音能量动态检测 (note_onset_control)
        try:
            import note_onset_control as noc

            _outs, reps = noc.analyze_batch(
                [{"item": item, "audio": audio_2d.copy(), "sr": sr, "f0": f0}],
                engine,
                strength=noc.DEFAULT_STRENGTH,
                energy_mode="onset",
            )
            rep = reps.get(item["item_name"]) or {}
            onset_cnt = 0
            for ev in rep.get("events") or []:
                if not ev.get("changed"):
                    continue
                interval = ev.get("onset_interval_sec") or [
                    float(ev.get("start_sample", 0)) / float(sr),
                    float(ev.get("end_sample", 0)) / float(sr),
                ]
                a, b = float(interval[0]), float(interval[1])
                od = ev.get("onset_dynamic") or {}
                gain_db = float(
                    od.get("applied_gain_db")
                    or od.get("gain_db")
                    or od.get("target_gain_db")
                    or 0.0
                )
                if abs(gain_db) < 0.8 and ev.get("start_sample") is not None and ev.get("end_sample") is not None:
                    # 根据实际波形 RMS 变化计算有效增益 dB
                    out_arr = _outs.get(item["item_name"])
                    if out_arr is not None:
                        s0, s1 = int(ev["start_sample"]), int(ev["end_sample"])
                        r_in = float(np.sqrt(np.mean(audio_2d[s0:s1].astype(np.float64) ** 2)) + 1e-8)
                        r_out = float(np.sqrt(np.mean(out_arr[s0:s1].astype(np.float64) ** 2)) + 1e-8)
                        gain_db = 20.0 * math.log10(r_out / r_in)
                if abs(gain_db) < 0.8 or b <= a + 0.02:
                    continue
                direction = "突冲偏大" if gain_db < 0 else "起音偏弱"
                add_issue(
                    category="timbre",
                    itype="能量异常",
                    severity="high" if abs(gain_db) >= 4.0 else "mid",
                    start=a,
                    end=b,
                    value=gain_db,
                    unit="dB",
                    layer="mel",
                    title=f"乐句{direction} {gain_db:+.1f}dB ({_fmt_time(a)})",
                    detail=(
                        f"原生起音动态分析：相对全曲参考 RMS，该乐句起音段需调整 {gain_db:+.1f} dB。"
                    ),
                    suggestion="使用原生起音动态包络平滑调整响度。",
                    meta={
                        "native_kind": "onset",
                        "phrase_index": ev.get("phrase_index"),
                        "start_sample": ev.get("start_sample"),
                        "end_sample": ev.get("end_sample"),
                        "gain_db": round(gain_db, 2),
                    },
                )
                onset_cnt += 1
            detector_stats["onset"] = {
                "engine": "native_note_onset_control",
                "status": rep.get("status"),
                "issues": onset_cnt,
            }
        except Exception as exc:
            print(f"[beautify_worker] native onset detect failed: {exc}", file=sys.stderr, flush=True)

    # ------------------------------------------------------------------
    # 4. 原生节奏检测：
    #    4a) quantize_note_boundaries (IOI 网格推断 + Silence Align + 边界量化)
    #    4b) detect_repeated_phrase_duration_scales (重复乐句整体快慢一致性)
    # ------------------------------------------------------------------
    if item is not None and item.get("notes"):
        try:
            beats = load_beats(work_dir, duration)
            note_rows = item["notes"]
            if beats is not None:
                if args.bpm is None:
                    bpm_used = round(60.0 / float(np.median(np.diff(beats))), 2)
                targets = beat_targets(note_rows, beats)
                stats = {"engine": "beat_this_dbn", "beats": len(beats)}
            else:
                rctx = _build_rhythm_context(item["item_name"], bpm_used, duration, msqp)
                r_args = _rhythm_args_namespace()
                _, r_report = msqp.quantize_note_boundaries(
                    item,
                    rctx,
                    r_args,
                    wav_path=wav_path,
                    sr=sr,
                    f0_path=f0_path,
                )
                grid_step = float(r_report.get("grid_note_duration_sec") or (60.0 / bpm_used / 4.0))
                # 如果用户未显式指定 BPM，可用推断的 16 分音符网格步长反推更准确 BPM
                if args.bpm is None and 0.06 <= grid_step <= 0.35:
                    inferred_bpm = 60.0 / (grid_step * 4.0)
                    while inferred_bpm < 70.0:
                        inferred_bpm *= 2.0
                    while inferred_bpm > 160.0:
                        inferred_bpm /= 2.0
                    bpm_used = round(float(inferred_bpm), 1)

                before_iv = r_report.get("note_audio_intervals_before") or []
                after_iv = r_report.get("note_audio_intervals_after") or []
                elems_before = r_report.get("rhythm_elements_before") or []
                # note_index -> 关联的 boundary_indices（前边界=element_index-1，后边界=element_index）
                note_to_bidx: Dict[int, List[int]] = {}
                for el in elems_before:
                    ni = el.get("note_index")
                    ei = el.get("element_index")
                    if ni is not None and ei is not None:
                        bidxs = [int(ei)]
                        if int(ei) - 1 >= 1:
                            bidxs.insert(0, int(ei) - 1)
                        note_to_bidx[int(ni)] = bidxs

                targets = [
                    dict(index=i, start=float(before[0]), end=float(before[1]),
                         target=float(after[0]), target_end=float(after[1]),
                         meta={"rhythm_source": "ioi"})
                    for i, (before, after) in enumerate(zip(before_iv, after_iv))
                ]
                stats = {"engine": "native_quantize_note_boundaries", "status": r_report.get("status"),
                         "grid_step_ms": round(grid_step * 1000, 2),
                         "modified_boundaries": int(r_report.get("num_modified_boundaries") or 0)}

            rhythm_note_cnt = 0
            for row in targets:
                idx = row["index"]
                b0, b1 = row["start"], row["end"]
                a0, a1 = row["target"], row["target_end"]
                # err_ms < 0 表示原唱比网格早（抢拍），> 0 表示原唱比网格晚（拖拍）
                err_ms = (b0 - a0) * 1000.0
                if abs(err_ms) < 35.0 - 1e-8:
                    continue
                itype = "节奏抢拍" if err_ms < 0 else "节奏拖拍"
                label = _word_label_for(b0, b1, sentences)
                prefix = f"「{label}」" if label else ""
                ni = int(note_rows[idx].get("index", idx + 1)) if idx < len(note_rows) else idx + 1
                if beats is not None:
                    reference = f"Beat This! 实测拍点，每拍 {row['meta']['subdivision']} 等分"
                else:
                    reference = f"人声推估（IOI 网格 {grid_step * 1000:.0f}ms + Silence Align）"
                    row["meta"]["boundary_indices"] = note_to_bidx.get(ni, [])
                add_issue(
                    category="rhythm",
                    itype=itype,
                    severity="high" if abs(err_ms) >= 75.0 else "mid",
                    start=b0,
                    end=b1,
                    value=err_ms,
                    unit="ms",
                    layer="time",
                    title=f"{prefix}{itype} {abs(err_ms):.0f}ms ({_fmt_time(b0)})",
                    detail=f"{reference}，建议落点 {a0:.3f}s，起音偏移 {err_ms:+.0f} ms。",
                    suggestion=f"若非刻意处理，可试听 WSOLA 对齐（{-err_ms:+.0f} ms）。",
                    meta={
                        "native_kind": "rhythm_note",
                        "note_index": ni,
                        **row["meta"],
                        "target_start": round(a0, 4),
                        "target_end": round(a1, 4),
                    },
                )
                rhythm_note_cnt += 1
            detector_stats["rhythm_note"] = {**stats, "issues": rhythm_note_cnt}
        except Exception as exc:
            print(f"[beautify_worker] native rhythm note detect failed: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)

    # 4b. 重复乐句整体速度一致性 (detect_repeated_phrase_duration_scales)
    if len(sentences) >= 2:
        try:
            phrases_input: List[Tuple[str, int, Optional[float]]] = []
            for s in sentences:
                words = [w for w in (s.get("words") or []) if str(w.get("text") or "").strip()]
                norm_text = "".join(msqp.normalize_segment_text(str(w.get("text") or "")) for w in words)
                onsets = [float(w["start"]) for w in words if "start" in w]
                ioi = msqp.phrase_median_ioi(onsets) if len(onsets) >= 2 else None
                phrases_input.append((norm_text, len(words), ioi))
            scales = msqp.detect_repeated_phrase_duration_scales(phrases_input)
            tempo_cnt = 0
            for s, scale in zip(sentences, scales):
                if abs(float(scale) - 1.0) < 0.08:
                    continue
                # scale > 1 表示原句唱太快（需要拉长）；scale < 1 表示唱太慢（需要收紧）
                speed_ratio = 1.0 / float(scale)
                pct = (speed_ratio - 1.0) * 100.0
                itype = "节奏偏快" if speed_ratio > 1.0 else "节奏偏慢"
                a = float(s.get("start", 0.0))
                b = float(s.get("end", a))
                if b <= a + 0.3:
                    continue
                snippet = str(s.get("text") or "").strip()[:14]
                add_issue(
                    category="rhythm",
                    itype=itype,
                    severity="high" if abs(pct) >= 18.0 else "mid",
                    start=a,
                    end=b,
                    value=pct,
                    unit="%",
                    layer="time",
                    title=f"「{snippet}」{itype} {abs(pct):.0f}% ({_fmt_time(a)})",
                    detail=(
                        f"原生重复乐句对比：该句相对同歌词重复句平均速度{itype[2:]}约 {abs(pct):.0f}%（建议缩放系数 {scale:.2f}x）。"
                    ),
                    suggestion=f"通过 WSOLA 按 {scale:.2f}x 平滑回调该句整体语速。",
                    meta={
                        "native_kind": "rhythm_tempo",
                        "duration_scale": round(float(scale), 4),
                    },
                )
                tempo_cnt += 1
            detector_stats["rhythm_tempo"] = {
                "engine": "native_detect_repeated_phrase_duration_scales",
                "issues": tempo_cnt,
            }
        except Exception as exc:
            print(f"[beautify_worker] native phrase tempo detect failed: {exc}", file=sys.stderr, flush=True)

    issues.sort(key=lambda r: (r["start"], r["category"], r["id"]))
    cache = {
        "bpm": bpm_used,
        "detect_mode": args.detect_mode,
        "issue_count": len(issues),
        "detectors": detector_stats,
    }
    (work_dir / "detect_cache.json").write_text(
        json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out = {"issues": issues, "bpm": bpm_used}
    Path(args.out_json).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return 0


# --------------------------------------------------------------------------
# Subcommand: fix (Native huawei_beautify_project Fixers, Strictly Scoped)
# --------------------------------------------------------------------------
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


def _apply_timbre_issue_fallback(audio: np.ndarray, sr: int, iss: Dict[str, Any]) -> None:
    """当原生波形模块无法匹配特定手工/自定义问题时的兜底局部 DSP。"""
    a = float(iss["start"])
    b = float(iss["end"])
    s0 = max(0, int(round(a * sr)))
    s1 = min(audio.size, int(round(b * sr)))
    if s1 - s0 < 64:
        return
    itype = str(iss.get("type") or "")
    fade = min(int(0.015 * sr), (s1 - s0) // 3)
    env = _cosine_window(s1 - s0, fade).astype(np.float32)
    if itype == "气口过强":
        gain = 10.0 ** (-8.0 / 20.0)
        audio[s0:s1] = audio[s0:s1] * (1.0 - env * (1.0 - gain))
    elif itype == "齿音爆破":
        seg = audio[s0:s1].astype(np.float64)
        spec = np.fft.rfft(seg)
        freqs = np.fft.rfftfreq(seg.size, d=1.0 / sr)
        atten = np.ones_like(freqs)
        atten[freqs >= 4500.0] = 0.42
        processed = np.fft.irfft(spec * atten, n=seg.size).astype(np.float32)
        audio[s0:s1] = audio[s0:s1] * (1.0 - env) + processed * env
    elif itype == "能量异常":
        gain = 10.0 ** (-4.0 / 20.0)
        audio[s0:s1] = audio[s0:s1] * (1.0 - env * (1.0 - gain))


def _beat_anchors(issues, duration):
    """直接使用已选建议，左右固定锚点限制影响范围，不移动整句或后续拍点。"""
    points = sorted((float(x["start"]), float(x["meta"]["target_start"])) for x in issues)
    anchors = [(0.0, 0.0)]
    for i, (start, target) in enumerate(points):
        left = min(start, target) - 0.18
        right = max(start, target) + 0.18
        if left > max(anchors[-1]) + 0.04:
            anchors.append((left, left))
        if (start <= anchors[-1][0] or target <= anchors[-1][1]
                or max(start, target) >= duration):
            raise ValueError("节奏修复目标冲突，请减少选中项后重试")
        anchors.append((start, target))
        limit = min(points[i + 1]) if i + 1 < len(points) else duration
        if right < limit - 0.04:
            anchors.append((right, right))
    anchors.append((duration, duration))
    return [x for x, _ in anchors], [y for _, y in anchors]


def _build_rhythm_anchors_from_issues(
    rhythm_issues: Sequence[Dict[str, Any]],
    duration: float,
) -> Tuple[List[float], List[float]]:
    """当包含句子级快慢缩放或混合手工节奏问题时，构造严格单调的时间映射锚点。"""
    anchors: List[Tuple[float, float]] = [(0.0, 0.0)]
    cumulative_shift = 0.0
    for iss in sorted(rhythm_issues, key=lambda r: float(r["start"])):
        meta = iss.get("meta") or {}
        a = float(iss["start"])
        b = float(iss["end"])
        if meta.get("native_kind") == "rhythm_tempo" or iss.get("type") in ("节奏偏快", "节奏偏慢"):
            scale = float(meta.get("duration_scale") or 1.0)
            if scale <= 0.5 or scale >= 2.0:
                continue
            target_a = a + cumulative_shift
            target_b = target_a + (b - a) * scale
            if a > anchors[-1][0] + 0.05 and target_a > anchors[-1][1] + 0.05:
                anchors.append((a, target_a))
            if b > anchors[-1][0] + 0.05 and target_b > anchors[-1][1] + 0.05:
                anchors.append((b, target_b))
                cumulative_shift = target_b - b
        else:
            target_start = meta.get("target_start")
            if target_start is not None:
                target_a = float(target_start) + cumulative_shift
            else:
                err_sec = float(iss.get("value") or 0.0) / 1000.0
                target_a = a - err_sec + cumulative_shift
            target_a = max(0.01, min(duration - 0.01, target_a))
            if a > anchors[-1][0] + 0.05 and target_a > anchors[-1][1] + 0.05:
                anchors.append((a, target_a))
            target_b = b + cumulative_shift
            if b > anchors[-1][0] + 0.05 and target_b > anchors[-1][1] + 0.05:
                anchors.append((b, target_b))
    final_dst = max(anchors[-1][1] + 0.01, duration + cumulative_shift)
    if duration > anchors[-1][0] + 0.01:
        anchors.append((duration, final_dst))
    return [p[0] for p in anchors], [p[1] for p in anchors]


def cmd_fix(args: argparse.Namespace) -> int:
    beautify_root = _ensure_beautify_path()
    wav_path = Path(args.wav).resolve()
    work_dir = Path(args.work_dir).resolve()
    issues = json.loads(Path(args.issues_json).read_text(encoding="utf-8"))
    sentences = json.loads(Path(args.sentences_json).read_text(encoding="utf-8"))

    active = [iss for iss in issues if iss.get("fixed")]
    beat_only = bool(active) and all((x.get("meta") or {}).get("rhythm_source") == "beat_this_dbn"
                                     for x in active)
    if beat_only and sf.info(wav_path).samplerate == SAMPLE_RATE:
        # 实测网格的 WSOLA 复用已保存的起音和目标，不需要重新分析人声。
        audio, sr = sf.read(wav_path, dtype="float32")
    else:
        audio, sr = _load_mono_44k(wav_path)
    duration = len(audio) / float(sr)
    f0_path = work_dir / "f0_orig.npy"
    if beat_only and wav_path.name == "vocals_fixed.wav" and (work_dir / "f0_fixed.npy").is_file():
        f0_path = work_dir / "f0_fixed.npy"
    f0_orig = np.load(f0_path, allow_pickle=False).astype(np.float64)
    f0_fixed = f0_orig.copy()

    if not active:
        out_wav = work_dir / "audio_fixed.wav"
        out_f0 = work_dir / "f0_fixed.npy"
        sf.write(str(out_wav), audio, sr, subtype="PCM_16")
        np.save(out_f0, f0_orig.astype(np.float32))
        Path(args.out_json).write_text(
            json.dumps({
                "audio_fixed": str(out_wav),
                "f0_fixed": str(out_f0),
                "regions": [],
                "sentences_fixed": None,
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        return 0

    item = None
    if not beat_only:
        device = _resolve_device(args.device)
        msqp = _load_msqp()
        engine = _load_engine(device)
        res, wf_feat, tech_pred, textgrid_path = _run_stage1_native(wav_path, f0_orig, duration, work_dir, device)

        bpm_used = 120.0
        detect_cache_path = work_dir / "detect_cache.json"
        if detect_cache_path.is_file():
            try:
                bpm_used = float(json.loads(detect_cache_path.read_text(encoding="utf-8")).get("bpm") or 120.0)
            except Exception:
                bpm_used = 120.0
        item = (
            _build_native_item(
                wav_path=wav_path,
                res=res,
                tech_pred=tech_pred,
                textgrid_path=textgrid_path,
                bpm=bpm_used,
                msqp=msqp,
            )
            if res is not None
            else None
        )

    f0_regions: List[Tuple[float, float]] = []
    all_regions: List[Tuple[float, float]] = []

    # ------------------------------------------------------------------
    # 1. 原生 F0 级修复（Pitch Center / Pitch Drift / Glissando / Vibrato）
    # ------------------------------------------------------------------
    f0_issues = [iss for iss in active if iss.get("layer") == "f0"]
    if f0_issues:
        # 1a. 音高中心 & 长音漂移（严格仅针对勾选的音符/模式拼接原生曲线）
        selected_center_notes: Set[int] = set()
        selected_drift_notes: Set[int] = set()
        custom_pitch_issues: List[Dict[str, Any]] = []
        selected_gliss_issues: List[Dict[str, Any]] = []
        selected_vib_issues: List[Dict[str, Any]] = []

        for iss in f0_issues:
            meta = iss.get("meta") or {}
            nk = meta.get("native_kind")
            itype = str(iss.get("type") or "")
            if nk == "pitch_center" and meta.get("note_index") is not None:
                selected_center_notes.add(int(meta["note_index"]))
            elif nk == "pitch_drift" and meta.get("note_index") is not None:
                selected_drift_notes.add(int(meta["note_index"]))
            elif nk == "glissando" or itype == "滑音不流畅":
                selected_gliss_issues.append(iss)
            elif nk in ("vibrato", "vibrato_auto") or itype == "颤音不平稳":
                selected_vib_issues.append(iss)
            else:
                custom_pitch_issues.append(iss)

        if (selected_center_notes or selected_drift_notes) and res is not None and res.notes:
            try:
                import pitch_note_detection as pnd

                analyzer = pnd._analyzer()
                drift_f0, adjusted_f0, _ = analyzer.apply_pitch_controls(
                    f0_orig,
                    res.notes,
                    res.transitions,
                    HOP_SEC,
                    pitch_center=100.0,
                    pitch_drift=100.0,
                    pitch_drift_max_cents=50.0,
                    pitch_drift_center="box",
                )
                n_frames = len(f0_fixed)
                ramp_frames = max(2, int(round(0.02 / HOP_SEC)))
                for note in res.notes:
                    n_idx = int(getattr(note, "index", 0))
                    want_center = n_idx in selected_center_notes
                    want_drift = n_idx in selected_drift_notes
                    if not (want_center or want_drift):
                        continue
                    i0, i1 = analyzer.event_to_frame_range(note, HOP_SEC, n_frames)
                    if i1 - i0 < 2:
                        continue
                    src = f0_fixed[i0:i1]
                    drf = drift_f0[i0:i1]
                    adj = adjusted_f0[i0:i1]
                    valid = (src > 0.0) & (drf > 0.0) & (adj > 0.0)
                    if not np.any(valid):
                        continue
                    if want_center and want_drift:
                        target = adj
                    elif want_drift:
                        target = drf
                    else:
                        # 仅应用音高中心偏移量（保持原始音符内漂移轮廓）
                        target = src.copy()
                        target[valid] = src[valid] * (adj[valid] / drf[valid])
                    w = _cosine_window(i1 - i0, ramp_frames)
                    seg = src.copy()
                    seg[valid] = src[valid] * (1.0 - w[valid]) + target[valid] * w[valid]
                    f0_fixed[i0:i1] = seg
                    a, b = float(note.start), float(note.end)
                    f0_regions.append((a, b))
                    all_regions.append((a, b))
            except Exception as exc:
                print(f"[beautify_worker] native pitch fix failed: {exc}", file=sys.stderr, flush=True)
                custom_pitch_issues.extend(
                    iss for iss in f0_issues
                    if (iss.get("meta") or {}).get("native_kind") in ("pitch_center", "pitch_drift")
                )

        # 兜底处理非原生/手工构造的 F0 问题
        for iss in custom_pitch_issues:
            a, b = float(iss["start"]), float(iss["end"])
            i0 = max(0, int(round(a / HOP_SEC)))
            i1 = min(len(f0_fixed), int(round(b / HOP_SEC)))
            if i1 - i0 < 2:
                continue
            seg = f0_fixed[i0:i1].copy()
            voiced = seg > 0
            if not np.any(voiced):
                continue
            itype = str(iss.get("type") or "")
            w = _cosine_window(i1 - i0, max(2, int(0.02 / HOP_SEC)))
            if itype in ("音高偏离", "半音纠错"):
                cents = float(iss.get("value") or 0.0)
                target = seg * (2.0 ** (cents / 1200.0))
                seg[voiced] = seg[voiced] * (1.0 - w[voiced]) + target[voiced] * w[voiced]
            elif itype == "长音":
                target_midi = (iss.get("meta") or {}).get("target_midi")
                if target_midi is not None:
                    target_hz = 440.0 * (2.0 ** ((float(target_midi) - 69.0) / 12.0))
                    seg[voiced] = seg[voiced] * (1.0 - 0.75 * w[voiced]) + target_hz * (0.75 * w[voiced])
            f0_fixed[i0:i1] = seg
            f0_regions.append((a, b))
            all_regions.append((a, b))

        # 1b. 原生滑音修复（仅作用于选中的 glissando transitions）
        gliss_mask_fix = np.zeros(len(f0_fixed), dtype=bool)
        if selected_gliss_issues and item is not None:
            try:
                sel_tidx = {
                    int((iss.get("meta") or {})["transition_index"])
                    for iss in selected_gliss_issues
                    if (iss.get("meta") or {}).get("transition_index") is not None
                }
                filtered_gliss = []
                for tr in item.get("stage1_glissando_transitions") or []:
                    t_idx = tr.get("transition_index")
                    ta, tb = float(tr["start_sec"]), float(tr["end_sec"])
                    matched = (t_idx is not None and int(t_idx) in sel_tidx) or any(
                        min(tb, float(iss["end"])) > max(ta, float(iss["start"]))
                        for iss in selected_gliss_issues
                    )
                    if matched:
                        filtered_gliss.append(tr)
                if filtered_gliss:
                    item_gliss = copy.deepcopy(item)
                    item_gliss["stage1_glissando_transitions"] = filtered_gliss
                    f0_fixed, gliss_mask_fix, g_events = msqp.apply_glissando_to_control_f0(
                        item=item_gliss,
                        base_f0=f0_fixed,
                        frame_step_sec=HOP_SEC,
                        main_fix=engine,
                    )
                    for ev in g_events:
                        if ev.get("applied"):
                            reg = (float(ev["start_sec"]), float(ev["end_sec"]))
                            f0_regions.append(reg)
                            all_regions.append(reg)
            except Exception as exc:
                print(f"[beautify_worker] native glissando fix failed: {exc}", file=sys.stderr, flush=True)

        # 1c. 原生颤音修复（计算原生规整曲线后，仅拼接选中的颤音/长音颤音区段）
        if selected_vib_issues and item is not None:
            try:
                env_db = (
                    np.asarray(wf_feat["envelope_db"], dtype=np.float64).reshape(-1)
                    if wf_feat is not None and "envelope_db" in wf_feat
                    else None
                )
                after_vib, _v_events = msqp.apply_vibrato_to_control_f0(
                    item=item,
                    base_f0=f0_fixed,
                    frame_step_sec=HOP_SEC,
                    gliss_mask=gliss_mask_fix,
                    main_fix=engine,
                    raw_source_f0=f0_orig,
                    waveform_envelope_db=env_db,
                )
                ramp_frames = max(2, int(round(0.02 / HOP_SEC)))
                for iss in selected_vib_issues:
                    a, b = float(iss["start"]), float(iss["end"])
                    i0 = max(0, int(round(a / HOP_SEC)))
                    i1 = min(len(f0_fixed), int(round(b / HOP_SEC)))
                    if i1 - i0 < 2:
                        continue
                    src = f0_fixed[i0:i1]
                    tgt = after_vib[i0:i1]
                    valid = (src > 0.0) & (tgt > 0.0)
                    if np.any(valid):
                        w = _cosine_window(i1 - i0, ramp_frames)
                        seg = src.copy()
                        seg[valid] = src[valid] * (1.0 - w[valid]) + tgt[valid] * w[valid]
                        f0_fixed[i0:i1] = seg
                        f0_regions.append((a, b))
                        all_regions.append((a, b))
            except Exception as exc:
                print(f"[beautify_worker] native vibrato fix failed: {exc}", file=sys.stderr, flush=True)

    fixed_audio = audio.copy()
    if f0_regions:
        print(f"[beautify_worker] synthesize {len(f0_regions)} F0 regions on {device}", file=sys.stderr, flush=True)
        fixed_audio = _synthesize_f0_regions(fixed_audio, f0_fixed, f0_regions, device)

    # ------------------------------------------------------------------
    # 2. 原生音质/波形修饰（气口 / 齿音 / 起音能量，严格仅拼回选中区段）
    # ------------------------------------------------------------------
    mel_issues = [iss for iss in active if iss.get("layer") == "mel"]
    if mel_issues:
        breath_sel = [iss for iss in mel_issues if iss.get("type") == "气口过强"]
        sib_a_sel = [
            iss for iss in mel_issues
            if iss.get("type") == "齿音爆破" and (iss.get("meta") or {}).get("native_kind") != "sibilance_note"
        ]
        sib_n_sel = [
            iss for iss in mel_issues
            if iss.get("type") == "齿音爆破" and (iss.get("meta") or {}).get("native_kind") == "sibilance_note"
        ]
        onset_sel = [iss for iss in mel_issues if iss.get("type") == "能量异常"]

        if breath_sel:
            applied_native = False
            if item is not None and item.get("technique_prediction"):
                try:
                    import note_breathe_control as nbc
                    import technique_strength as strengths

                    breathe_strength = float(strengths.DEFAULTS["breathe"])
                    plan, b_report = nbc.prepare_plan(item, engine, strength=breathe_strength)
                    if plan and b_report.get("status") == "ok" and b_report.get("accepted_intervals"):
                        with nbc.configured(engine, breathe_strength):
                            proc_2d, _ev, _dbg = engine.apply_breathe_volume_reduction(
                                fixed_audio[:, None].astype(np.float32), sr, item, plan
                            )
                        intervals = [(float(iss["start"]), float(iss["end"])) for iss in breath_sel]
                        fixed_audio = _splice_audio_intervals(fixed_audio, proc_2d[:, 0], intervals, sr)
                        applied_native = True
                except Exception as exc:
                    print(f"[beautify_worker] native breath fix fallback: {exc}", file=sys.stderr, flush=True)
            if not applied_native:
                for iss in breath_sel:
                    _apply_timbre_issue_fallback(fixed_audio, sr, iss)
            all_regions.extend((float(iss["start"]), float(iss["end"])) for iss in breath_sel)

        if sib_a_sel:
            applied_native = False
            if item is not None and item.get("technique_prediction"):
                try:
                    import sibilance_a_control as sac

                    proc_2d, _rep, _ev = sac.analyze_audio(
                        item, fixed_audio[:, None].astype(np.float32), sr, engine, strength=sac.DEFAULT_STRENGTH
                    )
                    intervals = [(float(iss["start"]), float(iss["end"])) for iss in sib_a_sel]
                    fixed_audio = _splice_audio_intervals(fixed_audio, proc_2d[:, 0], intervals, sr)
                    applied_native = True
                except Exception as exc:
                    print(f"[beautify_worker] native sibilance_a fix fallback: {exc}", file=sys.stderr, flush=True)
            if not applied_native:
                for iss in sib_a_sel:
                    _apply_timbre_issue_fallback(fixed_audio, sr, iss)
            all_regions.extend((float(iss["start"]), float(iss["end"])) for iss in sib_a_sel)

        if sib_n_sel:
            applied_native = False
            if item is not None:
                try:
                    import note_sibilance_control as nsc

                    proc_2d, _rep, _ev = nsc.analyze_audio(
                        item, fixed_audio[:, None].astype(np.float32), sr, engine, strength=nsc.DEFAULT_STRENGTH
                    )
                    intervals = [(float(iss["start"]), float(iss["end"])) for iss in sib_n_sel]
                    fixed_audio = _splice_audio_intervals(fixed_audio, proc_2d[:, 0], intervals, sr)
                    applied_native = True
                except Exception as exc:
                    print(f"[beautify_worker] native note_sibilance fix fallback: {exc}", file=sys.stderr, flush=True)
            if not applied_native:
                for iss in sib_n_sel:
                    _apply_timbre_issue_fallback(fixed_audio, sr, iss)
            all_regions.extend((float(iss["start"]), float(iss["end"])) for iss in sib_n_sel)

        if onset_sel:
            applied_native = False
            if item is not None and item.get("technique_prediction"):
                try:
                    import note_onset_control as noc

                    outs, _reps = noc.analyze_batch(
                        [{"item": item, "audio": fixed_audio[:, None].astype(np.float32), "sr": sr, "f0": f0_fixed}],
                        engine,
                        strength=noc.DEFAULT_STRENGTH,
                        energy_mode="onset",
                    )
                    proc_2d = outs.get(item["item_name"])
                    if proc_2d is not None:
                        intervals = [(float(iss["start"]), float(iss["end"])) for iss in onset_sel]
                        fixed_audio = _splice_audio_intervals(fixed_audio, proc_2d[:, 0], intervals, sr)
                        applied_native = True
                except Exception as exc:
                    print(f"[beautify_worker] native onset fix fallback: {exc}", file=sys.stderr, flush=True)
            if not applied_native:
                for iss in onset_sel:
                    _apply_timbre_issue_fallback(fixed_audio, sr, iss)
            all_regions.extend((float(iss["start"]), float(iss["end"])) for iss in onset_sel)

    # ------------------------------------------------------------------
    # 3. 原生节奏修复（quantize_note_boundaries 边界约束 + WSOLA）
    # ------------------------------------------------------------------
    rhythm_issues = [iss for iss in active if iss.get("layer") == "time" or iss.get("category") == "rhythm"]
    sentences_fixed = None
    if rhythm_issues:
        import rhythm_wsola_core as wsola

        src_bounds: List[float] = []
        dst_bounds: List[float] = []
        has_tempo = any(
            (iss.get("meta") or {}).get("native_kind") == "rhythm_tempo"
            or iss.get("type") in ("节奏偏快", "节奏偏慢")
            for iss in rhythm_issues
        )
        selected_bidx: Set[int] = set()
        for iss in rhythm_issues:
            for bi in (iss.get("meta") or {}).get("boundary_indices") or []:
                selected_bidx.add(int(bi))

        measured = any((x.get("meta") or {}).get("rhythm_source") == "beat_this_dbn" for x in rhythm_issues)
        if measured and not has_tempo:
            src_bounds, dst_bounds = _beat_anchors(rhythm_issues, duration)
        elif not has_tempo and selected_bidx and item is not None and item.get("notes"):
            try:
                rctx = _build_rhythm_context(item["item_name"], bpm_used, duration, msqp)
                _, r_report = msqp.quantize_note_boundaries(
                    item,
                    rctx,
                    _rhythm_args_namespace(),
                    only_boundary_indices=selected_bidx,
                    wav_path=wav_path,
                    sr=sr,
                    f0_path=f0_path,
                )
                sb = r_report.get("rhythm_audio_bounds_before") or []
                db = r_report.get("rhythm_audio_bounds_after") or []
                if len(sb) >= 3 and len(sb) == len(db):
                    src_bounds = [float(x) for x in sb]
                    dst_bounds = [float(x) for x in db]
            except Exception as exc:
                print(f"[beautify_worker] native rhythm bounds fallback: {exc}", file=sys.stderr, flush=True)

        if len(src_bounds) < 3:
            src_bounds, dst_bounds = _build_rhythm_anchors_from_issues(rhythm_issues, duration)

        if not measured or has_tempo:
            for iss in rhythm_issues:
                all_regions.append((float(iss["start"]), float(iss["end"])))

        if len(src_bounds) >= 3 and len(src_bounds) == len(dst_bounds):
            # 仅对存在时长缩放的最小连续区间运行 WSOLA，避免整曲纯 Python 循环耗时并保持未改区段无损
            changed_segs = [
                i for i in range(len(src_bounds) - 1)
                if abs((dst_bounds[i + 1] - dst_bounds[i]) - (src_bounds[i + 1] - src_bounds[i])) > 1e-4
            ]
            spans = []
            if measured and not has_tempo:
                # 两个固定锚点之间的未勾选片段无需重采样。按时间倒序处理不改变前面的索引。
                fixed_points = [i for i, (s, d) in enumerate(zip(src_bounds, dst_bounds)) if s == d]
                spans = [(i, j) for i, j in zip(fixed_points, fixed_points[1:]) if j > i + 1]
                all_regions.extend((src_bounds[i], src_bounds[j]) for i, j in spans)
            elif changed_segs:
                spans = [(changed_segs[0], changed_segs[-1] + 1)]
            for k0, k1 in reversed(spans):
                s_start = src_bounds[k0]
                s_end = src_bounds[k1]
                d_start = dst_bounds[k0]
                i0 = max(0, int(round(s_start * sr)))
                i1 = min(len(fixed_audio), int(round(s_end * sr)))
                sub_src = [float(x - s_start) for x in src_bounds[k0 : k1 + 1]]
                sub_dst = [float(x - d_start) for x in dst_bounds[k0 : k1 + 1]]
                if measured and not has_tempo:
                    sub_dst[-1] = (i1 - i0) / sr
                warped_mid = wsola.render_rhythm_quantized_audio_array_whole_utterance(
                    fixed_audio[i0:i1],
                    sr,
                    sub_src,
                    sub_dst,
                    wsola_frame_length=int(0.04 * sr),
                    wsola_hop=int(0.02 * sr),
                    wsola_search_radius=int(0.004 * sr),
                )
                if measured and not has_tempo:
                    fixed_audio[i0:i1] = warped_mid
                else:
                    fixed_audio = np.concatenate([fixed_audio[:i0], warped_mid, fixed_audio[i1:]]).astype(np.float32)
            sentences_fixed = []
            for s in sentences:
                ns = dict(s)
                ns["start"] = round(wsola.map_time_between_bounds(float(s["start"]), src_bounds, dst_bounds), 4)
                ns["end"] = round(wsola.map_time_between_bounds(float(s["end"]), src_bounds, dst_bounds), 4)
                new_words = []
                for w in s.get("words") or []:
                    nw = dict(w)
                    nw["start"] = round(wsola.map_time_between_bounds(float(w["start"]), src_bounds, dst_bounds), 4)
                    nw["end"] = round(wsola.map_time_between_bounds(float(w["end"]), src_bounds, dst_bounds), 4)
                    new_words.append(nw)
                ns["words"] = new_words
                sentences_fixed.append(ns)
            new_n_frames = max(1, int(round(dst_bounds[-1] / HOP_SEC)))
            t_grid = np.arange(new_n_frames, dtype=np.float64) * HOP_SEC
            t_src = np.interp(t_grid, dst_bounds, src_bounds)
            idx_src = np.clip(np.round(t_src / HOP_SEC).astype(int), 0, max(0, len(f0_fixed) - 1))
            f0_fixed = f0_fixed[idx_src]

    out_wav = work_dir / "audio_fixed.wav"
    out_f0 = work_dir / "f0_fixed.npy"
    sf.write(str(out_wav), np.clip(fixed_audio, -1.0, 1.0).astype(np.float32), sr, subtype="PCM_24" if beat_only else "PCM_16")
    np.save(out_f0, f0_fixed.astype(np.float32))

    merged_regions: List[List[float]] = []
    for a, b in sorted(all_regions):
        if merged_regions and a <= merged_regions[-1][1] + 0.05:
            merged_regions[-1][1] = round(max(merged_regions[-1][1], b), 4)
        else:
            merged_regions.append([round(a, 4), round(b, 4)])

    Path(args.out_json).write_text(
        json.dumps(
            {
                "audio_fixed": str(out_wav),
                "f0_fixed": str(out_f0),
                "regions": merged_regions,
                "sentences_fixed": sentences_fixed,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


# --------------------------------------------------------------------------
# Subcommand: technique (User-Selected Region Vocal Technique Processing)
# --------------------------------------------------------------------------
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
        raise ValueError(f"选区时长过短或超出音频范围：[{start_sec:.3f}, {end_sec:.3f}]（总长 {duration:.2f}s）")

    # 读取当前 F0（优先用户传入 -> work_dir/f0_fixed.npy -> work_dir/f0_orig.npy -> 局部现提）
    expected_frames = max(1, int(round(duration / HOP_SEC)))
    f0_base: Optional[np.ndarray] = None
    f0_candidates: List[Path] = []
    if args.f0_path:
        f0_candidates.append(Path(args.f0_path))
    f0_candidates.extend([work_dir / "f0_fixed.npy", work_dir / "f0_orig.npy"])
    for cand in f0_candidates:
        if cand.is_file():
            arr = np.load(cand, allow_pickle=False).astype(np.float64).reshape(-1)
            if abs(arr.size - expected_frames) <= max(15, int(expected_frames * 0.02)):
                f0_base = arr
                break

    needs_f0 = technique in ("vibrato", "glissando", "pitch_stabilize")
    if f0_base is None:
        if needs_f0:
            f0_base = _extract_local_f0_rmvpe(
                audio, sr, start_sec, end_sec, beautify_root, work_dir, device
            )
        else:
            f0_base = np.zeros(expected_frames, dtype=np.float64)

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


# --------------------------------------------------------------------------
# Subcommand: melody (NSF-HiFiGAN Fast Melody Editing on F0)
# --------------------------------------------------------------------------
VALID_MELODY_MODES = ("transpose", "invert", "retrograde", "notes")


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
        raise ValueError(f"选区时长过短或超出音频范围：[{start_sec:.3f}, {end_sec:.3f}]（总长 {duration:.2f}s）")

    note_targets = None
    if args.notes_json:
        note_targets = json.loads(Path(args.notes_json).read_text(encoding="utf-8"))

    # 优先复用已有整曲 F0；若没有（如 CLI 单独跑），仅对局部选区窗口跑 RMVPE，省去整曲耗时
    expected_frames = max(1, int(round(duration / HOP_SEC)))
    f0_base: Optional[np.ndarray] = None
    f0_candidates: List[Path] = []
    if args.f0_path:
        f0_candidates.append(Path(args.f0_path))
    f0_candidates.extend([work_dir / "f0_fixed.npy", work_dir / "f0_orig.npy"])
    for cand in f0_candidates:
        if cand.is_file():
            arr = np.load(cand, allow_pickle=False).astype(np.float64).reshape(-1)
            if abs(arr.size - expected_frames) <= max(15, int(expected_frames * 0.02)):
                f0_base = arr
                break

    if f0_base is None:
        f0_base = _extract_local_f0_rmvpe(
            audio, sr, start_sec, end_sec, beautify_root, work_dir, device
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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="huawei_beautify_project worker for song-edit")
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract")
    pe.add_argument("--wav", required=True)
    pe.add_argument("--work-dir", required=True)
    pe.add_argument("--out-json", required=True)
    pe.add_argument("--device", default="auto")

    pd = sub.add_parser("detect")
    pd.add_argument("--wav", required=True)
    pd.add_argument("--work-dir", required=True)
    pd.add_argument("--sentences-json", required=True)
    pd.add_argument("--out-json", required=True)
    pd.add_argument("--bpm", type=float, default=None)
    pd.add_argument("--detect-mode", default="algorithm")
    pd.add_argument("--device", default="auto")

    pf = sub.add_parser("fix")
    pf.add_argument("--wav", required=True)
    pf.add_argument("--work-dir", required=True)
    pf.add_argument("--issues-json", required=True)
    pf.add_argument("--sentences-json", required=True)
    pf.add_argument("--out-json", required=True)
    pf.add_argument("--device", default="auto")

    pt = sub.add_parser("technique")
    pt.add_argument("--wav", required=True)
    pt.add_argument("--work-dir", required=True)
    pt.add_argument("--start", type=float, required=True)
    pt.add_argument("--end", type=float, required=True)
    pt.add_argument("--technique", required=True)
    pt.add_argument("--mode", default="")
    pt.add_argument("--strength", type=float, default=0.65)
    pt.add_argument("--rate-hz", type=float, default=5.4)
    pt.add_argument("--semitones", type=float, default=1.8)
    pt.add_argument("--f0-path", default="")
    pt.add_argument("--out-json", required=True)
    pt.add_argument("--device", default="auto")

    pm = sub.add_parser("melody")
    pm.add_argument("--wav", required=True)
    pm.add_argument("--work-dir", required=True)
    pm.add_argument("--start", type=float, required=True)
    pm.add_argument("--end", type=float, required=True)
    pm.add_argument("--mode", required=True, choices=list(VALID_MELODY_MODES))
    pm.add_argument("--transpose", type=float, default=0.0)
    pm.add_argument("--notes-json", default="")
    pm.add_argument("--f0-path", default="")
    pm.add_argument("--out-wav", default="")
    pm.add_argument("--out-json", required=True)
    pm.add_argument("--dry-run", action="store_true")
    pm.add_argument("--device", default="auto")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "extract":
        return cmd_extract(args)
    if args.cmd == "detect":
        return cmd_detect(args)
    if args.cmd == "fix":
        return cmd_fix(args)
    if args.cmd == "technique":
        return cmd_technique(args)
    if args.cmd == "melody":
        return cmd_melody(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
