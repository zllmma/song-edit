"""Stage 1 原生音符/技巧预测分析、节奏上下文构造与 extract 子命令。"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

from .audio_io import (
    HOP_SEC,
    HOP_SIZE,
    SAMPLE_RATE,
    _ensure_beautify_path,
    _extract_f0_rmvpe,
    _finite_or_none,
    _hz_to_midi,
    _load_msqp,
    _notes_from_f0_fallback,
    _resolve_device,
    log,
)


def _try_technique_predictions(wav_path: Path, work_dir: Path, device: str) -> Optional[Dict[str, Any]]:
    cache_file = work_dir / "techniques" / "song_prediction_cache.json"
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("status") == "ok":
                return cached
        except (OSError, ValueError, TypeError) as exc:
            log(f"technique_predictions cache read ignored ({cache_file}): {exc}")
    try:
        import technique_predictions as tp

        pred = tp.predict_song(wav_path, work_dir / "techniques", device=device)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(pred, ensure_ascii=False), encoding="utf-8")
        return pred
    except Exception as exc:
        log(f"technique_predictions skipped: {exc}")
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
        log(f"pitch_note_detection failed: {exc}")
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


def cmd_extract(args: argparse.Namespace) -> int:
    beautify_root = _ensure_beautify_path()
    device = _resolve_device(args.device)
    wav_path = Path(args.wav).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    info = sf.info(str(wav_path))
    duration = float(info.frames) / float(info.samplerate) if info.samplerate else 0.0

    log(f"extract RMVPE F0 on {device}")
    f0 = _extract_f0_rmvpe(wav_path, beautify_root, device)
    f0_path = work_dir / "f0_orig.npy"
    np.save(f0_path, f0.astype(np.float32))

    log("run native pitch_note_detection + technique_predictions")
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
