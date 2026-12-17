"""歌声问题自动检测子命令（音高 / 滑音颤音 / 气口齿音起音 / 节奏）。"""
from __future__ import annotations

import argparse
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .audio_io import (
    HOP_SEC,
    _ensure_beautify_path,
    _estimate_bpm,
    _extract_f0_rmvpe,
    _fmt_time,
    _load_engine,
    _load_mono_44k,
    _load_msqp,
    _resolve_device,
    _sentence_index_for,
    _word_label_for,
    beat_targets,
    load_beats,
    log,
)
from .stage1 import (
    _build_native_item,
    _build_rhythm_context,
    _rhythm_args_namespace,
    _run_stage1_native,
    _ui_notes_from_stage1,
)

AddIssueFn = Callable[..., None]


def _detect_pitch_issues(
    f0: np.ndarray,
    res: Optional[Any],
    msqp: Any,
    add_issue: AddIssueFn,
    detector_stats: Dict[str, Any],
) -> np.ndarray:
    """原生音高中心 & 长音音高漂移检测，返回调整后的控制 F0 曲线。"""
    adjusted_f0 = f0.copy()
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
            log(f"native pitch detect failed: {exc}")
            traceback.print_exc(file=sys.stderr)
    return adjusted_f0


def _detect_glissando_and_vibrato(
    item: Optional[Dict[str, Any]],
    f0: np.ndarray,
    adjusted_f0: np.ndarray,
    wf_feat: Optional[Dict[str, np.ndarray]],
    msqp: Any,
    engine: Any,
    add_issue: AddIssueFn,
    detector_stats: Dict[str, Any],
) -> None:
    """原生滑音平滑度门控 & 颤音规则度/长音尾音检测。"""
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
            log(f"native glissando detect failed: {exc}")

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
            log(f"native vibrato detect failed: {exc}")


def _detect_timbre_issues(
    item: Optional[Dict[str, Any]],
    tech_pred: Optional[Dict[str, Any]],
    audio_2d: np.ndarray,
    sr: int,
    f0: np.ndarray,
    engine: Any,
    add_issue: AddIssueFn,
    detector_stats: Dict[str, Any],
) -> None:
    """原生音质/波形问题检测（气口 / 齿音 / 起音能量）。"""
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
            log(f"native breath detect failed: {exc}")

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
            log(f"native sibilance detect failed: {exc}")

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
            log(f"native onset detect failed: {exc}")


def _detect_rhythm_issues(
    item: Optional[Dict[str, Any]],
    sentences: Sequence[Dict[str, Any]],
    work_dir: Path,
    wav_path: Path,
    f0_path: Path,
    sr: int,
    duration: float,
    bpm_used: float,
    bpm_given: Optional[float],
    msqp: Any,
    add_issue: AddIssueFn,
    detector_stats: Dict[str, Any],
) -> float:
    """原生节奏检测（Beat This! 网格 / IOI 量化 + 重复乐句整体快慢）。"""
    if item is not None and item.get("notes"):
        try:
            beats = load_beats(work_dir, duration)
            note_rows = item["notes"]
            if beats is not None:
                if bpm_given is None:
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
                if bpm_given is None and 0.06 <= grid_step <= 0.35:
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
            log(f"native rhythm note detect failed: {exc}")
            traceback.print_exc(file=sys.stderr)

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
            log(f"native phrase tempo detect failed: {exc}")
    return bpm_used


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

    log("detect: Stage 1 note & technique analysis")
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
    if res is not None:
        item = _build_native_item(
            wav_path=wav_path,
            res=res,
            tech_pred=tech_pred,
            textgrid_path=textgrid_path,
            bpm=bpm_used,
            msqp=msqp,
        )

    adjusted_f0 = _detect_pitch_issues(f0, res, msqp, add_issue, detector_stats)
    _detect_glissando_and_vibrato(item, f0, adjusted_f0, wf_feat, msqp, engine, add_issue, detector_stats)
    _detect_timbre_issues(item, tech_pred, audio_2d, sr, f0, engine, add_issue, detector_stats)
    bpm_used = _detect_rhythm_issues(
        item,
        sentences,
        work_dir,
        wav_path,
        f0_path,
        sr,
        duration,
        bpm_used,
        args.bpm,
        msqp,
        add_issue,
        detector_stats,
    )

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
