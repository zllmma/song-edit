"""歌声局部修复子命令（原生 F0 / 音质波形 / WSOLA 节奏，严格按勾选区段拼回）。"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import soundfile as sf

from .audio_io import (
    HOP_SEC,
    SAMPLE_RATE,
    _cosine_window,
    _ensure_beautify_path,
    _load_engine,
    _load_mono_44k,
    _load_msqp,
    _resolve_device,
    _splice_audio_intervals,
    _synthesize_f0_regions,
    log,
)
from .stage1 import (
    _build_native_item,
    _build_rhythm_context,
    _rhythm_args_namespace,
    _run_stage1_native,
)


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


def _apply_f0_fixes(
    f0_issues: Sequence[Dict[str, Any]],
    f0_orig: np.ndarray,
    f0_fixed: np.ndarray,
    res: Optional[Any],
    item: Optional[Dict[str, Any]],
    wf_feat: Optional[Dict[str, np.ndarray]],
    msqp: Any,
    engine: Any,
) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """应用 F0 级原生修复（Pitch Center / Pitch Drift / Glissando / Vibrato）。"""
    f0_regions: List[Tuple[float, float]] = []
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
        except Exception as exc:
            log(f"native pitch fix failed: {exc}")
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
        except Exception as exc:
            log(f"native glissando fix failed: {exc}")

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
        except Exception as exc:
            log(f"native vibrato fix failed: {exc}")
    return f0_fixed, f0_regions


def _apply_mel_fixes(
    mel_issues: Sequence[Dict[str, Any]],
    fixed_audio: np.ndarray,
    sr: int,
    f0_fixed: np.ndarray,
    item: Optional[Dict[str, Any]],
    engine: Any,
) -> Tuple[np.ndarray, List[Tuple[float, float]]]:
    """应用音质/波形修饰（气口 / 齿音 / 起音能量，严格仅拼回选中区段）。"""
    mel_regions: List[Tuple[float, float]] = []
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
                log(f"native breath fix fallback: {exc}")
        if not applied_native:
            for iss in breath_sel:
                _apply_timbre_issue_fallback(fixed_audio, sr, iss)
        mel_regions.extend((float(iss["start"]), float(iss["end"])) for iss in breath_sel)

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
                log(f"native sibilance_a fix fallback: {exc}")
        if not applied_native:
            for iss in sib_a_sel:
                _apply_timbre_issue_fallback(fixed_audio, sr, iss)
        mel_regions.extend((float(iss["start"]), float(iss["end"])) for iss in sib_a_sel)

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
                log(f"native note_sibilance fix fallback: {exc}")
        if not applied_native:
            for iss in sib_n_sel:
                _apply_timbre_issue_fallback(fixed_audio, sr, iss)
        mel_regions.extend((float(iss["start"]), float(iss["end"])) for iss in sib_n_sel)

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
                log(f"native onset fix fallback: {exc}")
        if not applied_native:
            for iss in onset_sel:
                _apply_timbre_issue_fallback(fixed_audio, sr, iss)
        mel_regions.extend((float(iss["start"]), float(iss["end"])) for iss in onset_sel)
    return fixed_audio, mel_regions


def _apply_rhythm_fixes(
    rhythm_issues: Sequence[Dict[str, Any]],
    fixed_audio: np.ndarray,
    f0_fixed: np.ndarray,
    sentences: Sequence[Dict[str, Any]],
    sr: int,
    duration: float,
    bpm_used: float,
    item: Optional[Dict[str, Any]],
    msqp: Any,
    wav_path: Path,
    f0_path: Path,
) -> Tuple[np.ndarray, np.ndarray, Optional[List[Dict[str, Any]]], List[Tuple[float, float]]]:
    """应用节奏修复（实测拍点锚点或 IOI 边界约束 + WSOLA 局部重采样）。"""
    rhythm_regions: List[Tuple[float, float]] = []
    sentences_fixed: Optional[List[Dict[str, Any]]] = None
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
            log(f"native rhythm bounds fallback: {exc}")

    if len(src_bounds) < 3:
        src_bounds, dst_bounds = _build_rhythm_anchors_from_issues(rhythm_issues, duration)

    if not measured or has_tempo:
        for iss in rhythm_issues:
            rhythm_regions.append((float(iss["start"]), float(iss["end"])))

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
            rhythm_regions.extend((src_bounds[i], src_bounds[j]) for i, j in spans)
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
    return fixed_audio, f0_fixed, sentences_fixed, rhythm_regions


def cmd_fix(args: argparse.Namespace) -> int:
    _ensure_beautify_path()
    wav_path = Path(args.wav).resolve()
    work_dir = Path(args.work_dir).resolve()
    issues = json.loads(Path(args.issues_json).read_text(encoding="utf-8"))
    sentences = json.loads(Path(args.sentences_json).read_text(encoding="utf-8"))

    active = [iss for iss in issues if iss.get("fixed")]
    beat_only = bool(active) and all(
        (x.get("meta") or {}).get("rhythm_source") == "beat_this_dbn" for x in active
    )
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
            json.dumps(
                {
                    "audio_fixed": str(out_wav),
                    "f0_fixed": str(out_f0),
                    "regions": [],
                    "sentences_fixed": None,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return 0

    device = "cpu"
    msqp: Any = None
    engine: Any = None
    res: Any = None
    wf_feat: Optional[Dict[str, np.ndarray]] = None
    bpm_used = 120.0
    item: Optional[Dict[str, Any]] = None
    if not beat_only:
        device = _resolve_device(args.device)
        msqp = _load_msqp()
        engine = _load_engine(device)
        res, wf_feat, tech_pred, textgrid_path = _run_stage1_native(
            wav_path, f0_orig, duration, work_dir, device
        )

        detect_cache_path = work_dir / "detect_cache.json"
        if detect_cache_path.is_file():
            try:
                bpm_used = float(
                    json.loads(detect_cache_path.read_text(encoding="utf-8")).get("bpm") or 120.0
                )
            except (OSError, ValueError, TypeError) as exc:
                log(f"detect_cache read ignored ({detect_cache_path}): {exc}")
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

    f0_issues = [iss for iss in active if iss.get("layer") == "f0"]
    if f0_issues:
        f0_fixed, f0_regions = _apply_f0_fixes(
            f0_issues, f0_orig, f0_fixed, res, item, wf_feat, msqp, engine
        )
        all_regions.extend(f0_regions)

    fixed_audio = audio.copy()
    if f0_regions:
        log(f"synthesize {len(f0_regions)} F0 regions on {device}")
        fixed_audio = _synthesize_f0_regions(fixed_audio, f0_fixed, f0_regions, device)

    mel_issues = [iss for iss in active if iss.get("layer") == "mel"]
    if mel_issues:
        fixed_audio, mel_regions = _apply_mel_fixes(
            mel_issues, fixed_audio, sr, f0_fixed, item, engine
        )
        all_regions.extend(mel_regions)

    rhythm_issues = [
        iss for iss in active if iss.get("layer") == "time" or iss.get("category") == "rhythm"
    ]
    sentences_fixed = None
    if rhythm_issues:
        fixed_audio, f0_fixed, sentences_fixed, rhythm_regions = _apply_rhythm_fixes(
            rhythm_issues,
            fixed_audio,
            f0_fixed,
            sentences,
            sr,
            duration,
            bpm_used,
            item,
            msqp,
            wav_path,
            f0_path,
        )
        all_regions.extend(rhythm_regions)

    out_wav = work_dir / "audio_fixed.wav"
    out_f0 = work_dir / "f0_fixed.npy"
    sf.write(
        str(out_wav),
        np.clip(fixed_audio, -1.0, 1.0).astype(np.float32),
        sr,
        subtype="PCM_24" if beat_only else "PCM_16",
    )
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


__all__ = [
    "_apply_timbre_issue_fallback",
    "_beat_anchors",
    "_build_rhythm_anchors_from_issues",
    "_synthesize_f0_regions",
    "cmd_fix",
]
