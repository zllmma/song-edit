#!/usr/bin/env python3
"""歌声美化子进程 Worker（运行在 stars 环境中，隔离 PyTorch / CUDA 依赖）。

通过原生调用 libs/huawei_beautify_project 各算法模块，提供五个子命令：
  - extract:   RMVPE F0 提取 + pitch_note_detection 音符/过渡/滑音/颤音检测
  - detect:    调用原生检测器完成音高 / 技巧 / 音质 / 节奏四类问题检测
  - fix:       严格按用户勾选的 issues 子集，调用原生修复器局部修复并拼回
  - technique: 对用户选区施加歌唱技巧（颤音 / 滑音 / 稳音 / 起音 / 气口 / 齿音）
  - melody:    基于 NSF-HiFiGAN 的快速局部 F0 改旋律（移调 / 镜像 / 倒影 / 音符重映射）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

if __package__:
    from .beautify_parts import (
        F0_CEIL,
        F0_FLOOR,
        HOP_SEC,
        HOP_SIZE,
        SAMPLE_RATE,
        VALID_MELODY_MODES,
        VALID_TECHNIQUES,
        _ENGINE_CACHE,
        _MSQP_CACHE,
        _apply_f0_melody,
        _apply_f0_technique,
        _apply_timbre_issue_fallback,
        _apply_waveform_technique,
        _beat_anchors,
        _build_native_item,
        _build_rhythm_anchors_from_issues,
        _build_rhythm_context,
        _cosine_window,
        _ensure_beautify_path,
        _estimate_bpm,
        _extract_f0_rmvpe,
        _extract_local_f0_rmvpe,
        _find_voiced_runs,
        _finite_or_none,
        _fmt_time,
        _hz_to_midi,
        _load_engine,
        _load_mono_44k,
        _load_msqp,
        _load_or_extract_f0,
        _notes_from_f0_fallback,
        _resolve_device,
        _rhythm_args_namespace,
        _run_stage1_native,
        _sentence_index_for,
        _splice_audio_intervals,
        _synthesize_f0_regions,
        _try_technique_predictions,
        _ui_notes_from_stage1,
        _word_label_for,
        beat_targets,
        cmd_detect,
        cmd_extract,
        cmd_fix,
        cmd_melody,
        cmd_technique,
        load_beats,
    )
else:
    # 直接执行或由 importlib 按文件加载时均从同一 Worker 目录解析。
    _workers_dir = str(Path(__file__).resolve().parent)
    _added = _workers_dir not in sys.path
    if _added:
        sys.path.insert(0, _workers_dir)
    try:
        from beautify_parts import (
            F0_CEIL,
            F0_FLOOR,
            HOP_SEC,
            HOP_SIZE,
            SAMPLE_RATE,
            VALID_MELODY_MODES,
            VALID_TECHNIQUES,
            _ENGINE_CACHE,
            _MSQP_CACHE,
            _apply_f0_melody,
            _apply_f0_technique,
            _apply_timbre_issue_fallback,
            _apply_waveform_technique,
            _beat_anchors,
            _build_native_item,
            _build_rhythm_anchors_from_issues,
            _build_rhythm_context,
            _cosine_window,
            _ensure_beautify_path,
            _estimate_bpm,
            _extract_f0_rmvpe,
            _extract_local_f0_rmvpe,
            _find_voiced_runs,
            _finite_or_none,
            _fmt_time,
            _hz_to_midi,
            _load_engine,
            _load_mono_44k,
            _load_msqp,
            _load_or_extract_f0,
            _notes_from_f0_fallback,
            _resolve_device,
            _rhythm_args_namespace,
            _run_stage1_native,
            _sentence_index_for,
            _splice_audio_intervals,
            _synthesize_f0_regions,
            _try_technique_predictions,
            _ui_notes_from_stage1,
            _word_label_for,
            beat_targets,
            cmd_detect,
            cmd_extract,
            cmd_fix,
            cmd_melody,
            cmd_technique,
            load_beats,
        )
    finally:
        if _added and sys.path and sys.path[0] == _workers_dir:
            sys.path.pop(0)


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


__all__ = [
    "F0_CEIL",
    "F0_FLOOR",
    "HOP_SEC",
    "HOP_SIZE",
    "SAMPLE_RATE",
    "VALID_MELODY_MODES",
    "VALID_TECHNIQUES",
    "_ENGINE_CACHE",
    "_MSQP_CACHE",
    "_apply_f0_melody",
    "_apply_f0_technique",
    "_apply_timbre_issue_fallback",
    "_apply_waveform_technique",
    "_beat_anchors",
    "_build_native_item",
    "_build_rhythm_anchors_from_issues",
    "_build_rhythm_context",
    "_cosine_window",
    "_ensure_beautify_path",
    "_estimate_bpm",
    "_extract_f0_rmvpe",
    "_extract_local_f0_rmvpe",
    "_find_voiced_runs",
    "_finite_or_none",
    "_fmt_time",
    "_hz_to_midi",
    "_load_engine",
    "_load_mono_44k",
    "_load_msqp",
    "_load_or_extract_f0",
    "_notes_from_f0_fallback",
    "_resolve_device",
    "_rhythm_args_namespace",
    "_run_stage1_native",
    "_sentence_index_for",
    "_splice_audio_intervals",
    "_synthesize_f0_regions",
    "_try_technique_predictions",
    "_ui_notes_from_stage1",
    "_word_label_for",
    "beat_targets",
    "build_parser",
    "cmd_detect",
    "cmd_extract",
    "cmd_fix",
    "cmd_melody",
    "cmd_technique",
    "load_beats",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
