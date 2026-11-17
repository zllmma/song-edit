"""命令行入口。

    song-edit edit  --vocals 人声.wav --start 12.4 --end 18.9 \
                    --ref-text "原词一|原词二" --gen-text "新词一|新词二"

    song-edit check          # 环境/权重自检
    song-edit interval       # 只做区间校验，不生成
"""
from __future__ import annotations

import argparse
import json
import math
import logging
import sys
from pathlib import Path

from . import audio
from .constants import MAX_INTERVAL_S, MIN_INTERVAL_S
from .pipeline import EditError, default_workdir, edit_melody, edit_vocals
from . import mix as mix_mod
from .melody import MelodyError, MelodyPlan
from . import separate as sep_mod
from .validate import IntervalError, validate_interval
from .yingmusic import SynthError, check_ready as ying_check_ready, validate_text_pair

log = logging.getLogger("song_edit")


def _init_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )


# --------------------------------------------------------------------------
def cmd_check(args: argparse.Namespace) -> int:
    groups = [("改词重唱", ying_check_ready()), ("音轨分离", sep_mod.check_ready())]
    bad = 0
    for title, problems in groups:
        if problems:
            bad += len(problems)
            print(f"{title}：未就绪")
            for p in problems:
                print(f"  ✖ {p}")
        else:
            print(f"{title}：✅ 就绪")
    return 1 if bad else 0


def cmd_separate(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    if args.dry_run:
        print("（dry-run，不会真正分离）")
        print(f"  输入   {args.input}")
        print(f"  输出   {out_dir}")
        print(f"  GPU    {args.gpu if args.gpu is not None else '默认'}")
        print(f"  命令   {' '.join(sep_mod.build_command(Path(args.input), out_dir, device=args.device))}")
        return 0
    try:
        result = sep_mod.separate_tracks(
            args.input, out_dir, gpu=args.gpu, device=args.device, subtype=args.subtype
        )
    except sep_mod.SeparateError as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.receipt, ensure_ascii=False, indent=2))
        return 0
    print(f"✅ 分离完成：{out_dir}")
    print(f"   人声   {result.vocals}")
    print(f"   伴奏   {result.accompaniment}")
    print(f"   参数   {result.sr}Hz {result.channels}ch {result.duration_s:.2f}s")
    if result.gain_applied != 1.0:
        print(f"   ⚠️  峰值过载，两轨同降 {20 * math.log10(result.gain_applied):+.2f} dB")
    print(f"   耗时   {result.elapsed_s:.1f}s")
    return 0


def cmd_mix(args: argparse.Namespace) -> int:
    try:
        result = mix_mod.mix_back(
            args.mix,
            args.vocals_original,
            args.vocals_edited,
            args.out,
            accompaniment_path=args.accompaniment,
            mode=args.mode,
            scale=args.scale,
            vocal_gain_db=args.vocal_gain,
            accompaniment_gain_db=args.accomp_gain,
            ceiling_db=args.ceiling,
        )
    except mix_mod.MixError as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    print(f"✅ 混音完成：{args.out}")
    print(f"   模式     {result.mode}   尺度 s={result.scale}")
    print(f"   时长     {result.stats['duration_s']}s")
    print(f"   峰值     {result.peak_before_dbfs:+.2f} → {result.peak_after_dbfs:+.2f} dBFS"
          f"（降 {abs(result.output_gain_db):.2f} dB）")
    print(f"   人声变化 {result.stats['delta_rms_db']:+.1f} dB RMS")
    return 0


def _build_melody_plan(args: argparse.Namespace) -> MelodyPlan:
    chosen = [k for k in ("transpose", "scale", "invert", "retrograde", "notes")
              if getattr(args, k) not in (None, False)]
    if getattr(args, "notes_file", None):
        chosen.append("notes")
    if len(chosen) != 1:
        raise MelodyError(
            f"必须且只能指定一个旋律操作，收到：{chosen or '无'}"
        )
    kind = chosen[0]
    if kind == "transpose":
        return MelodyPlan.transpose(args.transpose)
    if kind == "scale":
        return MelodyPlan.scale(args.scale)
    if kind == "invert":
        return MelodyPlan.invert()
    if kind == "retrograde":
        return MelodyPlan.retrograde()
    raw = args.notes
    if raw is None and getattr(args, "notes_file", None):
        path = Path(args.notes_file)
        if not path.is_file():
            raise MelodyError(f"找不到音符文件：{path}")
        raw = " ".join(
            line.split("#")[0] for line in path.read_text(encoding="utf-8").splitlines()
        )
    tokens = str(raw).replace(",", " ").split()
    try:
        return MelodyPlan.notes([int(t) for t in tokens])
    except ValueError as exc:
        raise MelodyError(f"--notes 必须是空格分隔的整数 MIDI 音高：{exc}") from exc


def cmd_melody(args: argparse.Namespace) -> int:
    from .backends import soulx_svs

    problems = soulx_svs.check_ready()
    if problems:
        print("SVS 环境未就绪：", file=sys.stderr)
        for p in problems:
            print(f"  ✖ {p}", file=sys.stderr)
        return 1

    try:
        plan = _build_melody_plan(args)
        result = edit_melody(
            args.vocals, args.start, args.end, plan,
            out_path=args.out, workdir=args.workdir, gpu=args.gpu,
            prompt_wav=args.prompt_wav, control=args.control,
            fp16=not args.no_fp16, max_stretch=args.max_stretch,
            max_jump=args.max_jump,
            dry_run=args.dry_run, force_reprocess=args.force_reprocess,
        )
    except (EditError, MelodyError, IntervalError) as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.manifest, ensure_ascii=False, indent=2))
        return 0

    m = result.manifest
    st = m["stats"]
    print(f"旋律操作：{m['plan']}")
    if "n_slots" in m:
        print(f"音节 {m['n_syllables']} 个 | 音符槽 {m['n_slots']} 个"
              f"（{m['melisma_syllables']} 个音节带转音）")
    print(f"原音域 {st['orig_range']} → 新音域 {st['new_range']}")
    print(f"中位音高 {st['orig_median']:.1f} → {st['new_median']:.1f}"
          f"（{st['delta_median']:+.1f} 半音）")

    for w in m.get("warnings", []):
        print(f"   ⚠️  {w}")

    if result.dry_run:
        print("\n（dry-run，未合成）逐音节音高：")
        for row in m["syllables"][:40]:
            print(f"  {row['i']:>3} {row['text']:^3} {row['orig']:>3} → {row['new']:>3}", end="")
            if (row["i"] + 1) % 4 == 0:
                print()
        print(f"\n工作区：{result.workdir}")
        return 0

    print(f"\n✅ 完成：{m['output']['path']}")
    print(f"   拉伸比 {m['splice']['stretch_ratio']:.4f} | 耗时 {m['timings_s']}")
    for w in result.warnings:
        print(f"   ⚠️  {w}")
    return 0


def cmd_interval(args: argparse.Namespace) -> int:
    dur = audio.probe_duration(args.vocals)
    print(f"音频：{args.vocals}  时长 {dur:.2f}s")
    try:
        start, end = validate_interval(args.start, args.end, audio_duration=dur)
    except IntervalError as exc:
        print(f"✖ {exc}")
        return 1
    print(f"✅ 区间合法：{start:.2f} – {end:.2f}s（{end - start:.2f}s）")
    return 0


def cmd_edit(args: argparse.Namespace) -> int:
    if args.dry_run:
        dur = audio.probe_duration(args.vocals)
        try:
            validate_text_pair(args.ref_text, args.gen_text)
            start, end = validate_interval(args.start, args.end, audio_duration=dur)
        except (IntervalError, ValueError) as exc:
            print(f"✖ {exc}")
            return 1
        wd = args.workdir or default_workdir(Path(args.vocals), start, end, args.seed)
        print("（dry-run，不会真正生成）")
        print(f"  输入   {args.vocals}  {dur:.2f}s")
        print(f"  区间   {start:.2f} – {end:.2f}s（{end - start:.2f}s）")
        print(f"  原词   {args.ref_text}")
        print(f"  新词   {args.gen_text}")
        print(f"  工作区 {wd}")
        print(f"  GPU    {args.gpu if args.gpu is not None else '默认'}")
        return 0

    try:
        result = edit_vocals(
            args.vocals,
            args.start,
            args.end,
            args.ref_text,
            args.gen_text,
            out_path=args.out,
            workdir=args.workdir,
            gpu=args.gpu,
            seed=args.seed,
            nfe_step=args.nfe_step,
            cfg_strength=args.cfg,
            t_shift=args.t_shift,
            max_stretch=args.max_stretch,
        )
    except (EditError, SynthError, IntervalError, ValueError) as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.manifest, ensure_ascii=False, indent=2))
        return 0

    m = result.manifest
    print(f"✅ 完成：{m['output']['path']}")
    print(f"   区间     {m['interval'][0]:.2f} – {m['interval'][1]:.2f}s")
    print(f"   拉伸比   {m['splice']['stretch_ratio']:.4f}")
    print(f"   时长     {m['output']['duration_s']:.3f}s（原始 {m['input']['duration_s']:.3f}s）")
    print(f"   耗时     {m['timings_s']}")
    for w in result.warnings:
        print(f"   ⚠️  {w}")
    return 0


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="song-edit",
        description="把一段纯人声里的指定区间改词重唱。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("edit", help="改词重唱指定区间")
    p.add_argument("--vocals", required=True, help="纯人声文件")
    p.add_argument("--start", type=float, required=True, help="区间起点（秒）")
    p.add_argument("--end", type=float, required=True, help="区间终点（秒）")
    p.add_argument("--ref-text", required=True, help="该区间实际唱的原词，句子用 | 分隔")
    p.add_argument("--gen-text", required=True, help="替换后的词，句子数与原词一致")
    p.add_argument("--out", default=None, help="输出路径（默认写到工作区）")
    p.add_argument("--workdir", default=None, help="中间产物目录")
    p.add_argument("--gpu", type=int, default=None, help="绑定 GPU 编号")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nfe-step", type=int, default=32)
    p.add_argument("--cfg", type=float, default=3.0)
    p.add_argument("--t-shift", type=float, default=0.5)
    p.add_argument("--max-stretch", type=float, default=0.15,
                   help="允许的时长偏差，超过直接报错（默认 0.15 = ±15%%）")
    p.add_argument("--dry-run", action="store_true", help="只校验，不生成")
    p.add_argument("--json", action="store_true", help="输出完整 manifest")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_edit)

    p = sub.add_parser("check", help="检查改词 / 改旋律 / 分离三块的环境与权重")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("separate", help="把混音拆成人声 + 伴奏")
    p.add_argument("--input", required=True, help="混音文件")
    p.add_argument("--out-dir", required=True, help="输出目录")
    p.add_argument("--gpu", type=int, default=None, help="绑定 GPU 编号")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu", "auto"])
    p.add_argument("--subtype", default="PCM_24", help="输出 wav 位深")
    p.add_argument("--dry-run", action="store_true", help="只打印命令")
    p.add_argument("--json", action="store_true", help="输出完整收据")
    p.set_defaults(func=cmd_separate)

    p = sub.add_parser("melody", help="改旋律（歌词不动，走 SoulX-SVS）")
    p.add_argument("--vocals", required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--transpose", type=int, help="整体移调半音数")
    g.add_argument("--scale", choices=["major", "minor", "pentatonic", "chromatic"])
    g.add_argument("--invert", action="store_true", help="轮廓反转")
    g.add_argument("--retrograde", action="store_true", help="音高序列倒序（节奏不动）")
    g.add_argument("--notes", type=str,
                   help="MIDI 音高，空格分隔。数量 = 音符槽数（可写转音）或音节数")
    g.add_argument("--notes-file", type=str,
                   help="从文件读音高（空格/换行/逗号分隔，# 开头为注释）")
    p.add_argument("--prompt-wav", default=None,
                   help="音色参考。默认自动从同一人声里挑一段不与区间重叠的（约 20s 外）")
    p.add_argument("--control", choices=["score", "melody"], default="score")
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--workdir", default=None)
    p.add_argument("--max-stretch", type=float, default=0.05)
    p.add_argument("--max-jump", type=int, default=7,
                   help="单个音符槽跳变超过该半音数时告警（默认 7）")
    p.add_argument("--no-fp16", action="store_true")
    p.add_argument("--force-reprocess", action="store_true", help="忽略缓存的谱")
    p.add_argument("--dry-run", action="store_true", help="只算音高，不合成")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_melody)

    p = sub.add_parser("mix", help="把编辑后的人声混回原曲")
    p.add_argument("--mix", required=True, help="原始混音")
    p.add_argument("--vocals-original", required=True, help="原始人声轨")
    p.add_argument("--vocals-edited", required=True, help="编辑后的人声轨")
    p.add_argument("--out", required=True, help="输出路径")
    p.add_argument("--accompaniment", default=None, help="伴奏轨（用于自动估尺度）")
    p.add_argument("--mode", choices=["delta", "stems"], default="delta")
    p.add_argument("--scale", type=float, default=None, help="手动指定尺度，覆盖自动估计")
    p.add_argument("--vocal-gain", type=float, default=0.0, help="stems 模式下的人声增益 dB")
    p.add_argument("--accomp-gain", type=float, default=0.0, help="stems 模式下的伴奏增益 dB")
    p.add_argument("--ceiling", type=float, default=-0.1, help="输出峰值上限 dBFS")
    p.set_defaults(func=cmd_mix)

    p = sub.add_parser("interval", help="只校验区间时长")
    p.add_argument("--vocals", required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--end", type=float, required=True)
    p.set_defaults(func=cmd_interval)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _init_logging(getattr(args, "verbose", False))
    try:
        return args.func(args)
    except KeyboardInterrupt:
        print("已中断", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
