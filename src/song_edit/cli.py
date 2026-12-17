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

from . import audio, workspace
from .constants import MAX_INTERVAL_S, MIN_INTERVAL_S
from .pipeline import EditError, edit_melody, edit_vocals
from . import mix as mix_mod
from .melody import MelodyError, MelodyPlan
from . import separate as sep_mod
from .validate import IntervalError, validate_interval
from .yingmusic import SynthError, check_ready as ying_check_ready, validate_text_pair

try:
    from importlib.metadata import version as _pkg_version

    __version__ = _pkg_version("song-edit")
except Exception:                                            # noqa: BLE001
    __version__ = "0.0.0+unknown"

log = logging.getLogger("song_edit")


def _init_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        stream=sys.stderr,
    )


# --------------------------------------------------------------------------
def cmd_check(args: argparse.Namespace) -> int:
    from .backends import soulx_svs

    from . import asr
    from .agent import describe as agent_describe

    groups = [
        ("改词重唱", ying_check_ready()),
        ("改旋律", soulx_svs.check_ready()),
        ("音轨分离", sep_mod.check_ready()),
        ("唱词识别", asr.check_ready()),
    ]
    bad = 0
    for title, problems in groups:
        if problems:
            bad += len(problems)
            print(f"{title}：未就绪")
            for p in problems:
                print(f"  ✖ {p}")
        else:
            print(f"{title}：✅ 就绪")

    if not asr.has_punctuation_model():
        print("  ⚠ 标点模型 FireRedPunc 未安装：识别结果不会有标点，会整段一行")

    # AI 助手是可选的：缺 key 只影响指令框，前面四项照样能用
    agent = agent_describe()
    if agent["available"]:
        print(f"AI 助手：✅ {agent['model']}（key {agent['key_hint']}）")
    else:
        print(f"AI 助手：未配置 {agent['env_var']}，界面的指令框会灰掉（不影响上面四项）")
    return 1 if bad else 0


def _separate_out_dir(args: argparse.Namespace) -> Path:
    """没指定输出目录时，落到 outputs/<歌名>/stems/。"""
    if args.out_dir:
        return Path(args.out_dir)
    source = Path(args.input)
    return workspace.title_dir(workspace.title_for(source)) / "stems"


def cmd_separate(args: argparse.Namespace) -> int:
    out_dir = _separate_out_dir(args)
    if args.dry_run:
        print("（dry-run，不会真正分离）")
        print(f"  输入   {args.input}")
        print(f"  输出   {out_dir}")
        print(f"  GPU    {args.gpu if args.gpu is not None else '默认'}")
        print(f"  命令   {' '.join(sep_mod.build_command(Path(args.input), out_dir, device=args.device))}")
        return 0
    if not args.out_dir:
        workspace.ensure_title(
            workspace.title_for(Path(args.input)), source=args.input,
        )

    try:
        result = sep_mod.separate_tracks(
            args.input, out_dir, gpu=args.gpu, device=args.device, subtype=args.subtype
        )
    except sep_mod.SeparateError as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    # 分离也记一条索引：GUI 的列表要能列出「这首歌分离过」
    try:
        title = workspace.detect_title(result.vocals) or workspace.title_for(Path(args.input))
        workspace.append_index({
            "run": workspace.new_run_id("separate", None, {"input": str(Path(args.input).resolve())}),
            "title": title,
            "kind": "separate",
            "out": str(result.vocals.resolve().relative_to(workspace.OUTPUTS.resolve())),
            "stems": {
                "vocals": str(result.vocals.resolve()),
                "accompaniment": str(result.accompaniment.resolve()),
            },
            "duration_s": result.duration_s,
        })
    except (ValueError, OSError):
        pass   # 用户自己指定的 out-dir 在 outputs 外时不索引

    if args.json:
        print(json.dumps({
            "vocals": str(result.vocals.resolve()),
            "accompaniment": str(result.accompaniment.resolve()),
            "sample_rate": result.sr,
            "channels": result.channels,
            "duration_s": result.duration_s,
            "gain_applied": result.gain_applied,
            "elapsed_s": result.elapsed_s,
            "receipt": result.receipt,
        }, ensure_ascii=False, indent=2))
        return 0
    print(f"✅ 分离完成：{out_dir}")
    print(f"   人声   {result.vocals}")
    print(f"   伴奏   {result.accompaniment}")
    print(f"   参数   {result.sr}Hz {result.channels}ch {result.duration_s:.2f}s")
    if result.gain_applied != 1.0:
        print(f"   ⚠️  峰值过载，两轨同降 {20 * math.log10(result.gain_applied):+.2f} dB")
    print(f"   耗时   {result.elapsed_s:.1f}s")
    return 0


def _mix_out_path(args: argparse.Namespace) -> Path:
    """没指定输出时就落到 outputs/<歌名>/mixes/<run_id>/final_mix.wav。"""
    if args.out:
        return Path(args.out)
    source = Path(args.vocals_original)
    title = workspace.detect_title(source)
    if title is None:
        title = workspace.title_for(source)
    run_id = workspace.new_run_id("mix", None, {"mode": args.mode})
    return workspace.run_dir(title, "mixes", run_id) / "final_mix.wav"


def cmd_mix(args: argparse.Namespace) -> int:
    out_path = _mix_out_path(args)
    try:
        result = mix_mod.mix_back(
            args.mix,
            args.vocals_original,
            args.vocals_edited,
            out_path,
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

    try:
        title = workspace.detect_title(out_path) or workspace.title_for(Path(args.vocals_original))
        workspace.append_index({
            "run": out_path.parent.name,
            "title": title,
            "kind": "mix",
            "mode": result.mode,
            "out": str(out_path.resolve().relative_to(workspace.OUTPUTS.resolve())),
            "duration_s": result.stats["duration_s"],
            "params": {"mode": args.mode, "scale": result.scale},
        })
    except (ValueError, OSError):
        pass

    if args.json:
        print(json.dumps({
            "version": 1,
            "output": str(out_path.resolve()),
            "mode": result.mode,
            "scale": result.scale,
            "peak_before_dbfs": round(result.peak_before_dbfs, 2),
            "peak_after_dbfs": round(result.peak_after_dbfs, 2),
            "output_gain_db": round(result.output_gain_db, 2),
            "stats": result.stats,
        }, ensure_ascii=False, indent=2))
        return 0

    print(f"✅ 混音完成：{out_path}")
    print(f"   模式     {result.mode}   尺度 s={result.scale}")
    print(f"   时长     {result.stats['duration_s']}s")
    print(f"   峰值     {result.peak_before_dbfs:+.2f} → {result.peak_after_dbfs:+.2f} dBFS"
          f"（降 {abs(result.output_gain_db):.2f} dB）")
    print(f"   人声变化 {result.stats['delta_rms_db']:+.1f} dB RMS")
    return 0


def _build_melody_plan(args: argparse.Namespace) -> MelodyPlan:
    chosen = [k for k in ("transpose", "invert", "retrograde", "notes")
              if getattr(args, k) not in (None, False)]
    if getattr(args, "notes_file", None):
        chosen.append("notes")

    if not chosen:
        # 只跑 --dry-run 时允许不带操作：那就是「把谱面抽出来看看」
        if getattr(args, "dry_run", False):
            return MelodyPlan.identity()
        raise MelodyError(
            "必须指定一个旋律操作：--transpose / --invert / "
            "--retrograde / --notes（只分析谱面就加 --dry-run）"
        )
    if len(chosen) > 1:
        raise MelodyError(f"只能指定一个旋律操作，收到：{chosen}")

    kind = chosen[0]
    if kind == "transpose":
        return MelodyPlan.transpose(args.transpose)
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
    from . import beautify
    from .backends import soulx_svs
    from .pipeline import default_melody_backend

    try:
        plan = _build_melody_plan(args)
    except MelodyError as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    backend = getattr(args, "backend", None) or default_melody_backend(plan.kind)

    need_soulx = backend == "soulx" or (bool(getattr(args, "dry_run", False)) and plan.kind == "identity")
    if need_soulx:
        problems = soulx_svs.check_ready()
        if problems:
            print("SVS 环境未就绪：", file=sys.stderr)
            for p in problems:
                print(f"  ✖ {p}", file=sys.stderr)
            return 1
    else:
        problems = beautify.check_ready()
        if problems:
            print("HiFiGAN（envs/stars）环境未就绪：", file=sys.stderr)
            for p in problems:
                print(f"  ✖ {p}", file=sys.stderr)
            return 1

    try:
        result = edit_melody(
            args.vocals, args.start, args.end, plan,
            out_path=args.out, workdir=args.workdir, gpu=args.gpu,
            prompt_wav=args.prompt_wav, control=args.control,
            fp16=not args.no_fp16, max_stretch=args.max_stretch,
            max_jump=args.max_jump,
            dry_run=args.dry_run, force_reprocess=args.force_reprocess,
            backend=backend,
        )
    except (EditError, MelodyError, IntervalError) as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result.manifest, ensure_ascii=False, indent=2))
        return 0

    m = result.manifest
    st = m["stats"]
    engine_name = (m.get("model") or {}).get("name") or m.get("backend") or "NSF-HiFiGAN"
    print(f"旋律操作：{m['plan']}  [引擎：{engine_name}]")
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
        wd = args.workdir or "自动（outputs/<歌名>/edits/<时间戳>_<区间>_<参数>/）"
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


def cmd_transcribe(args: argparse.Namespace) -> int:
    from . import asr

    if args.timeline or (args.start is None and args.end is None):
        try:
            result = asr.transcribe_timeline(
                args.vocals, gpu=args.gpu, force=args.force,
            )
        except asr.AsrError as exc:
            print(f"✖ {exc}", file=sys.stderr)
            return 1

        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0

        sents = result.get("sentences") or []
        words = result.get("words") or []
        tag = "（命中缓存）" if result.get("cached") else f"（耗时 {result.get('elapsed_s', 0)}s）"
        print(f"✅ 整曲词轴：{len(sents)} 句 / {len(words)} 字 {tag}")
        for s in sents[:10]:
            print(f"  [{s['start']:6.2f} – {s['end']:6.2f}]  {s['text']}")
        if len(sents) > 10:
            print(f"  … 其余 {len(sents) - 10} 句省略（加 --json 查看全部）")
        return 0

    if args.start is None or args.end is None:
        print("✖ 区间识别必须同时指定 --start 和 --end（整曲词轴请去掉两者或加 --timeline）",
              file=sys.stderr)
        return 1

    try:
        result = asr.transcribe_segment(args.vocals, args.start, args.end, gpu=args.gpu)
    except asr.AsrError as exc:
        print(f"✖ {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    lines = asr.lines_of(result)
    print(f"✅ {len(lines)} 句（音频 {result['input_s']}s，耗时 {result['elapsed_s']}s）")
    for i, line in enumerate(lines, 1):
        print(f"  {i}. {line}")
    return 0


def _fmt_size(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{int(n)} B"
        n /= 1024
    return f"{n:.1f} GB"


def cmd_cache(args: argparse.Namespace) -> int:
    if args.prune:
        result = workspace.prune_cache(dry_run=args.dry_run)
        verb = "将删掉" if args.dry_run else "已删掉"
        print(f"{verb} {result['removed']} 个缓存条目，"
              f"释放 {_fmt_size(result['freed_bytes'])}")
        if args.dry_run:
            print("（dry-run，没有真正删除；去掉 --dry-run 才执行）")
        return 0

    stats = workspace.cache_stats()
    print(f"缓存 {stats['entries']} 个条目，共 {_fmt_size(stats['total_bytes'])}")
    print(f"  被引用 {stats['referenced']} 个")
    print(f"  孤儿   {stats['orphans']} 个，{_fmt_size(stats['orphan_bytes'])}")
    if stats["orphans"]:
        print("\n清掉这些孤儿：song-edit cache --prune")
    return 0


def cmd_arrange(args: argparse.Namespace) -> int:
    from . import arrange

    action = args.action
    if action == "beats":
        res = arrange.detect_beats(
            Path(args.audio),
            Path(args.out),
            input_kind=args.input_kind,
            gpu=args.gpu,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else f"OK: {res['bpm']} BPM, {len(res['beats'])} beats, {len(res['downbeats'])} downbeats -> {args.out}")
        return 0
    if action == "harmonize":
        res = arrange.harmonize_chords(
            Path(args.vocal),
            Path(args.beat_grid),
            Path(args.out),
            key=args.key,
            mode=args.mode,
            chord_style=args.chord_style,
            chords_per_bar=args.chords_per_bar,
            gpu=args.gpu,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2) if args.json else f"OK: {len(res['segments'])} chord segments -> {args.out}")
        return 0
    if action == "generate":
        r = arrange.generate_accompaniment_sag(
            Path(args.vocal),
            Path(args.beat_grid),
            Path(args.chords),
            Path(args.out),
            prompt=args.prompt,
            base_accomp_path=Path(args.base_accomp) if args.base_accomp else None,
            start_s=args.start,
            end_s=args.end,
            use_prefix_context=not args.no_prefix,
            snap_to_bars=not args.no_snap,
            steps=args.steps,
            seed=args.seed,
            gpu=args.gpu,
        )
        print(json.dumps(r.receipt, ensure_ascii=False, indent=2) if args.json else f"OK ({r.engine}): {r.start_s}–{r.end_s}s in {r.elapsed_s}s -> {r.output_wav}")
        return 0
    if action == "restyle":
        r = arrange.restyle_accompaniment_sa3(
            Path(args.accomp),
            Path(args.out),
            prompt=args.prompt,
            model=args.model,
            noise_level=args.noise,
            start_s=args.start,
            end_s=args.end,
            beat_grid_path=Path(args.beat_grid) if args.beat_grid else None,
            snap_to_bars=not args.no_snap,
            steps=args.steps,
            seed=args.seed,
            gpu=args.gpu,
        )
        print(json.dumps(r.receipt, ensure_ascii=False, indent=2) if args.json else f"OK ({r.engine}): {r.start_s}–{r.end_s}s in {r.elapsed_s}s -> {r.output_wav}")
        return 0
    raise SystemExit(f"未知 arrange 子动作: {action}")


def cmd_gui(args: argparse.Namespace) -> int:
    try:
        import uvicorn
    except ImportError:
        print('✖ GUI 依赖没装。执行：uv pip install -e ".[gui]"', file=sys.stderr)
        return 1

    from .gui.app import create_app

    app = create_app(
        extra_roots=tuple(args.allow_root or ()),
        max_concurrent=args.jobs,
    )

    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    print(f"→ http://{shown}:{args.port}/", flush=True)
    print(f"  监听 {args.host}:{args.port}  |  工作目录 {Path.cwd()}", flush=True)
    if args.host in ("127.0.0.1", "localhost", "::1"):
        print(f"  远程访问：ssh -L {args.port}:127.0.0.1:{args.port} <这台机器>", flush=True)
    else:
        print("  ⚠️  监听的是非回环地址，而且没有鉴权：能连上这个端口的人"
              "就能读写允许目录里的文件", flush=True)

    if args.open:
        import webbrowser
        webbrowser.open(f"http://{shown}:{args.port}/")

    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """所有 help 文本集中在这里，改文案不用翻各个 cmd_* 函数。"""

    # ---- 顶层 ----
    parser = argparse.ArgumentParser(
        prog="song-edit",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "歌曲编辑：拆轨 → 改词 / 改旋律 → 混回原曲。\n\n"
            "改词走 YingMusic（保旋律），改旋律走 SoulX-SVS（保歌词），\n"
            "分离用 MelBandRoformer，混音默认将编辑后人声与伴奏轨相加（也支持差分模式）。"
        ),
        epilog=(
            "常用流程：\n"
            "  song-edit check\n"
            "  song-edit gui                          # 浏览器里点选操作\n"
            "  song-edit separate --input 歌.wav --out-dir outputs/song --gpu 2\n"
            "  song-edit edit --vocals outputs/song/vocals.wav --start 69.66 --end 83.18 \\\n"
            "      --ref-text \"原词一|原词二\" --gen-text \"新词一|新词二\" --gpu 2\n"
            "  song-edit mix --vocals-original outputs/song/vocals.wav \\\n"
            "      --vocals-edited outputs/song/vocals_edited.wav \\\n"
            "      --accompaniment outputs/song/accompaniment.wav --out 成品.wav\n\n"
            "通用约定：\n"
            "  * 编辑区间长度必须在 2–15 秒之间\n"
            "  * 所有子命令的 --gpu N 指定物理显卡编号；不填则用环境里可见的卡\n"
            "  * 加 --dry-run 只做校验或规划，不真正合成"
        ),
    )
    parser.add_argument("--version", action="version", version=f"song-edit {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="<命令>")

    # ---- edit ----
    p = sub.add_parser(
        "edit",
        help="改词重唱（保旋律，YingMusic）",
        description="把一段人声里指定区间的歌词换掉，旋律和节奏保持原样。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "例子：\n"
            "  song-edit edit --vocals vocals.wav --start 69.66 --end 83.18 \\\n"
            "      --ref-text \"我愿变成童话里 你爱的那个天使|张开双手 变成翅膀守护你\" \\\n"
            "      --gen-text \"我愿变成神话里 你爱的那个精灵|张开双手 变成翅膀陪伴你\"\n\n"
            "说明：\n"
            "  * 原词必须与音频里实际唱的一致；句间用 | 分隔，原词与新词句数相同\n"
            "  * 生成片段与原区间时长偏差超过 --max-stretch 会直接报错\n"
            "  * 输出与输入等长，区间外逐样本不变"
        ),
    )
    p.add_argument("--vocals", required=True, metavar="WAV", help="纯人声文件（wav/mp3/flac）")
    p.add_argument("--start", type=float, required=True, metavar="SEC",
                   help="区间起点（秒），与 --end 的差需在 2–15 秒内")
    p.add_argument("--end", type=float, required=True, metavar="SEC", help="区间终点（秒）")
    p.add_argument("--ref-text", required=True, metavar="TEXT",
                   help="该区间实际唱的原词，句子用 | 分隔")
    p.add_argument("--gen-text", required=True, metavar="TEXT",
                   help="替换后的词，句子数须与 --ref-text 一致")
    p.add_argument("--out", metavar="PATH", help="输出路径（默认写到工作区）")
    p.add_argument("--workdir", metavar="DIR", help="中间产物目录（默认 outputs/<文件名>/...）")
    p.add_argument("--gpu", type=int, metavar="N", help="绑定物理 GPU 编号")
    p.add_argument("--seed", type=int, default=42, help="随机种子，固定后结果可复现（默认 42）")
    p.add_argument("--nfe-step", type=int, default=32, help="扩散采样步数，越大越慢越稳（默认 32）")
    p.add_argument("--cfg", type=float, default=3.0, help="CFG 强度（默认 3.0）")
    p.add_argument("--t-shift", type=float, default=0.5, help="采样时间偏移（默认 0.5）")
    p.add_argument("--max-stretch", type=float, default=0.15, metavar="RATIO",
                   help="允许的时长偏差比例，超过报错（默认 0.15，即 ±15%%）")
    p.add_argument("--dry-run", action="store_true", help="只校验区间与文本，不加载模型")
    p.add_argument("--json", action="store_true", help="输出完整 manifest（JSON）")
    p.add_argument("-v", "--verbose", action="store_true", help="打印调试日志")
    p.set_defaults(func=cmd_edit)

    # ---- melody ----
    p = sub.add_parser(
        "melody",
        help="改旋律（保歌词，默认 NSF-HiFiGAN，可选 --backend soulx）",
        description=(
            "把一段人声里指定区间的旋律换掉，歌词与节奏不动。\n"
            "默认 NSF-HiFiGAN（快速、44.1kHz 保原唱、不限时长），"
            "可选 --backend soulx 重唱（支持 2–60s）。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "例子：\n"
            "  song-edit melody --vocals vocals.wav --start 69.66 --end 83.18 --transpose 5\n"
            "  song-edit melody ... --invert             # 轮廓反转\n"
            "  song-edit melody ... --retrograde         # 音高序列倒序\n"
            "  song-edit melody ... --dry-run            # 先看有多少个音符槽\n"
            "  song-edit melody ... --notes \"58 60 62 65 ...\"\n\n"
            "说明：\n"
            "  * --notes 的数量 = 音符槽数（可写转音）或音节数；\n"
            "    --dry-run 会同时给出两者，数量不符时也会直接提示\n"
            "  * 默认自动挑一段独立 prompt（与被编辑区间不重叠）；\n"
            "    自引用 prompt 会把局部旋律细节复制回去，不建议\n"
            "  * 单个音符槽跳变超过 --max-jump 会告警：模型对大幅度跳音有平滑"
        ),
    )
    p.add_argument("--vocals", required=True, metavar="WAV", help="纯人声文件")
    p.add_argument("--start", type=float, required=True, metavar="SEC", help="区间起点（秒）")
    p.add_argument("--end", type=float, required=True, metavar="SEC", help="区间终点（秒）")
    # 不是 required：单独跑 --dry-run 时不带操作 = 只把谱面抽出来看看。
    # 真正「必须给一个操作」的检查在 _build_melody_plan 里，它能区分
    # 「漏了操作」和「只想分析」两种情况。
    g = p.add_mutually_exclusive_group()
    g.add_argument("--transpose", type=int, metavar="N", help="整体移调 N 个半音（负数向下）")
    g.add_argument("--invert", action="store_true", help="轮廓反转（以中位音高为轴）")
    g.add_argument("--retrograde", action="store_true",
                   help="音高序列倒序，节奏与时长原位不动")
    g.add_argument("--notes", type=str, metavar="P1 P2 ...",
                   help="逐个音符槽指定 MIDI 音高（数量 = 槽数或音节数）")
    g.add_argument("--notes-file", type=str, metavar="FILE",
                   help="从文件读音高（空格/换行/逗号分隔，# 为注释）")
    p.add_argument("--prompt-wav", metavar="WAV",
                   help="音色参考。默认自动从同一人声里挑一段不与区间重叠的（约 20s 外）")
    p.add_argument("--control", choices=["score", "melody"], default="score",
                   help="SoulX 控制模式：score 按 MIDI 音符（默认），melody 按 F0 轮廓")
    p.add_argument("--backend", choices=["hifigan", "soulx"], default=None,
                   help="合成引擎：移调/指定音符默认 hifigan，轮廓反转/音高倒序默认 soulx（2–60s）")
    p.add_argument("--gpu", type=int, metavar="N", help="绑定物理 GPU 编号")
    p.add_argument("--out", metavar="PATH", help="输出路径（默认写到工作区）")
    p.add_argument("--workdir", metavar="DIR", help="中间产物目录")
    p.add_argument("--max-stretch", type=float, default=0.05, metavar="RATIO",
                   help="允许的时长偏差比例（默认 0.05）")
    p.add_argument("--max-jump", type=int, default=7, metavar="SEMITONE",
                   help="单槽跳变超过该半音数时告警（默认 7）")
    p.add_argument("--no-fp16", action="store_true", help="关闭 FP16 推理（更慢，显存更大）")
    p.add_argument("--force-reprocess", action="store_true", help="忽略缓存的谱，重新预处理")
    p.add_argument("--dry-run", action="store_true", help="只算音高规划，不调用模型")
    p.add_argument("--json", action="store_true", help="输出完整 manifest（JSON）")
    p.set_defaults(func=cmd_melody)

    # ---- separate ----
    p = sub.add_parser(
        "separate",
        help="人声 / 伴奏分离",
        description="用 MelBandRoformer 把一首混音拆成人声轨与伴奏轨。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "例子：\n"
            "  song-edit separate --input song.wav --out-dir outputs/song --gpu 2\n"
            "  song-edit separate --input song.wav --out-dir outputs/song --subtype FLOAT\n\n"
            "产出：<out-dir>/vocals.wav 与 <out-dir>/accompaniment.wav（同采样率、同长度）\n"
            "说明：源文件若有超过 0 dBFS 的峰值，两轨会**同乘一个增益**，保持相对平衡"
        ),
    )
    p.add_argument("--input", required=True, metavar="WAV", help="要分离的混音文件")
    p.add_argument("--out-dir", metavar="DIR",
                   help="输出目录（默认 outputs/<歌名>/stems/）")
    p.add_argument("--gpu", type=int, metavar="N", help="绑定物理 GPU 编号")
    p.add_argument("--device", choices=["cuda", "cpu", "auto"], default="cuda",
                   help="传给 worker 的 torch device（默认 cuda）")
    p.add_argument("--subtype", default="PCM_24", metavar="FMT",
                   help="输出位深：PCM_16 / PCM_24（默认）/ FLOAT")
    p.add_argument("--dry-run", action="store_true", help="只打印将要执行的命令")
    p.add_argument("--json", action="store_true", help="输出 worker 的完整收据（JSON）")
    p.set_defaults(func=cmd_separate)

    # ---- mix ----
    p = sub.add_parser(
        "mix",
        help="把编辑后的人声混回成品",
        description=(
            "两种模式：\n"
            "  stems  编辑后人声×增益 + 伴奏×增益（默认，推荐）\n"
            "  delta  原曲 + (编辑后人声 − 原始人声)，区间外逐样本不变"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "例子（stems，默认）：\n"
            "  song-edit mix \\\n"
            "      --vocals-original outputs/song/vocals.wav \\\n"
            "      --vocals-edited   outputs/song/vocals_edited.wav \\\n"
            "      --accompaniment   outputs/song/accompaniment.wav \\\n"
            "      --out 成品.wav\n\n"
            "说明：\n"
            "  * --accompaniment 留空时自动找 vocals-original 同目录的 accompaniment.wav\n"
            "  * stems 模式可配合 --vocal-gain / --accomp-gain 分别调人声与伴奏音量\n"
            "  * delta 模式需要额外传入 --mix 原曲.wav\n"
            "  * 峰值超过 --ceiling 时整体降增益，不做硬限幅"
        ),
    )
    p.add_argument("--mix", default=None, metavar="WAV",
                   help="原始混音（delta 模式必填；stems 模式可不填）")
    p.add_argument("--vocals-original", required=True, metavar="WAV",
                   help="原始人声轨（分离产物）")
    p.add_argument("--vocals-edited", required=True, metavar="WAV",
                   help="编辑后的人声轨（edit / melody 的产物）")
    p.add_argument("--out", metavar="PATH",
                   help="成品输出路径（默认 outputs/<歌名>/mixes/<时间戳>_mix_<hash>/final_mix.wav）")
    p.add_argument("--accompaniment", metavar="WAV",
                   help="伴奏轨（留空时自动使用 vocals-original 同目录的 accompaniment.wav）")
    p.add_argument("--mode", choices=["stems", "delta"], default="stems",
                   help="stems=编辑后人声与伴奏相加（默认，推荐）；delta=原曲叠加人声变化量")
    p.add_argument("--scale", type=float, metavar="S",
                   help="手动指定人声→混音的尺度，覆盖自动估计")
    p.add_argument("--vocal-gain", type=float, default=0.0, metavar="DB",
                   help="stems 模式下的人声增益（dB，默认 0）")
    p.add_argument("--accomp-gain", type=float, default=0.0, metavar="DB",
                   help="stems 模式下的伴奏增益（dB，默认 0）")
    p.add_argument("--ceiling", type=float, default=-0.1, metavar="DBFS",
                   help="输出峰值上限（默认 -0.1 dBFS）")
    p.add_argument("--json", action="store_true", help="输出混音统计（JSON）")
    p.set_defaults(func=cmd_mix)

    # ---- interval ----
    p = sub.add_parser(
        "interval",
        help="只校验区间时长",
        description="检查区间是否在 2–15 秒内，不加载任何模型。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例子：\n  song-edit interval --vocals vocals.wav --start 69.66 --end 83.18",
    )
    p.add_argument("--vocals", required=True, metavar="WAV", help="音频文件（只读文件头取时长）")
    p.add_argument("--start", type=float, required=True, metavar="SEC", help="区间起点（秒）")
    p.add_argument("--end", type=float, required=True, metavar="SEC", help="区间终点（秒）")
    p.set_defaults(func=cmd_interval)

    # ---- check ----
    p = sub.add_parser(
        "check",
        help="检查环境与权重",
        description=(
            "分别检查：改词（envs/yingmusic）、改旋律（envs/soulx）、"
            "分离（envs/yingmusic + MelBandRoformer 权重）。\n"
            "缺什么会直接给出修复命令。"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.set_defaults(func=cmd_check)

    # ---- transcribe ----
    p = sub.add_parser(
        "transcribe",
        help="识别人声唱的是什么词（区间或整曲字级词轴）",
        description=(
            "用 FireRedASR2S 把人声转成文字。\n"
            "传 --start/--end 识别单个区间；传 --timeline（或省略起止时间）生成整曲字级时间轴并缓存。"
        ),
        epilog=(
            "例子：\n"
            "  song-edit transcribe --vocals stems/vocals.wav --start 69.66 --end 83.18\n"
            "  song-edit transcribe --vocals stems/vocals.wav --timeline\n"
            "  song-edit transcribe --vocals stems/vocals.wav --timeline --force --json"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--vocals", required=True, metavar="WAV", help="纯人声文件")
    p.add_argument("--start", type=float, default=None, metavar="SEC", help="区间起点（秒）")
    p.add_argument("--end", type=float, default=None, metavar="SEC", help="区间终点（秒）")
    p.add_argument("--timeline", action="store_true", help="生成整曲字级时间轴并缓存")
    p.add_argument("--force", action="store_true", help="忽略缓存重新识别（仅 --timeline）")
    p.add_argument("--gpu", type=int, metavar="N", help="绑定物理 GPU 编号")
    p.add_argument("--json", action="store_true", help="输出完整结果（JSON）")
    p.set_defaults(func=cmd_transcribe)

    # ---- cache ----
    p = sub.add_parser(
        "cache",
        help="查看或清理预处理缓存",
        description=(
            "改旋律的谱面缓存在 outputs/cache/ 下，按片段内容寻址，跨运行复用。\n"
            "删掉只影响下次预处理的速度，不影响任何已经产出的 wav。"
        ),
        epilog=(
            "例子：\n"
            "  song-edit cache              # 看占用\n"
            "  song-edit cache --prune      # 删掉没被任何运行引用的\n"
            "  song-edit cache --prune --dry-run"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--prune", action="store_true",
                   help="删掉没有被任何运行引用的缓存条目")
    p.add_argument("--dry-run", action="store_true", help="只报告，不真删")
    p.set_defaults(func=cmd_cache)

    # ---- arrange ----
    p = sub.add_parser(
        "arrange",
        help="端到端伴奏编辑（Beat This! 拍点 / AccoMontage2 和弦 / MIDI-SAG 重编 / Stable Audio 3 润色）",
    )
    arr_sub = p.add_subparsers(dest="action", required=True)

    pb = arr_sub.add_parser("beats", help="提取精准拍点与强拍网格（Beat This! DBN）")
    pb.add_argument("--audio", required=True)
    pb.add_argument("--out", required=True)
    pb.add_argument("--input-kind", default="mix", choices=["mix", "vocals"])
    pb.add_argument("--gpu", type=int, default=None)
    pb.add_argument("--json", action="store_true")
    pb.set_defaults(func=cmd_arrange)

    ph = arr_sub.add_parser("harmonize", help="根据人声与拍点自动配和弦（GAME + AccoMontage2）")
    ph.add_argument("--vocal", required=True)
    ph.add_argument("--beat-grid", required=True)
    ph.add_argument("--out", required=True)
    ph.add_argument("--key", default="auto")
    ph.add_argument("--mode", default="major")
    ph.add_argument("--chord-style", default="POP_STANDARD")
    ph.add_argument("--chords-per-bar", type=int, default=1)
    ph.add_argument("--gpu", type=int, default=None)
    ph.add_argument("--json", action="store_true")
    ph.set_defaults(func=cmd_arrange)

    pg = arr_sub.add_parser("generate", help="用 MIDI-SAG 生成或局部重编伴奏")
    pg.add_argument("--vocal", required=True)
    pg.add_argument("--beat-grid", required=True)
    pg.add_argument("--chords", required=True)
    pg.add_argument("--out", required=True)
    pg.add_argument("--prompt", default="pop_ballad")
    pg.add_argument("--base-accomp", default=None)
    pg.add_argument("--start", type=float, default=None)
    pg.add_argument("--end", type=float, default=None)
    pg.add_argument("--no-prefix", action="store_true")
    pg.add_argument("--no-snap", action="store_true")
    pg.add_argument("--steps", type=int, default=50)
    pg.add_argument("--seed", type=int, default=42)
    pg.add_argument("--gpu", type=int, default=None)
    pg.add_argument("--json", action="store_true")
    pg.set_defaults(func=cmd_arrange)

    pr = arr_sub.add_parser("restyle", help="用 Stable Audio 3 对已有伴奏风格润色")
    pr.add_argument("--accomp", required=True)
    pr.add_argument("--out", required=True)
    pr.add_argument("--prompt", default="cinematic_strings")
    pr.add_argument("--model", default="medium", choices=["small-music", "medium"])
    pr.add_argument("--noise", type=float, default=0.45)
    pr.add_argument("--start", type=float, default=None)
    pr.add_argument("--end", type=float, default=None)
    pr.add_argument("--beat-grid", default=None)
    pr.add_argument("--no-snap", action="store_true")
    pr.add_argument("--steps", type=int, default=8)
    pr.add_argument("--seed", type=int, default=42)
    pr.add_argument("--gpu", type=int, default=None)
    pr.add_argument("--json", action="store_true")
    pr.set_defaults(func=cmd_arrange)

    # ---- gui ----
    p = sub.add_parser(
        "gui",
        help="启动本地 web 界面",
        description=(
            "在浏览器里选区间、改词、改旋律、试听、混音。\n\n"
            "默认只绑 127.0.0.1，远程用 ssh 端口转发即可：\n"
            "  ssh -L 8770:127.0.0.1:8770 user@server\n"
            "然后本地浏览器打开 http://127.0.0.1:8770/"
        ),
        epilog=(
            "例子：\n"
            "  song-edit gui\n"
            "  song-edit gui --port 9000\n"
            "  song-edit gui --allow-root /data/songs      # 再放开一个目录\n"
            "  song-edit gui --allow-root /                # 放开整个文件系统\n"
            "  song-edit gui --host 0.0.0.0                # 明示对外暴露（无鉴权，慎用）\n\n"
            "说明：\n"
            "  * 需要先装 GUI 依赖：uv pip install -e \".[gui]\"\n"
            "  * 界面里选区间后改词走 YingMusic，改旋律走 SoulX-SVS\n"
            "  * 任务在服务端排队串行执行，关掉网页不会中断正在跑的任务"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--host", default="127.0.0.1", metavar="ADDR",
                   help="监听地址（默认 127.0.0.1，只本机可访问）")
    p.add_argument("--port", type=int, default=8770, metavar="PORT", help="端口（默认 8770）")
    p.add_argument("--allow-root", action="append", metavar="DIR",
                   help="额外允许读写的目录，可重复（默认：项目目录 + 家目录；传 / 表示全部）")
    p.add_argument("--jobs", type=int, default=1, metavar="N",
                   help="同时跑几个生成任务（默认 1；并行时记得手动指定 --gpu）")
    p.add_argument("--open", action="store_true", help="启动后自动打开浏览器")
    p.set_defaults(func=cmd_gui)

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
