#!/usr/bin/env python3
"""辅助工具：把若干音频的 F0 曲线画在一起，用来肉眼比对旋律。

它**不属于主流程**——`song-edit melody` 不会调用它，音频产出也不依赖它。
纯粹是排查/汇报用的旁路工具。

依赖（比主包多两个）：
    uv sync --extra dsp --extra plot

用法：
    # 两个文件叠加
    scripts/plot_f0.py 原片段.wav 改后片段.wav --span 69.66 83.18 --out f0.png

    # 多个版本纵向排列
    scripts/plot_f0.py a.wav b.wav c.wav --mode stack --out f0.png

    # 把写进谱里的音符也叠上（target.json 是 melody 的中间产物）
    scripts/plot_f0.py 改后.wav --score target.json --out f0.png
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

PALETTE = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e",
           "#8c564b", "#e377c2", "#7f7f7f"]


# --------------------------------------------------------------------------
def die(msg: str) -> None:
    print(f"✖ {msg}", file=sys.stderr)
    raise SystemExit(2)


def require():
    try:
        import librosa
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError as exc:
        die(
            f"缺少依赖：{exc.name}\n"
            "  安装：uv sync --extra dsp --extra plot"
        )
    # 注意要留 DejaVu 兜底：Droid Sans Fallback 里没有数字和拉丁字母。
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = ["DejaVu Sans"]
    if "Droid Sans Fallback" in names:
        family.insert(0, "Droid Sans Fallback")
    matplotlib.rcParams["font.family"] = family
    matplotlib.rcParams["axes.unicode_minus"] = False
    return librosa, plt


def load_mono(path: str, sr: int = 16000) -> np.ndarray:
    import soundfile as sf

    data, file_sr = sf.read(path, dtype="float32", always_2d=True)
    y = data.mean(axis=1)
    if file_sr != sr:
        import librosa

        y = librosa.resample(y, orig_sr=file_sr, target_sr=sr)
    return y


def f0_midi(path: str, *, fmin: float, fmax: float):
    librosa, _ = require()
    y = load_mono(path)
    f0, _, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=16000, frame_length=2048)
    t = librosa.times_like(f0, sr=16000)
    with np.errstate(invalid="ignore"):
        midi = 69 + 12 * np.log2(np.where(np.isnan(f0), 440.0, f0) / 440.0)
    midi[np.isnan(f0)] = np.nan
    return t, midi


def tight(fig) -> None:
    """tight_layout 在没有中文字体度量时爱刷 warning，这里统一压掉。"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout()


def score_step(path: str, offset: float = 0.0):
    """从 metadata JSON 里取音符阶梯线。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    seg = data[0]
    durs = np.array([float(x) for x in seg["duration"].split()])
    pitches = np.array([int(x) for x in seg["note_pitch"].split()])
    onsets = np.concatenate([[0.0], np.cumsum(durs)[:-1]]) + offset
    keep = pitches > 0
    return onsets[keep], pitches[keep]


# --------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="画 F0 曲线对比（辅助工具，不属于主流程）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例：scripts/plot_f0.py a.wav b.wav --span 60 75 --out f0.png",
    )
    ap.add_argument("wav", nargs="+", help="要对比的音频，按顺序")
    ap.add_argument("--span", nargs=2, type=float, metavar=("START", "END"),
                    help="只画这段时间（秒）；不填则画全部")
    ap.add_argument("--out", default=None, help="输出 PNG 路径")
    ap.add_argument("--title", default=None)
    ap.add_argument("--labels", nargs="+", default=None, help="每个文件的图例名")
    ap.add_argument("--mode", choices=["overlay", "stack"], default="overlay")
    ap.add_argument("--score", default=None, help="叠加 metadata JSON 里的音符阶梯线")
    ap.add_argument("--fmin", type=float, default=65.0, help="pyin 最低频率 Hz")
    ap.add_argument("--fmax", type=float, default=1200.0, help="pyin 最高频率 Hz")
    ap.add_argument("--dpi", type=int, default=130)
    args = ap.parse_args()

    _, plt = require()

    paths = [Path(p) for p in args.wav]
    for p in paths:
        if not p.is_file():
            die(f"文件不存在：{p}")
    labels = args.labels or [p.stem for p in paths]
    if len(labels) != len(paths):
        die(f"--labels 给了 {len(labels)} 个，但音频有 {len(paths)} 个")

    start, end = (0.0, None) if not args.span else (min(args.span), max(args.span))
    series = []
    for p in paths:
        t, m = f0_midi(str(p), fmin=args.fmin, fmax=args.fmax)
        sel = t >= start
        if end is not None:
            sel &= t <= end
        series.append((t[sel] - (start if args.span else 0.0), m[sel]))

    score = None
    if args.score:
        if not Path(args.score).is_file():
            die(f"谱文件不存在：{args.score}")
        ons, pit = score_step(args.score, offset=0.0)
        if end is not None:
            keep = ons <= (end - start)
            ons, pit = ons[keep], pit[keep]
        score = (ons, pit)

    out_path = Path(args.out) if args.out else paths[0].with_suffix(".f0.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    title = args.title or " / ".join(labels[:3]) + (" …" if len(labels) > 3 else "")

    if args.mode == "stack":
        fig, axes = plt.subplots(len(series), 1, figsize=(12, 2.4 * len(series) + 1),
                                 sharex=True, sharey=True)
        axes = np.atleast_1d(axes)
        for ax, (label, (t, m)) in zip(axes, zip(labels, series)):
            if score is not None:
                ax.step(*score, where="post", color="#9467bd", lw=1.4, alpha=0.85,
                        label="目标谱")
            ax.plot(t, m, ".", ms=2.2, color=PALETTE[0], alpha=0.8)
            med = np.nanmedian(m) if np.isfinite(m).any() else float("nan")
            ax.set_title(f"{label}    中位 {med:.1f}", fontsize=10, loc="left")
            ax.set_ylabel("MIDI 音高")
            ax.grid(alpha=0.25, linestyle=":")
        axes[-1].set_xlabel("时间（秒）")
    else:
        fig, ax = plt.subplots(figsize=(12, 4.6))
        if score is not None:
            ax.step(*score, where="post", color="#9467bd", lw=1.6, alpha=0.9,
                    label="目标谱（metadata）")
        for i, (label, (t, m)) in enumerate(zip(labels, series)):
            ax.plot(t, m, ".", ms=2.4, color=PALETTE[i % len(PALETTE)],
                    alpha=0.8, label=label)
        ax.set_xlabel("时间（秒）")
        ax.set_ylabel("MIDI 音高")
        ax.grid(alpha=0.25, linestyle=":")
        ax.legend(fontsize=9)

    fig.suptitle(title, fontsize=12)
    tight(fig)
    fig.savefig(out_path, dpi=args.dpi)
    plt.close(fig)

    print(f"✅ 已生成：{out_path}")
    for label, (t, m) in zip(labels, series):
        v = m[np.isfinite(m)]
        if v.size:
            print(f"   {label:28s} 中位 {np.median(v):5.1f}  P10 {np.percentile(v,10):5.1f}"
                  f"  P90 {np.percentile(v,90):5.1f}  （{v.size} 帧）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
