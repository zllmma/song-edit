"""旋律曲线：把「原曲 / 期望 / 实际」三条线取出来给界面画。

都在改旋律工作区里能找到，只有第三条要现算：

- 原曲：`pre/metadata.json` 的 `f0`——预处理时已经逐 token 提过一次了
- 期望：`target.json` 的 `note_pitch`——`apply_plan` 之后写回去的谱
- 实际：`svs/generated.wav`，降采样到 16kHz 跑 pyin（13 秒的片段约 0.4 秒）

前两条是音符粒度（每个 token 一个点），实际那条是帧粒度，画在同一条
时间轴上：音符画阶梯，实际画折线，一眼能看出模型有没有唱到。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import median

# 人声 F0 的搜索范围：C2–C6，覆盖男女声的绝大多数情况
FMIN_HZ = 65.0
FMAX_HZ = 1046.0

# 实际曲线的工作采样率。pyin 在 24kHz 上要 8.8 秒，降到 16kHz 只要 0.4 秒，
# 对画图来说 31fps 已经绰绰有余。
ANALYSIS_SR = 16000
HOP = 512
FRAME = HOP * 4


class CurveError(RuntimeError):
    """数据缺失或者算不出来。消息直接面向用户。"""


@dataclass
class Curve:
    t: list[float]              # 每个点的起始时间（秒）
    midi: list[float | None]    # None = 这一段没声音
    total: float                # 整段时长


def _hz_to_midi(hz: float) -> float:
    import math

    return 69.0 + 12.0 * math.log2(hz / 440.0)


def _durations(segment: dict) -> list[float]:
    try:
        return [float(x) for x in segment["duration"].split()]
    except (KeyError, ValueError) as exc:
        raise CurveError(f"谱面缺少 duration 字段：{exc}") from exc


def _token_curve(segment: dict, key: str) -> Curve:
    """逐 token 的一串值 -> 「起点 + 音高」，画成阶梯就是音符长度。"""
    durs = _durations(segment)
    try:
        raw = segment[key].split()
    except KeyError as exc:
        raise CurveError(f"谱面缺少 {key} 字段") from exc
    if len(durs) != len(raw):
        raise CurveError(f"谱面字段长度不一致：duration={len(durs)} {key}={len(raw)}")

    times: list[float] = []
    midis: list[float | None] = []
    acc = 0.0
    for dur, value in zip(durs, raw):
        times.append(round(acc, 4))
        pitch = int(value)
        midis.append(float(pitch) if pitch > 0 else None)
        acc += dur
    return Curve(t=times, midi=midis, total=round(acc, 4))


def _frame_curve(segment: dict, key: str, total: float) -> Curve:
    """逐帧的一串值（比如 f0，约 50fps）-> 均分时间轴上的连续点。"""
    try:
        raw = segment[key].split()
    except KeyError as exc:
        raise CurveError(f"谱面缺少 {key} 字段") from exc
    if not raw or total <= 0:
        raise CurveError(f"谱面 {key} 是空的")

    step = total / len(raw)
    times = [round(i * step, 4) for i in range(len(raw))]
    midis: list[float | None] = []
    for value in raw:
        hz = float(value)
        midis.append(round(_hz_to_midi(hz), 2) if hz > 0 else None)
    return Curve(t=times, midi=midis, total=round(total, 4))


def _actual_curve(wav_path: Path) -> Curve:
    try:
        import librosa
        import numpy as np
    except ImportError as exc:  # pragma: no cover
        raise CurveError(
            "画旋律曲线需要 librosa：uv pip install -e \".[dsp]\""
        ) from exc

    y, _ = librosa.load(str(wav_path), sr=ANALYSIS_SR, mono=True)
    if y.size == 0:
        raise CurveError(f"合成音频是空的：{wav_path}")

    f0, _voiced, _prob = librosa.pyin(
        y, fmin=FMIN_HZ, fmax=FMAX_HZ, sr=ANALYSIS_SR,
        hop_length=HOP, frame_length=FRAME,
    )
    midi = librosa.hz_to_midi(f0)
    times = librosa.times_like(midi, sr=ANALYSIS_SR, hop_length=HOP)

    return Curve(
        t=[round(float(x), 3) for x in times],
        midi=[None if not np.isfinite(m) else round(float(m), 2) for m in midi],
        total=round(len(y) / ANALYSIS_SR, 4),
    )


def _follow_stats(target: Curve, actual: Curve) -> dict:
    """按音符窗口算实际唱到离目标多远（半音）。正数=偏高。"""
    edges = list(target.t) + [target.total]
    errors: list[float] = []
    for i, want in enumerate(target.midi):
        if want is None:
            continue
        lo, hi = edges[i], edges[i + 1]
        window = [
            got for t, got in zip(actual.t, actual.midi)
            if lo <= t < hi and got is not None
        ]
        if window:
            errors.append(median(window) - want)

    if not errors:
        return {"n_notes": 0}

    abs_err = [abs(e) for e in errors]
    return {
        "n_notes": len(errors),
        "mean_signed": round(sum(errors) / len(errors), 2),
        "mean_abs": round(sum(abs_err) / len(abs_err), 2),
        "max_abs": round(max(abs_err), 2),
        "within_half": round(sum(1 for e in abs_err if e <= 0.5) / len(abs_err), 3),
        "within_one": round(sum(1 for e in abs_err if e <= 1.0) / len(abs_err), 3),
    }


def _artifacts(run_dir: Path) -> tuple[Path, Path, Path]:
    """从 manifest 里找出 谱面 / 目标谱 / 合成音频 的位置。

    新结构把预处理缓存放到了 outputs/cache/pre/<sha>/，路径不能靠拼；
    老结构（pre/ 就在工作区里）也能读，所以 artifacts 缺失时回退。
    """
    manifest_path = run_dir / "manifest.json"
    art: dict = {}
    if manifest_path.is_file():
        try:
            art = json.loads(manifest_path.read_text(encoding="utf-8")).get("artifacts") or {}
        except json.JSONDecodeError:
            art = {}

    pre_dir = Path(art.get("pre") or run_dir / "pre")
    target = Path(art.get("target") or run_dir / "target.json")
    synthesis = Path(art.get("synthesis") or run_dir / "svs" / "generated.wav")
    return pre_dir / "metadata.json", target, synthesis


def melody_curves(run_dir: str | Path) -> dict:
    """读一次改旋律运行的目录，返回三条曲线 + 跟随度统计。"""
    run_dir = Path(run_dir)
    pre, target, generated = _artifacts(run_dir)

    for path, what in ((pre, "原曲谱"), (target, "目标谱"), (generated, "合成音频")):
        if not path.is_file():
            raise CurveError(f"找不到{what}：{path}（这条结果可能不是完整的改旋律产物）")

    try:
        orig_seg = json.loads(pre.read_text(encoding="utf-8"))[0]
        target_seg = json.loads(target.read_text(encoding="utf-8"))[0]
    except (json.JSONDecodeError, IndexError, KeyError) as exc:
        raise CurveError(f"谱面文件读不动：{exc}") from exc

    total = round(sum(_durations(orig_seg)), 4)
    orig = _frame_curve(orig_seg, "f0", total)
    want = _token_curve(target_seg, "note_pitch")
    got = _actual_curve(generated)

    return {
        "duration": max(orig.total, want.total, got.total),
        "orig": {"t": orig.t, "midi": orig.midi, "total": orig.total},
        "target": {"t": want.t, "midi": want.midi, "total": want.total},
        "actual": {"t": got.t, "midi": got.midi, "total": got.total},
        "stats": _follow_stats(want, got),
    }
