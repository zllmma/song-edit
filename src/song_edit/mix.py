"""把编辑后的人声混回原曲。

两种模式：

- `mix_stems`（默认，推荐）：`out = vocals × gv + accompaniment × ga`
  直接把编辑后人声与伴奏相加，可按需微调两轨增益。

- `mix_delta`（可选）：`out = mix + (edited_vocals − original_vocals) × s`
  只把「人声的变化量」加回原混音，区间外**逐样本不变**。

尺度 s 的来历（仅 delta 模式）：分离时如果源有 overs，worker 会给两轨统一降增益，
那么分离出的人声就不是「混音里人声的真实贡献」，直接做差分会让旧人声残留。
这里用最小二乘从 `(vocals + accompaniment) ≈ s⁻¹ × mix` 把 s 估出来，
所以外部不用关心当时降了多少。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import audio
from .audio import DEFAULT_SR, Clip

log = logging.getLogger(__name__)


class MixError(RuntimeError):
    """混音失败。"""


@dataclass
class MixResult:
    output: Clip
    mode: str
    scale: float                  # 人声轨 -> 混音尺度 的倍率
    peak_before_dbfs: float
    peak_after_dbfs: float
    output_gain_db: float
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
def _aligned(*clips: Clip) -> list[Clip]:
    """把所有片段对齐到同一个采样率和同样的样本数（取最短）。"""
    if not clips:
        return []
    sr = clips[0].sr
    out = [c if c.sr == sr else audio.resample(c, sr) for c in clips]
    n = min(len(c) for c in out)
    if len({len(c) for c in out}) > 1:
        log.warning("片段长度不一致 %s，按 %d 样本截断", [len(c) for c in out], n)
    return [audio.pad_or_trim_to(c, n) for c in out]


def _mono(c: Clip) -> np.ndarray:
    return c.samples.mean(axis=1).astype(np.float64)


def estimate_scale(stem_sum: Clip, mix: Clip) -> float:
    """最小二乘求 stem_sum ≈ mix / s 里的 s（返回 s = mix / stem_sum 的比值）。"""
    a, b = _mono(mix), _mono(stem_sum)
    den = float(np.dot(b, b))
    if den <= 1e-12:
        return 1.0
    return float(np.dot(a, b) / den)


# --------------------------------------------------------------------------
def mix_delta(
    original_mix: Clip,
    vocals_original: Clip,
    vocals_edited: Clip,
    *,
    accompaniment: Clip | None = None,
    scale: float | None = None,
) -> tuple[Clip, float]:
    """只把「人声变化量」加回原混音。返回 (结果, 使用的尺度)。"""
    parts = [original_mix, vocals_original, vocals_edited]
    if accompaniment is not None:
        parts.append(accompaniment)
    original_mix, vocals_original, vocals_edited, *rest = _aligned(*parts)
    accompaniment = rest[0] if rest else None

    if scale is None:
        if accompaniment is not None:
            s = estimate_scale(
                Clip(vocals_original.samples + accompaniment.samples, vocals_original.sr),
                original_mix,
            )
            log.info("自动估计尺度 s = %.4f（%+.2f dB）", s, 20 * math.log10(max(s, 1e-12)))
        else:
            s = 1.0
            log.warning("没提供 accompaniment，无法估计尺度，按 s=1 处理")
    else:
        s = float(scale)

    delta = (vocals_edited.samples - vocals_original.samples) * np.float32(s)
    out = original_mix.samples + delta
    return Clip(out.astype(np.float32), original_mix.sr), s


def mix_stems(
    vocals: Clip,
    accompaniment: Clip,
    *,
    vocal_gain_db: float = 0.0,
    accompaniment_gain_db: float = 0.0,
) -> tuple[Clip, float]:
    """直接相加，可分别调增益。返回 (结果, 人声增益倍率)。"""
    vocals, accompaniment = _aligned(vocals, accompaniment)
    gv = 10.0 ** (vocal_gain_db / 20.0)
    ga = 10.0 ** (accompaniment_gain_db / 20.0)
    out = vocals.samples * np.float32(gv) + accompaniment.samples * np.float32(ga)
    return Clip(out.astype(np.float32), vocals.sr), gv


# --------------------------------------------------------------------------
def finalize(clip: Clip, *, ceiling_db: float = -0.1, limit: bool = True) -> tuple[Clip, float]:
    """收尾：峰值超 ceiling 时整体降增益。返回 (片段, 应用的分贝数)。"""
    if not limit:
        return clip, 0.0
    peak = audio.peak_linear(clip)
    ceiling = 10.0 ** (ceiling_db / 20.0)
    if peak <= ceiling or peak == 0.0:
        return clip, 0.0
    gain_db = 20 * math.log10(ceiling / peak)
    log.info("峰值 %.2f dBFS 超限，整体降 %.2f dB", 20 * math.log10(peak), gain_db)
    return Clip((clip.samples * np.float32(ceiling / peak)).astype(np.float32), clip.sr), gain_db


def mix_back(
    original_mix_path: str | Path | None,
    vocals_original_path: str | Path,
    vocals_edited_path: str | Path,
    out_path: str | Path,
    *,
    accompaniment_path: str | Path | None = None,
    mode: str = "stems",
    scale: float | None = None,
    vocal_gain_db: float = 0.0,
    accompaniment_gain_db: float = 0.0,
    ceiling_db: float = -0.1,
    sr: int = DEFAULT_SR,
) -> MixResult:
    """读文件、混音、写文件，一步到位。

    accompaniment_path 留空时会自动找 vocals_original 同目录的
    accompaniment.wav——那正是 separate 的产出布局。
    stems 模式只需编辑后人声和伴奏；delta 模式需要提供 original_mix_path。
    """
    if accompaniment_path is None:
        sibling = Path(vocals_original_path).parent / "accompaniment.wav"
        if sibling.is_file():
            accompaniment_path = sibling
            log.info("未指定伴奏，自动使用同目录的 %s", sibling.name)

    v0 = audio.load(vocals_original_path, sr=sr)
    v1 = audio.load(vocals_edited_path, sr=sr)
    acc = audio.load(accompaniment_path, sr=sr) if accompaniment_path else None

    if mode == "delta":
        if not original_mix_path:
            raise MixError("delta 模式需要提供原始混音")
        mix = audio.load(original_mix_path, sr=sr)
        before = audio.peak_linear(mix)
        out, s = mix_delta(mix, v0, v1, accompaniment=acc, scale=scale)
        gv = 1.0
    elif mode == "stems":
        if acc is None:
            raise MixError("stems 模式需要 accompaniment")
        out, gv = mix_stems(v1, acc, vocal_gain_db=vocal_gain_db,
                            accompaniment_gain_db=accompaniment_gain_db)
        before = audio.peak_linear(out)
        s = 1.0
    else:
        raise MixError(f"未知模式：{mode}")

    peak_before = 20 * math.log10(max(audio.peak_linear(out), 1e-12))
    out, gain_db = finalize(out, ceiling_db=ceiling_db)
    out_path = Path(out_path)
    audio.save(out_path, out)

    # 诊断统计：时间伸缩（如 WSOLA）后 v1 与 v0 长度或声道数可能不同，按公共区间对齐计算
    n_common = min(len(v1.samples), len(v0.samples))
    if n_common > 0:
        a1 = v1.samples[:n_common]
        a0 = v0.samples[:n_common]
        if a1.shape[1] != a0.shape[1]:
            a1 = a1.mean(axis=1, keepdims=True)
            a0 = a0.mean(axis=1, keepdims=True)
        delta = a1 - a0
        delta_rms = float(np.sqrt((delta.astype(np.float64) ** 2).mean()))
    else:
        delta_rms = 0.0
    stats = {
        "samples": len(out),
        "duration_s": round(out.duration, 3),
        "delta_rms_db": round(20 * math.log10(max(delta_rms, 1e-12)), 2),
        "peak_before_dbfs": round(peak_before, 2),
        "peak_after_dbfs": round(20 * math.log10(max(audio.peak_linear(out), 1e-12)), 2),
    }
    return MixResult(
        output=out,
        mode=mode,
        scale=round(s, 5),
        peak_before_dbfs=round(20 * math.log10(max(before, 1e-12)), 2),
        peak_after_dbfs=stats["peak_after_dbfs"],
        output_gain_db=round(gain_db, 2),
        stats=stats,
    )
