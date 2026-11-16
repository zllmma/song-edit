"""主编排：校验 → 切片 → 生成 → 拼接 → 落盘。

输入假定是**纯人声**（不含伴奏），所以这里不做分离、也不做混音。
整个流程只改 [start, end) 这一段，区间外逐样本保持不变。
"""
from __future__ import annotations

import hashlib
import json
import math
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import audio
from .audio import DEFAULT_CROSSFADE_S, DEFAULT_SR, Clip
from .validate import validate_interval
from .yingmusic import (
    CKPT_DIR,
    ENV_PYTHON,
    SynthRequest,
    synthesize,
    validate_text_pair,
)

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT_ROOT = REPO / "outputs"


class EditError(RuntimeError):
    """流程层面的失败（区别于模型层的 SynthError）。"""


@dataclass
class EditResult:
    output: Clip
    manifest: dict
    output_path: Path | None = None
    workdir: Path | None = None
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_fingerprint(path: Path) -> str:
    """小文件的指纹（比如环境 lock），不存在就返回空串。"""
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def default_workdir(vocals_path: Path, start: float, end: float, seed: int) -> Path:
    job = f"{start:.2f}-{end:.2f}_s{seed}"
    return DEFAULT_OUT_ROOT / vocals_path.stem / job


# --------------------------------------------------------------------------
def edit_vocals(
    vocals_path: str | Path,
    start: float,
    end: float,
    ref_text: str,
    gen_text: str,
    *,
    out_path: str | Path | None = None,
    workdir: str | Path | None = None,
    gpu: int | None = None,
    seed: int = 42,
    nfe_step: int = 32,
    cfg_strength: float = 3.0,
    t_shift: float = 0.5,
    max_stretch: float = 0.15,
    crossfade_s: float = DEFAULT_CROSSFADE_S,
    match_loudness: bool = True,
    prevent_clipping: bool = True,
    save_intermediates: bool = True,
) -> EditResult:
    """把 [start, end) 的人声换成用 gen_text 重新唱的一版。

    Args:
        vocals_path: 纯人声文件（wav/mp3/flac 都行，内部统一 44.1k）。
        start, end:  编辑区间（秒），必须在 2~15s 之间。
        ref_text:    该区间实际唱的原词，句子用 | 分隔。
        gen_text:    替换后的词，句子数与 ref_text 一致。
        max_stretch: 生成片段与原槽位的允许时长偏差，超过就报错。
        prevent_clipping: 输出前是否整体降增益避开 0 dBFS。
    """
    vocals_path = Path(vocals_path)
    if not vocals_path.exists():
        raise EditError(f"输入音频不存在：{vocals_path}")
    validate_text_pair(ref_text, gen_text)

    timings: dict[str, float] = {}
    t_all = time.time()

    # 1) 读入 + 校验区间
    t0 = time.time()
    base = audio.load(vocals_path, sr=DEFAULT_SR)
    timings["load"] = round(time.time() - t0, 3)

    start, end = validate_interval(start, end, audio_duration=base.duration)

    workdir = Path(workdir) if workdir else default_workdir(vocals_path, start, end, seed)
    workdir.mkdir(parents=True, exist_ok=True)

    # 2) 切出要重唱的那一段（两端各 10ms 淡入淡出，避免切点爆音）
    t0 = time.time()
    segment = audio.slice_clip(base, start, end)
    seg_path = workdir / "segment.wav"
    if save_intermediates:
        audio.save(seg_path, segment)
    timings["slice"] = round(time.time() - t0, 3)

    # 3) 生成
    t0 = time.time()
    request = SynthRequest(
        id="edit",
        vocals_path=seg_path,
        ref_text=ref_text,
        gen_text=gen_text,
        seed=seed,
        nfe_step=nfe_step,
        cfg_strength=cfg_strength,
        t_shift=t_shift,
    )
    result = synthesize(request, workdir, gpu=gpu)
    generated = result.audio
    timings["generate"] = round(time.time() - t0, 3)

    # 4) 适配 + 拼接
    t0 = time.time()
    if generated.channels != base.channels:
        generated = audio.to_channels(generated, base.channels)
    edited, splice_report = audio.replace_region(
        base,
        start,
        end,
        generated,
        crossfade_s=crossfade_s,
        match_reference_loudness=match_loudness,
        max_stretch=max_stretch,
    )
    timings["splice"] = round(time.time() - t0, 3)

    warn: list[str] = []
    if prevent_clipping:
        before = audio.peak_linear(edited)
        edited = audio.prevent_clipping(edited)
        if audio.peak_linear(edited) != before:
            warn.append(f"输出峰值 {20 * math.log10(before):+.2f} dBFS，已整体降增益")

    # 5) 自检：长度必须一致、区间外必须没动
    if len(edited) != len(base):
        raise EditError(f"内部错误：输出长度 {len(edited)} != 输入 {len(base)}")
    if not audio.assert_outside_unchanged(base, edited, start, end):
        raise EditError("内部错误：区间外样本被改动了")

    # 6) 落盘
    if out_path is None:
        out_path = workdir / "edited_vocals.wav"
    out_path = Path(out_path)
    audio.save(out_path, edited)

    timings["total"] = round(time.time() - t_all, 3)
    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "input": {
            "path": str(vocals_path.resolve()),
            "sha256": _sha256(vocals_path),
            "duration_s": round(base.duration, 4),
            "sr": base.sr,
            "channels": base.channels,
        },
        "interval": [round(start, 4), round(end, 4)],
        "text": {"ref": ref_text, "gen": gen_text},
        "model": {
            "name": "YingMusic-Singer-Plus",
            "ckpt": str(CKPT_DIR),
            "env": str(ENV_PYTHON),
            "env_lock_sha256": _file_fingerprint(ENV_PYTHON.parents[1] / "requirements.lock.txt"),
            "seed": seed,
            "nfe_step": nfe_step,
            "cfg_strength": cfg_strength,
            "t_shift": t_shift,
        },
        "splice": splice_report,
        "levels": {
            "before": audio.measure(Clip(base.samples, base.sr)),
            "after": audio.measure(edited),
        },
        "output": {
            "path": str(out_path.resolve()),
            "sha256": _sha256(out_path),
            "duration_s": round(edited.duration, 4),
            "samples": len(edited),
        },
        "timings_s": timings,
        "warnings": warn,
    }
    if save_intermediates:
        (workdir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return EditResult(
        output=edited,
        manifest=manifest,
        output_path=out_path,
        workdir=workdir,
        warnings=warn,
    )
