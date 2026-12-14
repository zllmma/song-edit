"""主编排：校验 → 切片 → 生成 → 拼接 → 落盘。

输入假定是**纯人声**（不含伴奏），所以这里不做分离、也不做混音。
整个流程只改 [start, end) 这一段，区间外逐样本保持不变。
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from . import audio, workspace
from .audio import DEFAULT_CROSSFADE_S, DEFAULT_SR, Clip
from .constants import MAX_MELODY_SOULX_S, MIN_INTERVAL_S
from .melody import MelodyPlan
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

PROGRESS_ENV = "SONG_EDIT_PROGRESS"


def _progress(stage: str, pct: float, msg: str = "") -> None:
    """结构化进度，写 stderr。

    只有设置了 SONG_EDIT_PROGRESS 才输出，所以终端里手敲命令不会多出
    机器格式的行；GUI 用子进程跑时把它设成 1，逐行解析即可。
    格式是单行 JSON 加 @@progress 前缀，方便和多行日志区分。
    """
    if not os.environ.get(PROGRESS_ENV):
        return
    payload = {"stage": stage, "pct": round(float(pct), 4)}
    if msg:
        payload["msg"] = msg
    print("@@progress " + json.dumps(payload, ensure_ascii=False), file=sys.stderr, flush=True)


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


def _prepare_run(
    vocals_path: Path,
    kind: str,
    interval: tuple[float, float],
    params: dict,
    *,
    workdir: str | Path | None,
) -> tuple[Path, str | None, str | None]:
    """决定这次运行往哪写，返回 (目录, run_id, title)。

    显式给了 workdir 就完全听用户的（不推断 title、也不写索引）；
    否则落到 `outputs/<title>/edits/<run_id>/`——每次运行一个不可变目录，
    同区间换参数不会互相覆盖。
    """
    if workdir is not None:
        path = Path(workdir)
        path.mkdir(parents=True, exist_ok=True)
        return path, None, None

    title = workspace.detect_title(vocals_path)
    source = None
    if title is None:
        title = workspace.title_for(vocals_path)
        source = vocals_path
    workspace.ensure_title(title, source=source)

    run_id = workspace.new_run_id(kind, interval, params)
    return workspace.run_dir(title, "edits", run_id), run_id, title


def _make_index_entry(
    manifest: dict,
    *,
    run_id: str,
    title: str,
    kind: str,
    out_path: Path,
    params: dict,
    warnings: list[str],
) -> dict:
    """索引里的一行摘要。GUI 列表读这个，不扫盘。"""
    try:
        rel = out_path.resolve().relative_to(workspace.OUTPUTS.resolve())
    except (ValueError, OSError):
        rel = out_path
    return {
        "run": run_id,
        "title": title,
        "kind": kind,
        "interval": manifest["interval"],
        "params": params,
        "out": str(rel),
        "duration_s": manifest["output"]["duration_s"],
        "warnings": warnings,
        "splice": manifest.get("splice", {}),
    }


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
    _progress("load", 0.02, "读入音频")
    t0 = time.time()
    base = audio.load(vocals_path, sr=DEFAULT_SR)
    timings["load"] = round(time.time() - t0, 3)

    start, end = validate_interval(start, end, audio_duration=base.duration)

    params = {
        "ref_text": ref_text,
        "gen_text": gen_text,
        "seed": seed,
        "nfe_step": nfe_step,
        "cfg_strength": cfg_strength,
        "t_shift": t_shift,
    }
    workdir, run_id, title = _prepare_run(
        vocals_path, "edit", (start, end), params, workdir=workdir,
    )

    # 2) 切出要重唱的那一段（两端各 10ms 淡入淡出，避免切点爆音）
    _progress("slice", 0.06, f"切出 {start:.2f}–{end:.2f}s")
    t0 = time.time()
    segment = audio.slice_clip(base, start, end)
    seg_path = workdir / "segment.wav"
    if save_intermediates:
        audio.save(seg_path, segment)
    timings["slice"] = round(time.time() - t0, 3)

    # 3) 生成。这一步占整个流程 90% 的时间，而且模型内部没有中间输出，
    #    所以进度条会从 0.10 一直挂到 0.85，由界面自己按时间往上爬。
    _progress("generate", 0.10, "YingMusic 合成中")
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
    _progress("splice", 0.85, "适配时长并拼接")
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
    _progress("save", 0.96, "写文件")
    if out_path is None:
        out_path = workdir / "edited_vocals.wav"
    out_path = Path(out_path)
    audio.save(out_path, edited)

    timings["total"] = round(time.time() - t_all, 3)
    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": "soulx",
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
    if run_id and title:
        entry = _make_index_entry(
            manifest, run_id=run_id, title=title, kind="edit",
            out_path=out_path, params=params, warnings=warn,
        )
        manifest["index"] = entry
        workspace.append_index(entry)

    if save_intermediates:
        (workdir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    _progress("done", 1.0, "完成")
    return EditResult(
        output=edited,
        manifest=manifest,
        output_path=out_path,
        workdir=workdir,
        warnings=warn,
    )


# ==========================================================================
# 改旋律（移调/指定音符默认 NSF-HiFiGAN，轮廓反转/倒序默认 SoulX-SVS 重唱）
# ==========================================================================
MELODY_BACKENDS = ("hifigan", "soulx")
SOULX_DEFAULT_MODES = ("invert", "retrograde")
HIFIGAN_MAX_SHIFT_SEMITONES = 4.0


def default_melody_backend(mode: str | None) -> str:
    """按改旋律模式返回默认合成引擎：invert / retrograde 默认 soulx，其余默认 hifigan。"""
    return "soulx" if str(mode or "").strip().lower() in SOULX_DEFAULT_MODES else "hifigan"


def choose_melody_backend(
    plan: MelodyPlan,
    *,
    backend: str | None = None,
    span_s: float | None = None,
    max_abs_shift: float | None = None,
    hifigan_ready: bool = True,
    soulx_ready: bool = True,
    hifigan_max_shift: float = HIFIGAN_MAX_SHIFT_SEMITONES,
) -> tuple[str, list[str]]:
    """校验改旋律引擎（未显式指定时：invert/retrograde 默认 soulx，其余默认 hifigan）。

    返回 (resolved_backend, warnings)。
    """
    del span_s  # 保留参数签名兼容调用方
    req = (
        str(backend).strip().lower()
        if (backend is not None and str(backend).strip())
        else default_melody_backend(plan.kind)
    )
    if req not in MELODY_BACKENDS:
        raise EditError(f"不支持的改旋律引擎：{backend!r}（可选：{MELODY_BACKENDS}）")

    warnings_out: list[str] = []
    shift = max_abs_shift
    if shift is None and plan.kind == "transpose":
        shift = abs(float(plan.value))

    if req == "soulx":
        if not soulx_ready:
            raise EditError("当前改旋律操作使用 SoulX 引擎，但 envs/soulx 环境或权重未就绪。")
        return "soulx", warnings_out

    if not hifigan_ready:
        raise EditError("改旋律使用 NSF-HiFiGAN，但 envs/stars 环境或权重未就绪。")
    if shift is not None and shift > hifigan_max_shift:
        warnings_out.append(
            f"当前音高改幅达 {shift:.1f} 半音（超过推荐值 ±{hifigan_max_shift:g}），"
            "NSF-HiFiGAN 可能出现轻度电音感；大幅改调可按需手动切换 SoulX 引擎"
        )
    return "hifigan", warnings_out


def _score_note_targets(score, token_pitches: dict[int, int], offset_sec: float) -> list[dict]:
    """把 SoulX 谱面里的音符槽及其目标音高转为时间对齐对象列表，供 HiFiGAN 使用。"""
    pitches = score.token_pitches
    raw_durs = str(score.segment.get("duration", "")).split()
    if len(raw_durs) == len(pitches):
        durs = [max(0.0, float(x)) for x in raw_durs]
    else:
        total_s = max(0.2, len(score.f0) * 0.01) if score.f0 else float(len(pitches)) * 0.25
        step = total_s / max(1, len(pitches))
        durs = [step] * len(pitches)

    targets: list[dict] = []
    cur = float(offset_sec)
    for tok_i, (orig_p, dur) in enumerate(zip(pitches, durs)):
        nxt = cur + dur
        if orig_p > 0 and dur > 1e-4:
            new_p = int(token_pitches.get(tok_i, orig_p))
            targets.append({
                "start": round(cur, 4),
                "end": round(nxt, 4),
                "orig": int(orig_p),
                "new": new_p,
            })
        cur = nxt
    return targets


def _run_hifigan_melody(
    *,
    vocals_path: Path,
    base: Clip,
    start: float,
    end: float,
    plan: MelodyPlan,
    workdir: Path,
    run_id: str | None,
    title: str | None,
    params: dict,
    out_path: str | Path | None,
    gpu: int | None,
    f0_path: Path | None,
    note_targets: list[Any] | None,
    dry_run: bool,
    save_intermediates: bool,
    t_all: float,
    timings: dict[str, float],
    warn: list[str],
    score_meta: dict[str, Any] | None = None,
) -> MelodyEditResult:
    """使用美化项目的 NSF-HiFiGAN 执行快速局部改旋律，保持与 SoulX 相同的返回值结构。"""
    from . import beautify

    _progress("synthesize", 0.35, "NSF-HiFiGAN 快速改旋律合成中")
    t0 = time.time()
    hf_dir = workdir / "hifigan"
    hf_wav = hf_dir / "melody_mono.wav"
    try:
        res = beautify.apply_region_melody(
            vocals_path,
            hf_dir,
            start=start,
            end=end,
            mode=plan.kind,
            transpose=float(plan.value) if plan.kind == "transpose" else 0.0,
            note_targets=note_targets if note_targets is not None else (
                list(plan.value) if plan.kind == "notes" else None
            ),
            f0_path=f0_path,
            out_wav=hf_wav,
            dry_run=dry_run,
            gpu=gpu,
        )
    except beautify.BeautifyError as exc:
        raise EditError(f"NSF-HiFiGAN 改旋律失败：{exc}") from exc
    timings["synthesize"] = round(time.time() - t0, 3)

    stats = dict(res.get("stats") or {})
    max_shift = float(stats.get("max_abs_shift_semitones") or 0.0)
    if max_shift > HIFIGAN_MAX_SHIFT_SEMITONES:
        note_msg = (
            f"实际最大音高改幅 {max_shift:.1f} 半音（超过 ±{HIFIGAN_MAX_SHIFT_SEMITONES:g} 推荐值），"
            "若听感偏电音可切换 SoulX 重唱引擎"
        )
        if note_msg not in warn:
            warn.append(note_msg)

    if dry_run:
        manifest = {
            "version": 1,
            "dry_run": True,
            "backend": "hifigan",
            "input": {"path": str(vocals_path.resolve()), "duration_s": round(base.duration, 4)},
            "interval": [round(start, 4), round(end, 4)],
            "plan": plan.describe(),
            "stats": stats,
            "warnings": warn,
            "timings_s": timings,
        }
        return MelodyEditResult(output=None, manifest=manifest, workdir=workdir, warnings=warn, dry_run=True)

    _progress("splice", 0.85, "对齐声道与防削波")
    t0 = time.time()
    gen_clip = audio.load(Path(res["audio_fixed"]), sr=base.sr)
    if len(gen_clip) != len(base):
        gen_clip = audio.pad_or_trim_to(gen_clip, len(base))
    if gen_clip.channels != base.channels:
        gen_clip = audio.to_channels(gen_clip, base.channels)

    # 严格保证区间外与原音频逐样本一致（区间内采用 HiFiGAN 已做余弦平滑拼回的波形）
    s0 = max(0, int(round(start * base.sr)))
    s1 = min(len(base), int(round(end * base.sr)))
    merged = base.samples.copy()
    merged[s0:s1] = gen_clip.samples[s0:s1]
    edited = Clip(merged, base.sr)
    timings["splice"] = round(time.time() - t0, 3)

    before = audio.peak_linear(edited)
    edited = audio.prevent_clipping(edited)
    if audio.peak_linear(edited) != before:
        warn.append(f"输出峰值 {20 * math.log10(before):+.2f} dBFS，已整体降增益")

    if out_path is None:
        out_path = workdir / "edited_vocals.wav"
    out_path = Path(out_path)
    _progress("save", 0.96, "写文件")
    audio.save(out_path, edited)

    f0_fixed_path = Path(res["f0_fixed"]) if res.get("f0_fixed") else None
    timings["total"] = round(time.time() - t_all, 3)
    manifest: dict[str, Any] = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": "hifigan",
        "input": {
            "path": str(vocals_path.resolve()),
            "sha256": _sha256(vocals_path),
            "duration_s": round(base.duration, 4),
            "sr": base.sr,
            "channels": base.channels,
        },
        "interval": [round(start, 4), round(end, 4)],
        "plan": plan.describe(),
        "model": {
            "name": "NSF-HiFiGAN",
            "env": str(beautify.resolve_env_python("stars") or ""),
        },
        "stats": stats,
        "splice": {"stretch_ratio": 1.0, "mode": "hifigan_local"},
        "output": {
            "path": str(out_path.resolve()),
            "sha256": _sha256(out_path),
            "duration_s": round(edited.duration, 4),
            "samples": len(edited),
        },
        "timings_s": timings,
        "warnings": warn,
        "artifacts": {
            "run_dir": str(workdir),
            "synthesis": str(res["audio_fixed"]),
            "f0_fixed": str(f0_fixed_path) if (f0_fixed_path and f0_fixed_path.is_file()) else None,
        },
    }
    if score_meta:
        manifest.update(score_meta)

    if run_id and title:
        entry = _make_index_entry(
            manifest, run_id=run_id, title=title, kind="melody",
            out_path=out_path, params=params, warnings=warn,
        )
        manifest["index"] = entry
        workspace.append_index(entry)

    if save_intermediates:
        (workdir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    _progress("done", 1.0, "完成")
    return MelodyEditResult(
        output=edited, manifest=manifest, output_path=out_path,
        workdir=workdir, warnings=warn,
    )


def _slot_rows(score, token_pitches: dict[int, int]) -> list[dict]:
    """音符槽明细，给界面的钢琴卷帘用。

    一个音节可能占多个槽（转音 / melisma），所以带上音节索引和文字，
    界面才能把同一音节的几个槽连起来画、也才知道哪些槽是转音。
    """
    from .melody import slot_indices

    tok_to_syl: dict[int, int] = {}
    for si, syl in enumerate(score.syllables):
        for tok in syl.token_indices:
            tok_to_syl[tok] = si

    rows = []
    for k, tok in enumerate(slot_indices(score)):
        si = tok_to_syl.get(tok)
        rows.append({
            "i": k,
            "tok": tok,
            "syl": si,
            "text": score.syllables[si].text if si is not None else "",
            "orig": score.token_pitches[tok],
            "new": token_pitches.get(tok, score.token_pitches[tok]),
        })
    return rows


@dataclass
class MelodyEditResult:
    output: Clip | None
    manifest: dict
    output_path: Path | None = None
    workdir: Path | None = None
    warnings: list[str] = field(default_factory=list)
    dry_run: bool = False


def _voiced_ratio(clip: Clip) -> float:
    """20ms 帧里能量高于 -40dBFS 的比例，用来挑「唱得比较满」的参考段。"""
    mono = np.abs(clip.samples).max(axis=1)
    frame = max(1, int(0.02 * clip.sr))
    n = len(mono) // frame
    if n == 0:
        return 0.0
    peaks = mono[: n * frame].reshape(n, frame).max(axis=1)
    return float((peaks > 10 ** (-40 / 20)).mean())


def pick_prompt_window(
    base: Clip,
    span: tuple[float, float],
    *,
    min_gap_s: float = 20.0,
    max_prompt_s: float = 10.0,
):
    """挑一段与编辑区间不重叠、且唱得较满的参考段（上限 10s，避免长选区时 prompt 过大）。

    自引用 prompt 会把局部旋律细节复制回来（实测：写 59→59 也抹不平转音），
    所以默认必须用独立段。
    """
    start, end = span
    length = min(max(3.0, end - start), max_prompt_s)
    cands = []
    if start - min_gap_s - length >= 0:
        cands.append((start - min_gap_s - length, start - min_gap_s))
    if end + min_gap_s + length <= base.duration:
        cands.append((end + min_gap_s, end + min_gap_s + length))
    # 长选区（如 30~60s）时如果 20s 间隔放不下，退一步允许 5s 间隔，仍然保持不重叠
    if not cands and min_gap_s > 5.0:
        gap = 5.0
        if start - gap - length >= 0:
            cands.append((start - gap - length, start - gap))
        if end + gap + length <= base.duration:
            cands.append((end + gap, end + gap + length))
    if not cands:
        return None
    return max(cands, key=lambda w: _voiced_ratio(audio.slice_clip(base, *w)))


def edit_melody(
    vocals_path: str | Path,
    start: float,
    end: float,
    plan: MelodyPlan,
    *,
    out_path: str | Path | None = None,
    workdir: str | Path | None = None,
    gpu: int | None = None,
    prompt_wav: str | Path | None = None,
    control: str = "score",
    fp16: bool = True,
    max_stretch: float = 0.05,
    max_jump: int = 7,
    dry_run: bool = False,
    force_reprocess: bool = False,
    save_intermediates: bool = True,
    backend: str | None = None,
    f0_path: str | Path | None = None,
    hifigan_max_shift: float = HIFIGAN_MAX_SHIFT_SEMITONES,
) -> MelodyEditResult:
    """把 [start, end) 的旋律换成 plan 描述的样子，歌词不动。

    Args:
        plan: MelodyPlan（transpose / invert / retrograde / notes）
        backend: "hifigan"（移调/指定音符默认，NSF-HiFiGAN 快速高保真，支持任意时长）
                 | "soulx"（轮廓反转/倒序默认，SoulX-SVS 重唱，支持 2–60s）
                 | None（按 plan.kind 自动选择默认引擎）
        f0_path: 可选已有 RMVPE f0.npy 路径，HiFiGAN 路径可直接复用省去 F0 提取。
        prompt_wav: SoulX 音色参考。
        dry_run: 只算不合成，返回音高变化表。
    """
    from . import beautify
    from .backends import soulx_svs
    from .melody import (
        MelodyError,
        apply_plan,
        check_range,
        jump_warnings,
        n_slots,
        slot_indices,
        summarise,
    )
    from .score import load_score, pitch_range, write_metadata

    vocals_path = Path(vocals_path)
    if not vocals_path.exists():
        raise EditError(f"输入音频不存在：{vocals_path}")

    req_backend = (
        str(backend).strip().lower()
        if (backend is not None and str(backend).strip())
        else default_melody_backend(plan.kind)
    )
    if req_backend not in MELODY_BACKENDS:
        raise EditError(f"不支持的改旋律引擎：{backend!r}（可选：{MELODY_BACKENDS}）")

    timings: dict[str, float] = {}
    t_all = time.time()

    _progress("load", 0.02, "读入音频")
    t0 = time.time()
    base = audio.load(vocals_path, sr=DEFAULT_SR)
    timings["load"] = round(time.time() - t0, 3)

    start_f, end_f = float(start), float(end)
    if start_f < 0 or end_f <= start_f or end_f > base.duration + 0.05:
        raise EditError(f"区间不合法：[{start_f:.2f}, {end_f:.2f}]s（总时长 {base.duration:.2f}s）")
    end_f = min(end_f, float(base.duration))
    span_s = end_f - start_f

    hifigan_ready = len(beautify.check_ready()) == 0
    soulx_ready = len(soulx_svs.check_ready()) == 0
    f0_cand = Path(f0_path) if f0_path is not None and Path(f0_path).is_file() else None

    params = {
        "plan": {"kind": plan.kind, "value": plan.value},
        "control": control,
        "fp16": fp16,
        "backend": req_backend,
    }
    workdir, run_id, title = _prepare_run(
        vocals_path, "melody", (start_f, end_f), params, workdir=workdir,
    )

    # ------------------------------------------------------------------
    # 默认 NSF-HiFiGAN 直通：省掉 SoulX 预处理（10~60s）与扩散推理，44.1k 滑窗分块合成
    # ------------------------------------------------------------------
    if req_backend == "hifigan":
        if not hifigan_ready:
            raise EditError("改旋律默认使用 NSF-HiFiGAN，但 envs/stars 环境或权重未就绪。")
        # 仅 identity --dry-run（只抽谱面看音符槽）与 2-60s 且 SoulX 就绪时的 notes 模式才需读 SoulX 谱面
        need_score_for_notes = (
            plan.kind == "notes"
            and not dry_run
            and soulx_ready
            and (MIN_INTERVAL_S <= span_s <= MAX_MELODY_SOULX_S)
        )
        need_score_only = dry_run and plan.kind == "identity"
        if not need_score_for_notes and not need_score_only:
            if span_s < 0.08:
                raise EditError(f"选区过短（{span_s:.3f}s），至少需要 0.08 秒。")
            _, route_warn = choose_melody_backend(
                plan,
                backend="hifigan",
                span_s=span_s,
                hifigan_ready=hifigan_ready,
                soulx_ready=soulx_ready,
                hifigan_max_shift=hifigan_max_shift,
            )
            return _run_hifigan_melody(
                vocals_path=vocals_path,
                base=base,
                start=start_f,
                end=end_f,
                plan=plan,
                workdir=workdir,
                run_id=run_id,
                title=title,
                params=params,
                out_path=out_path,
                gpu=gpu,
                f0_path=f0_cand,
                note_targets=None,
                dry_run=dry_run,
                save_intermediates=save_intermediates,
                t_all=t_all,
                timings=timings,
                warn=list(route_warn),
            )
    else:
        if not soulx_ready:
            raise EditError("指定了 SoulX 引擎，但 envs/soulx 环境或权重未就绪。")

    # 需要 SoulX 谱面（soulx 引擎 / identity dry_run / notes 获取槽位边界），支持 2–60s
    start, end = validate_interval(
        start_f, end_f, audio_duration=base.duration,
        min_s=MIN_INTERVAL_S, max_s=MAX_MELODY_SOULX_S,
    )

    # 1) 切出要改的片段。segment.wav 同时是缓存键，所以总是落盘
    _progress("slice", 0.05, f"切出 {start:.2f}–{end:.2f}s")
    t0 = time.time()
    segment = audio.slice_clip(base, start, end)
    seg_path = workdir / "segment.wav"
    audio.save(seg_path, segment)
    timings["slice"] = round(time.time() - t0, 3)

    # 2) 谱。按片段内容寻址，放在 outputs/cache/pre/ 下跨 run 复用
    pre_dir = workspace.cache_dir("pre", seg_path)
    meta_path = pre_dir / "metadata.json"
    t0 = time.time()
    if meta_path.is_file() and not force_reprocess:
        log.info("复用已有谱：%s", meta_path)
        _progress("preprocess", 0.12, "复用已有谱面")
    else:
        _progress("preprocess", 0.08, "提取谱面（ASR 对齐 + 音高）")
        soulx_svs.preprocess(seg_path, pre_dir, gpu=gpu)
    timings["preprocess"] = round(time.time() - t0, 3)
    _progress("plan", 0.38, "计算新音高")

    score = load_score(meta_path)
    if not score.syllables:
        raise EditError(
            "这段没有识别出有效音节（音高全是 0，可能是气声或纯静音）。"
            "换个区间再试。"
        )
    orig_pitches = [s.pitch for s in score.syllables]

    # 3) 算新音高
    token_pitches = apply_plan(plan, score)
    new_pitches = []
    for syl in score.syllables:
        idx = syl.token_indices[0]
        new_pitches.append(token_pitches.get(idx, syl.pitch))

    lo, hi = pitch_range(score)
    try:
        check_range(new_pitches, lo=lo, hi=hi)
    except MelodyError as exc:
        raise EditError(f"{exc}\n（当前操作：{plan.describe()}）") from exc

    stats = summarise(orig_pitches, new_pitches)
    log.info("旋律：%s | 音节 %d | 中位 %s → %s",
             plan.describe(), len(orig_pitches),
             stats["orig_median"], stats["new_median"])

    warn: list[str] = []
    warn.extend(jump_warnings(score, token_pitches, threshold=max_jump))

    n_syl = len(score.syllables)
    n_slot = n_slots(score)
    melisma = sum(1 for s in score.syllables if len(s.token_indices) > 1)

    if dry_run:
        manifest = {
            "version": 1,
            "dry_run": True,
            "input": {"path": str(vocals_path.resolve()), "duration_s": round(base.duration, 4)},
            "interval": [round(start, 4), round(end, 4)],
            "plan": plan.describe(),
            "n_syllables": n_syl,
            "n_slots": n_slot,
            "melisma_syllables": melisma,
            "syllables": [
                {"i": i, "text": s.text, "orig": p, "new": n}
                for i, (s, p, n) in enumerate(zip(score.syllables, orig_pitches, new_pitches))
            ],
            "slots": _slot_rows(score, token_pitches),
            "stats": stats,
            "warnings": warn,
            "timings_s": timings,
        }
        if save_intermediates:
            (workdir / "melody_plan.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        return MelodyEditResult(output=None, manifest=manifest, workdir=workdir, dry_run=True)

    # 若 notes / 谱面模式下实际最大偏移在 HiFiGAN 推荐范围内（或用户强制 hifigan），
    # 直接利用谱面音符槽的精确时间边界走 NSF-HiFiGAN，跳过 SoulX prompt 预处理与扩散推理！
    slot_rows = _slot_rows(score, token_pitches)
    actual_max_shift = max((abs(int(r["new"]) - int(r["orig"])) for r in slot_rows), default=0)
    chosen_after_score, post_warn = choose_melody_backend(
        plan,
        backend=req_backend,
        span_s=end - start,
        max_abs_shift=float(actual_max_shift),
        hifigan_ready=hifigan_ready,
        soulx_ready=soulx_ready,
        hifigan_max_shift=hifigan_max_shift,
    )
    if chosen_after_score == "hifigan":
        note_targets = _score_note_targets(score, token_pitches, offset_sec=start)
        return _run_hifigan_melody(
            vocals_path=vocals_path,
            base=base,
            start=start,
            end=end,
            plan=MelodyPlan.notes([r["new"] for r in slot_rows]) if plan.kind == "notes" else plan,
            workdir=workdir,
            run_id=run_id,
            title=title,
            params=params,
            out_path=out_path,
            gpu=gpu,
            f0_path=f0_cand,
            note_targets=note_targets,
            dry_run=False,
            save_intermediates=save_intermediates,
            t_all=t_all,
            timings=timings,
            warn=[*warn, *post_warn],
            score_meta={
                "n_syllables": n_syl,
                "n_slots": n_slot,
                "melisma_syllables": melisma,
                "syllables": [
                    {"i": i, "text": s.text, "orig": p, "new": n}
                    for i, (s, p, n) in enumerate(zip(score.syllables, orig_pitches, new_pitches))
                ],
                "slots": slot_rows,
                "pitch_range": {"lo": round(lo, 2), "hi": round(hi, 2)},
            },
        )

    # 4) 写回谱
    target_seg = score.with_token_pitches(token_pitches)
    target_path = write_metadata([target_seg], workdir / "target.json")

    # 5) prompt：默认自动挑一段独立音频
    prompt_info: dict = {}
    if prompt_wav is not None:
        prompt_audio = Path(prompt_wav)
        prompt_pre = workspace.cache_dir("pre", prompt_audio)
        if (prompt_pre / "metadata.json").is_file() and not force_reprocess:
            prompt_meta = prompt_pre / "metadata.json"
        else:
            soulx_svs.preprocess(prompt_audio, prompt_pre, gpu=gpu)
            prompt_meta = prompt_pre / "metadata.json"
        prompt_info = {"mode": "manual", "path": str(prompt_audio.resolve())}
    else:
        win = pick_prompt_window(base, (start, end))
        if win is None:
            prompt_audio, prompt_meta = seg_path, meta_path
            prompt_pre = pre_dir
            prompt_info = {"mode": "self", "reason": "找不到不重叠的参考段"}
            warn.append("没有可用的独立参考段，退回自引用 prompt；局部旋律改动可能被复制覆盖")
        else:
            prompt_audio = workdir / "prompt.wav"
            if not prompt_audio.exists() or force_reprocess:
                audio.save(prompt_audio, audio.slice_clip(base, *win))
            prompt_pre = workspace.cache_dir("pre", prompt_audio)
            if (prompt_pre / "metadata.json").is_file() and not force_reprocess:
                prompt_meta = prompt_pre / "metadata.json"
            else:
                soulx_svs.preprocess(prompt_audio, prompt_pre, gpu=gpu)
                prompt_meta = prompt_pre / "metadata.json"
            prompt_info = {
                "mode": "auto",
                "window": [round(win[0], 3), round(win[1], 3)],
                "path": str(prompt_audio.resolve()),
            }

    # 6) 合成
    _progress("synthesize", 0.50, "SVS 合成中")
    t0 = time.time()
    gen = soulx_svs.synthesize(
        target_path, prompt_audio, prompt_meta, workdir / "svs",
        gpu=gpu, control=control, fp16=fp16,
    )
    timings["synthesize"] = round(time.time() - t0, 3)

    # 7) 拼回
    _progress("splice", 0.90, "适配时长并拼回")
    t0 = time.time()
    if gen.audio.channels != base.channels:
        gen_audio = audio.to_channels(gen.audio, base.channels)
    else:
        gen_audio = gen.audio
    edited, splice_report = audio.replace_region(
        base, start, end, gen_audio, max_stretch=max_stretch,
    )
    timings["splice"] = round(time.time() - t0, 3)

    if len(edited) != len(base):
        raise EditError(f"内部错误：输出长度 {len(edited)} != 输入 {len(base)}")
    if not audio.assert_outside_unchanged(base, edited, start, end):
        raise EditError("内部错误：区间外样本被改动了")

    before = audio.peak_linear(edited)
    edited = audio.prevent_clipping(edited)
    if audio.peak_linear(edited) != before:
        warn.append(f"输出峰值 {20 * math.log10(before):+.2f} dBFS，已整体降增益")

    if out_path is None:
        out_path = workdir / "edited_vocals.wav"
    out_path = Path(out_path)
    _progress("save", 0.96, "写文件")
    audio.save(out_path, edited)

    timings["total"] = round(time.time() - t_all, 3)
    manifest = {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": "soulx",
        "input": {
            "path": str(vocals_path.resolve()),
            "sha256": _sha256(vocals_path),
            "duration_s": round(base.duration, 4),
            "sr": base.sr,
            "channels": base.channels,
        },
        "interval": [round(start, 4), round(end, 4)],
        "plan": plan.describe(),
        "model": {
            "name": "SoulX-Singer-SVS",
            "env": str(soulx_svs.ENV_PYTHON),
            "env_lock_sha256": _file_fingerprint(
                soulx_svs.ENV_PYTHON.parents[1] / "requirements.lock.txt"
            ),
            "control": control,
            "fp16": fp16,
        },
        "prompt": prompt_info,
        "n_syllables": n_syl,
        "n_slots": n_slot,
        "melisma_syllables": melisma,
        "syllables": [
            {"i": i, "text": s.text, "orig": p, "new": n}
            for i, (s, p, n) in enumerate(zip(score.syllables, orig_pitches, new_pitches))
        ],
        "slots": _slot_rows(score, token_pitches),
        "stats": stats,
        "pitch_range": {"lo": round(lo, 2), "hi": round(hi, 2)},
        "splice": splice_report,
        "output": {
            "path": str(out_path.resolve()),
            "sha256": _sha256(out_path),
            "duration_s": round(edited.duration, 4),
            "samples": len(edited),
        },
        "timings_s": timings,
        "warnings": warn,
        "artifacts": {
            "run_dir": str(workdir),
            "segment": str(seg_path),
            "pre": str(pre_dir),
            "prompt_pre": str(prompt_pre),
            "target": str(target_path),
            "synthesis": str(gen.path),
        },
    }

    if run_id and title:
        entry = _make_index_entry(
            manifest, run_id=run_id, title=title, kind="melody",
            out_path=out_path, params=params, warnings=warn,
        )
        manifest["index"] = entry
        workspace.append_index(entry)

    if save_intermediates:
        (workdir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    _progress("done", 1.0, "完成")
    return MelodyEditResult(
        output=edited, manifest=manifest, output_path=out_path,
        workdir=workdir, warnings=warn,
    )
