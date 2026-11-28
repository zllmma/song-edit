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
# 改旋律（SoulX-SVS）
# ==========================================================================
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

    pitches = score.token_pitches
    try:
        durations = [float(d) for d in score.segment.get("duration", "").split()]
    except ValueError:
        durations = []
    timing = {}
    if len(durations) == len(pitches) and all(math.isfinite(d) and d >= 0 for d in durations):
        start = 0.0
        for tok, duration in enumerate(durations):
            timing[tok] = {"start_s": round(start, 4), "duration_s": round(duration, 4)}
            start += duration

    rows = []
    for k, tok in enumerate(slot_indices(score)):
        si = tok_to_syl.get(tok)
        rows.append({
            "i": k,
            "tok": tok,
            "syl": si,
            "text": score.syllables[si].text if si is not None else "",
            "orig": pitches[tok],
            "new": token_pitches.get(tok, pitches[tok]),
            **timing.get(tok, {}),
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


def pick_prompt_window(base: Clip, span: tuple[float, float], *, min_gap_s: float = 20.0):
    """挑一段与编辑区间不重叠、且唱得较满的参考段。

    自引用 prompt 会把局部旋律细节复制回来（实测：写 59→59 也抹不平转音），
    所以默认必须用独立段。
    """
    start, end = span
    length = end - start
    cands = []
    if start - min_gap_s - length >= 0:
        cands.append((start - min_gap_s - length, start - min_gap_s))
    if end + min_gap_s + length <= base.duration:
        cands.append((end + min_gap_s, end + min_gap_s + length))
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
) -> MelodyEditResult:
    """把 [start, end) 的旋律换成 plan 描述的样子，歌词不动。

    Args:
        plan: MelodyPlan（transpose / invert / retrograde / notes）
        prompt_wav: 音色参考。默认用被编辑的片段自己——实验表明不会复制内容，
                    而且音色天然连续；需要换音色时再指定。
        dry_run: 只算不合成，返回音高变化表。
    """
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

    timings: dict[str, float] = {}
    t_all = time.time()

    _progress("load", 0.02, "读入音频")
    t0 = time.time()
    base = audio.load(vocals_path, sr=DEFAULT_SR)
    timings["load"] = round(time.time() - t0, 3)
    start, end = validate_interval(start, end, audio_duration=base.duration)

    params = {
        "plan": {"kind": plan.kind, "value": plan.value},
        "control": control,
        "fp16": fp16,
    }
    workdir, run_id, title = _prepare_run(
        vocals_path, "melody", (start, end), params, workdir=workdir,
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
