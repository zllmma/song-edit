"""健康检查、歌曲生命周期、分析/美化/改旋律/任务轮询与谱面/音频导出路由。"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from ... import beautify, pipeline
from ...agent import describe as agent_describe
from .. import versions as versions_store
from ..studio import parse_bpm, parse_multipart_form, parse_time_signature
from .models import (
    MAX_UPLOAD_BYTES,
    AnalyzeBody,
    FixBody,
    MelodyBody,
    MixParamsBody,
    StretchBody,
    TechniqueBody,
    UpdateSegmentsBody,
    _get_gpu_coordinator,
    _get_studio,
    _parse_detect_mode,
    _song_or_404,
)

router = APIRouter()


# ------------------------------------------------------------------
# 健康检查
# ------------------------------------------------------------------
@router.get("/api/health")
async def health(request: Request) -> Dict[str, Any]:
    gpu_coordinator = _get_gpu_coordinator(request)
    gpu = gpu_coordinator.status()
    return {
        "status": "ok",
        "gpu_busy": bool(gpu["busy"]),
        "gpu_has_free": not bool(gpu["busy"]),
        "gpu_holder": gpu["holder"],
        "gpu_queued": int(gpu["queued"]),
        "upload_busy": False,
        "agent": agent_describe(),
        "beautify_problems": beautify.check_ready(),
    }


# ------------------------------------------------------------------
# 歌曲管理（UploadView）
# ------------------------------------------------------------------
@router.get("/api/songs")
async def list_songs(request: Request) -> List[Dict[str, Any]]:
    studio = _get_studio(request)
    return studio.list_songs()


@router.post("/api/songs")
async def upload_song(request: Request) -> Dict[str, str]:
    studio = _get_studio(request)
    body = await request.body()
    if len(body) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"文件过大，超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB 上限")
    fields, files = parse_multipart_form(request.headers.get("content-type", ""), body)
    file_item = files.get("file")
    if file_item is None:
        raise HTTPException(400, "缺少音频文件字段 file")
    filename, payload = file_item
    if not payload:
        raise HTTPException(400, "上传的音频文件为空")
    try:
        bpm = parse_bpm(fields.get("bpm"))
        ts = parse_time_signature(fields.get("time_signature"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    song_id = studio.create_song_bytes(filename, payload, bpm=bpm, time_signature=ts)
    return {"song_id": song_id}


@router.post("/api/songs/demo")
async def create_demo(request: Request) -> Dict[str, str]:
    studio = _get_studio(request)
    body = await request.body()
    fields, _ = (
        parse_multipart_form(request.headers.get("content-type", ""), body) if body else ({}, {})
    )
    try:
        bpm = parse_bpm(fields.get("bpm"))
        ts = parse_time_signature(fields.get("time_signature"))
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        song_id = studio.create_demo_song(bpm=bpm, time_signature=ts)
    except FileNotFoundError as exc:
        raise HTTPException(500, str(exc)) from exc
    return {"song_id": song_id}


@router.get("/api/songs/{song_id}")
async def get_song(song_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    return studio.song_summary_payload(song)


@router.delete("/api/songs/{song_id}")
async def delete_song(song_id: str, request: Request) -> Response:
    studio = _get_studio(request)
    try:
        ok = studio.delete_song(song_id)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    if not ok:
        raise HTTPException(404, "song not found")
    return Response(status_code=204)


# ------------------------------------------------------------------
# 处理 / 分析 / 修复 / 任务轮询
# ------------------------------------------------------------------
@router.post("/api/songs/{song_id}/process")
async def process_song(song_id: str, request: Request) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    return {"job_id": studio.start_process(song_id)}


@router.post("/api/songs/{song_id}/analyze")
async def analyze_song(
    song_id: str,
    request: Request,
    body: Optional[AnalyzeBody] = None,
) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    mode = _parse_detect_mode(None if body is None else body.detect)
    return {"job_id": studio.start_analyze(song_id, mode)}


@router.post("/api/songs/{song_id}/fix")
async def fix_song(song_id: str, body: FixBody, request: Request) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    return {"job_id": studio.start_fix(song_id, body.issue_ids, revert=False)}


@router.post("/api/songs/{song_id}/unfix")
async def unfix_song(song_id: str, body: FixBody, request: Request) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    return {"job_id": studio.start_fix(song_id, body.issue_ids, revert=True)}


@router.post("/api/songs/{song_id}/technique")
async def technique_song(
    song_id: str,
    body: TechniqueBody,
    request: Request,
) -> Dict[str, str]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    duration = float(song.get("duration") or 0.0)
    if body.start < 0 or body.end <= body.start + 0.05:
        raise HTTPException(400, "选区范围无效（至少需要 0.05 秒）")
    if duration > 0 and body.start >= duration:
        raise HTTPException(400, "选区起点超出音频总长")
    tech = body.technique.strip().lower()
    if tech not in beautify.TECHNIQUE_DEFAULT_MODES:
        raise HTTPException(400, f"不支持的技巧类型：{body.technique}")
    resolved_mode = (body.mode or beautify.TECHNIQUE_DEFAULT_MODES[tech]).strip().lower()
    if (tech, resolved_mode) not in beautify.TECHNIQUE_LABELS:
        raise HTTPException(400, f"技巧 {tech} 不支持模式：{resolved_mode}")
    job_id = studio.start_technique(
        song_id,
        start=body.start,
        end=min(body.end, duration) if duration > 0 else body.end,
        technique=tech,
        mode=resolved_mode,
        strength=body.strength,
        rate_hz=body.rate_hz,
        semitones=body.semitones,
    )
    return {"job_id": job_id}


@router.post("/api/songs/{song_id}/stretch")
async def stretch_song(
    song_id: str,
    body: StretchBody,
    request: Request,
) -> Dict[str, str]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    duration = float(song.get("duration") or 0.0)
    if body.start < 0 or body.end <= body.start + 0.05:
        raise HTTPException(400, "选区范围无效（至少需要 0.05 秒）")
    if duration > 0 and body.start >= duration:
        raise HTTPException(400, "选区起点超出音频总长")
    bpm = float(body.bpm or song.get("bpm") or 120.0)
    delta_sec = body.delta_sec
    if delta_sec is None:
        if body.delta_beats is None:
            raise HTTPException(400, "请提供 delta_beats 或 delta_sec")
        delta_sec = float(body.delta_beats) * (60.0 / max(30.0, bpm))
    if abs(delta_sec) < 0.02:
        raise HTTPException(400, "伸缩变化量过小（至少 ±0.02 秒）")
    end_clamped = min(body.end, duration) if duration > 0 else body.end
    orig_dur = end_clamped - body.start
    new_dur = orig_dur + delta_sec
    min_dur = max(0.05, orig_dur * 0.25)
    max_dur = orig_dur * 5.0
    if new_dur < min_dur or new_dur > max_dur:
        raise HTTPException(
            400,
            f"目标时长 {new_dur:.2f}s 超出允许范围 [{min_dur:.2f}s, {max_dur:.2f}s]（0.25x–5.0x）",
        )
    job_id = studio.start_stretch(
        song_id,
        start=body.start,
        end=end_clamped,
        delta_sec=delta_sec,
        delta_beats=body.delta_beats,
        sync_accompaniment=body.sync_accompaniment,
        protect_consonant=body.protect_consonant,
        word_text=body.word_text,
    )
    return {"job_id": job_id}


@router.post("/api/songs/{song_id}/melody")
async def melody_song(
    song_id: str,
    body: MelodyBody,
    request: Request,
) -> Dict[str, str]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    duration = float(song.get("duration") or 0.0)
    if body.start < 0 or body.end <= body.start + 0.08:
        raise HTTPException(400, "选区范围无效（至少需要 0.08 秒）")
    if duration > 0 and body.start >= duration:
        raise HTTPException(400, "选区起点超出音频总长")
    mode = str(body.mode or "").strip().lower()
    if mode not in ("transpose", "invert", "retrograde", "notes"):
        raise HTTPException(400, f"不支持的改旋律模式：{body.mode}")
    backend = str(body.backend or pipeline.default_melody_backend(mode)).strip().lower()
    if backend not in ("hifigan", "soulx"):
        raise HTTPException(400, f"不支持的改旋律引擎：{body.backend}")
    if mode == "transpose":
        if body.transpose is None or int(body.transpose) == 0:
            raise HTTPException(400, "移调半音数不能为 0")
    elif mode == "notes":
        if not body.notes:
            raise HTTPException(400, "notes 模式必须提供目标音高列表")
    end_clamped = min(body.end, duration) if duration > 0 else body.end
    span = end_clamped - body.start
    if backend == "soulx" and not (2.0 <= span <= 60.0):
        raise HTTPException(
            400,
            f"SoulX 引擎仅支持 2–60 秒选区（当前 {span:.2f}s），请调整区间或切换到快速 HiFiGAN 引擎",
        )
    job_id = studio.start_melody(
        song_id,
        start=body.start,
        end=end_clamped,
        mode=mode,
        transpose=body.transpose,
        notes=body.notes,
        backend=backend,
    )
    return {"job_id": job_id}


@router.get("/api/jobs/{job_id}")
async def get_job(job_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    job = studio.jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return {k: v for k, v in job.items() if not k.startswith("_") and k != "plan"}


@router.post("/api/jobs/{job_id}/cancel")
async def cancel_job(job_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    res = await run_in_threadpool(studio.cancel_job, job_id)
    if res is None:
        raise HTTPException(404, "job not found")
    return res


# ------------------------------------------------------------------
# 谱面 / 音频 / 分轨数据（EditorView）
# ------------------------------------------------------------------
@router.get("/api/songs/{song_id}/segments")
async def get_segments(
    song_id: str,
    request: Request,
    variant: str = "orig",
    run_id: Optional[str] = None,
) -> List[Dict[str, Any]]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    work = Path(song["work_dir"])
    if variant == "fixed" and run_id:
        try:
            path = versions_store.artifact_path(work, run_id, "result/editor.json")
            ed = json.loads(path.read_text(encoding="utf-8"))
            return ed.get("sentencesFixed") or []
        except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
            raise HTTPException(404, "repair run unavailable") from exc
    if variant == "fixed":
        return song.get("sentencesFixed") or []
    if "sentences" not in song:
        raise HTTPException(404, "not processed")
    return song.get("sentencesOrig") or song.get("sentences") or []


@router.patch("/api/songs/{song_id}/segments")
async def update_segments(
    song_id: str,
    body: UpdateSegmentsBody,
    request: Request,
) -> List[Dict[str, Any]]:
    studio = _get_studio(request)
    if not body.updates:
        raise HTTPException(400, "updates 不能为空")
    try:
        return studio.update_word_timings(
            song_id,
            variant=body.variant,
            updates=[u.model_dump() for u in body.updates],
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, "song not found") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/api/songs/{song_id}/notes")
async def get_notes(song_id: str, request: Request) -> List[Dict[str, Any]]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    if "notes" not in song:
        raise HTTPException(404, "not processed")
    return song["notes"]


@router.get("/api/songs/{song_id}/f0")
async def get_f0(
    song_id: str,
    request: Request,
    variant: str = "orig",
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    work = Path(song["work_dir"])
    hop = float((song.get("f0Orig") or {}).get("hopSec") or beautify.HOP_SEC)
    if variant == "fixed" and run_id:
        try:
            path = versions_store.artifact_path(work, run_id, "result/f0.npy")
            hz = np.load(path, allow_pickle=False).astype(float).tolist()
            return {"hopSec": hop, "hz": hz}
        except (FileNotFoundError, OSError, ValueError) as exc:
            # 某些版本（如纯混音）未改 F0 时退回 orig
            if "f0Orig" in song:
                return song["f0Orig"]
            raise HTTPException(404, "repair run unavailable") from exc
    key = "f0Fixed" if variant == "fixed" else "f0Orig"
    if key not in song:
        if key == "f0Fixed" and "f0Orig" in song:
            return song["f0Orig"]
        raise HTTPException(404, "not processed")
    return song[key]


@router.get("/api/songs/{song_id}/waveform")
async def get_waveform(song_id: str, request: Request) -> List[float]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    if "waveform" not in song:
        raise HTTPException(404, "not processed")
    return song["waveform"]


@router.get("/api/songs/{song_id}/mel")
async def get_mel(
    song_id: str,
    request: Request,
    variant: str = "orig",
    run_id: Optional[str] = None,
) -> Dict[str, Any]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    work = Path(song["work_dir"])
    if variant == "fixed" and run_id:
        try:
            path = versions_store.artifact_path(work, run_id, "result/mel_u8.json")
            return json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, OSError, json.JSONDecodeError):
            return {"hopSec": 0, "nMels": 0, "cols": 0, "data": "", "encoding": "u8"}
    if variant == "fixed":
        fixed_path = work / "mel_fixed_u8.json"
        if fixed_path.is_file():
            payload = json.loads(fixed_path.read_text(encoding="utf-8"))
            song["melFixed"] = payload
            return payload
        return {"hopSec": 0, "nMels": 0, "cols": 0, "data": "", "encoding": "u8"}
    mel = song.get("mel")
    if not mel and (work / "mel_u8.json").is_file():
        mel = json.loads((work / "mel_u8.json").read_text(encoding="utf-8"))
        song["mel"] = mel
    if not mel:
        raise HTTPException(404, "mel not available")
    return mel


@router.get("/api/songs/{song_id}/issues")
async def get_issues(song_id: str, request: Request) -> List[Dict[str, Any]]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    return song.get("issues") or []


@router.get("/api/songs/{song_id}/audio")
async def get_audio(
    song_id: str,
    request: Request,
    variant: str = "orig",
    run_id: Optional[str] = None,
) -> FileResponse:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    work = Path(song["work_dir"])
    if variant == "vocals_fixed":
        try:
            voc, _ = studio.resolve_version_stems(song, run_id=run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, "vocals unavailable") from exc
        if not voc.is_file():
            raise HTTPException(404, "vocals unavailable")
        return FileResponse(voc, media_type="audio/wav", filename=voc.name)
    if variant == "accomp_fixed":
        try:
            _, acc = studio.resolve_version_stems(song, run_id=run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, "accompaniment unavailable") from exc
        if acc is None or not acc.is_file():
            raise HTTPException(404, "accompaniment unavailable")
        return FileResponse(acc, media_type="audio/wav", filename=acc.name)
    if variant == "fixed" and run_id:
        for rel in ("result/audio.wav", "result/vocals.wav"):
            try:
                fixed = versions_store.artifact_path(work, run_id, rel)
                return FileResponse(fixed, media_type="audio/wav", filename=fixed.name)
            except FileNotFoundError:
                continue
        raise HTTPException(404, "repair run audio unavailable")
    if variant == "fixed":
        for cand in (work / "audio_fixed.wav", work / "vocals_fixed.wav"):
            if cand.is_file():
                return FileResponse(cand, media_type="audio/wav", filename=cand.name)
        raise HTTPException(404, "fixed audio unavailable")
    wav_path = Path(song.get("wav_path") or "")
    if not wav_path.is_file():
        raise HTTPException(404, "audio missing")
    return FileResponse(wav_path, media_type="audio/wav", filename=wav_path.name)


@router.post("/api/songs/{song_id}/mix-params")
async def update_mix_params(
    song_id: str,
    body: MixParamsBody,
    request: Request,
) -> Dict[str, float]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    return studio.set_mix_params(song_id, body.vocal_gain, body.accomp_gain)


@router.get("/api/songs/{song_id}/export")
async def export_song(
    song_id: str,
    request: Request,
    run_id: Optional[str] = None,
    vocal_gain: Optional[float] = None,
    accomp_gain: Optional[float] = None,
) -> FileResponse:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    try:
        out_wav = await asyncio.to_thread(
            studio.export_mix,
            song_id,
            run_id=run_id,
            vocal_gain=vocal_gain,
            accomp_gain=accomp_gain,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"导出失败：{exc}") from exc
    base = str(song.get("name") or song_id).strip() or song_id
    suffix = f"_{run_id[:8]}" if run_id else ""
    return FileResponse(out_wav, media_type="audio/wav", filename=f"{base}{suffix}_export.wav")
