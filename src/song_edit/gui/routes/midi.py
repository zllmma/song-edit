"""分轨音频与 MIDI 读写 / 预听 / 渲染路由。"""
from __future__ import annotations

import asyncio
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from ... import midi_synth
from .models import (
    PreviewMidiBody,
    RenderMidiBody,
    SaveStemMidiBody,
    _get_studio,
    _song_or_404,
)

router = APIRouter()


@router.get("/api/songs/{song_id}/stems/{stem_id}")
async def get_stem(
    song_id: str,
    stem_id: str,
    request: Request,
    variant: str = "orig",
) -> FileResponse:
    studio = _get_studio(request)
    path = studio.stem_file(song_id, stem_id, variant=variant)
    if path is None:
        raise HTTPException(404, "stem not found")
    return FileResponse(path, media_type="audio/wav", filename=path.name)


@router.get("/api/songs/{song_id}/stems/{stem_id}/midi")
async def get_stem_midi(
    song_id: str,
    stem_id: str,
    request: Request,
    variant: str = "orig",
) -> Dict[str, Any]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    data = await asyncio.to_thread(studio.get_stem_midi, song_id, stem_id, variant=variant)
    if data is None:
        raise HTTPException(404, "stem midi not available")
    return data


@router.get("/api/midi/instruments")
async def list_midi_instruments() -> Dict[str, Any]:
    return midi_synth.describe_capabilities()


@router.post("/api/midi/preview")
async def preview_midi_endpoint(body: PreviewMidiBody) -> Response:
    inst = str(body.instrument or "piano").strip().lower()
    if inst not in midi_synth.INSTRUMENTS:
        raise HTTPException(400, f"不支持的乐器：{body.instrument}")
    if not body.notes:
        raise HTTPException(400, "预听音符不能为空")
    if body.end is not None and body.end <= body.start:
        raise HTTPException(400, "预听区间无效：end 必须大于 start")
    try:
        wav_bytes, meta = await asyncio.to_thread(
            midi_synth.render_midi_preview_wav,
            [n.model_dump() for n in body.notes],
            instrument=inst,
            start=body.start,
            end=body.end,
            reverb=body.reverb,
        )
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Midi-Engine": str(meta.get("engine") or "unknown"),
            "X-Midi-Fx-Engine": str(meta.get("fx_engine") or "unknown"),
            "Cache-Control": "no-store",
        },
    )


@router.put("/api/songs/{song_id}/stems/{stem_id}/midi")
async def save_stem_midi_endpoint(
    song_id: str,
    stem_id: str,
    body: SaveStemMidiBody,
    request: Request,
    variant: str = "orig",
) -> Dict[str, Any]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    try:
        return studio.save_stem_midi(
            song_id,
            stem_id,
            [n.model_dump() for n in body.notes],
            instrument=body.instrument,
            variant=variant,
        )
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/api/songs/{song_id}/midi/render")
async def render_midi_endpoint(
    song_id: str,
    body: RenderMidiBody,
    request: Request,
) -> Dict[str, str]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    if studio.accompaniment_path(song) is None:
        raise HTTPException(400, "当前歌曲尚未分离伴奏分轨，无法渲染伴奏 MIDI")
    if body.pattern and body.pattern.strip().lower() not in midi_synth.PATTERNS:
        raise HTTPException(400, f"不支持的织体模板：{body.pattern}")
    inst = midi_synth.resolve_instrument(body.instrument, pattern=body.pattern)
    blend = str(body.blend_mode or "layer").strip().lower()
    if blend not in midi_synth.BLEND_MODES:
        raise HTTPException(400, f"不支持的融合模式：{body.blend_mode}")
    if not body.pattern and not body.notes:
        raise HTTPException(400, "请提供 notes 音符数组或选择自动编配 pattern")
    notes_payload = [n.model_dump() for n in body.notes] if body.notes is not None else None
    job_id = studio.start_midi_edit(
        song_id,
        instrument=inst,
        notes=notes_payload,
        pattern=body.pattern,
        start=body.start,
        end=body.end,
        stem_id=body.stem_id,
        blend_mode=blend,
        gain_db=body.gain_db,
        reverb=body.reverb,
    )
    return {"job_id": job_id}


@router.get("/api/songs/{song_id}/stems/{stem_id}/midi/download")
async def download_stem_midi(
    song_id: str,
    stem_id: str,
    request: Request,
    variant: str = "orig",
) -> FileResponse:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    path = await asyncio.to_thread(
        studio.stem_midi_download_path,
        song_id,
        stem_id,
        variant=variant,
    )
    if path is None:
        raise HTTPException(404, "stem midi file not found")
    fname = f"{song.get('name') or song_id}_{stem_id}.mid"
    return FileResponse(path, media_type="audio/midi", filename=fname)
