"""端到端伴奏编辑（Beat This! + 可编辑和弦轨 + 结构分析 + MIDI-SAG / Stable Audio 3）路由。"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Request

from ... import structure
from .models import (
    AnalyzeStructureBody,
    ArrangeBeatsBody,
    ArrangeGenerateBody,
    ArrangeHarmonizeBody,
    ArrangeRestyleBody,
    SaveArrangeChordsBody,
    SaveStructureBody,
    _get_studio,
    _song_or_404,
)

router = APIRouter()


@router.get("/api/songs/{song_id}/arrange/state")
async def get_arrange_state_endpoint(song_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    return await asyncio.to_thread(studio.get_arrange_state, song_id)


@router.post("/api/songs/{song_id}/arrange/structure")
async def analyze_structure(
    song_id: str,
    body: AnalyzeStructureBody,
    request: Request,
) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    return {"job_id": studio.start_structure(song_id, body.revision, body.audio_only)}


@router.put("/api/songs/{song_id}/arrange/structure")
async def save_structure(
    song_id: str,
    body: SaveStructureBody,
    request: Request,
) -> Dict[str, Any]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    try:
        return await asyncio.to_thread(
            structure.save_edits,
            Path(song["work_dir"]),
            body.revision,
            [s.model_dump() for s in body.segments],
        )
    except structure.RevisionConflict as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.put("/api/songs/{song_id}/arrange/chords")
async def save_arrange_chords_endpoint(
    song_id: str,
    body: SaveArrangeChordsBody,
    request: Request,
) -> Dict[str, Any]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    segs = [s.model_dump() for s in body.segments]
    return await asyncio.to_thread(
        studio.save_arrange_chords,
        song_id,
        segs,
        key=body.key,
        mode=body.mode,
    )


@router.post("/api/songs/{song_id}/arrange/beats")
async def arrange_beats_endpoint(
    song_id: str,
    request: Request,
    body: Optional[ArrangeBeatsBody] = None,
) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    kind = body.input_kind if body else "auto"
    job_id = studio.start_arrange_beats(song_id, input_kind=kind)
    return {"job_id": job_id}


@router.post("/api/songs/{song_id}/arrange/harmonize")
async def arrange_harmonize_endpoint(
    song_id: str,
    request: Request,
    body: Optional[ArrangeHarmonizeBody] = None,
) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    b = body or ArrangeHarmonizeBody()
    job_id = studio.start_arrange_harmonize(
        song_id,
        chord_style=b.chord_style,
        key=b.key,
        mode=b.mode,
        chords_per_bar=b.chords_per_bar,
    )
    return {"job_id": job_id}


@router.post("/api/songs/{song_id}/arrange/generate")
async def arrange_generate_endpoint(
    song_id: str,
    body: ArrangeGenerateBody,
    request: Request,
) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    if body.start is not None and body.end is not None and body.end <= body.start + 0.5:
        raise HTTPException(400, "选区长度过短，请至少选择 0.5 秒以上")
    job_id = studio.start_arrange_generate(
        song_id,
        prompt=body.prompt,
        start=body.start,
        end=body.end,
        use_prefix_context=body.use_prefix_context,
        structure_revision=body.structure_revision,
        snap_to_bars=body.snap_to_bars,
        steps=body.steps,
        seed=body.seed,
    )
    return {"job_id": job_id}


@router.post("/api/songs/{song_id}/arrange/restyle")
async def arrange_restyle_endpoint(
    song_id: str,
    body: ArrangeRestyleBody,
    request: Request,
) -> Dict[str, str]:
    studio = _get_studio(request)
    _song_or_404(studio, song_id)
    if body.model not in ("small-music", "medium"):
        raise HTTPException(400, f"不支持的模型版本：{body.model}")
    if body.start is not None and body.end is not None and body.end <= body.start + 0.5:
        raise HTTPException(400, "选区长度过短，请至少选择 0.5 秒以上")
    job_id = studio.start_arrange_restyle(
        song_id,
        prompt=body.prompt,
        model=body.model,
        noise_level=body.noise_level,
        start=body.start,
        end=body.end,
        snap_to_bars=body.snap_to_bars,
        seed=body.seed,
    )
    return {"job_id": job_id}
