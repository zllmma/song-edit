"""版本历史（repair-runs）路由。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse

from .. import versions as versions_store
from .models import _get_studio, _song_or_404

router = APIRouter()


@router.get("/api/songs/{song_id}/repair-runs")
async def get_repair_runs(song_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    work = Path(song["work_dir"])
    try:
        current = versions_store.load_current(work)
    except (OSError, json.JSONDecodeError):
        current = None
    return {"current": current, "runs": versions_store.list_runs(work)}


@router.get("/api/songs/{song_id}/repair-runs/{run_id}")
async def get_repair_run(song_id: str, run_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    work = Path(song["work_dir"])
    try:
        return versions_store.load_manifest(work, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, "repair run unavailable") from exc


@router.post("/api/songs/{song_id}/repair-runs/reset")
async def reset_repair_runs(song_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    try:
        studio.reset_to_original(song_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"repair_run_id": None, "status": "original"}


@router.delete("/api/songs/{song_id}/repair-runs")
async def clear_repair_runs(song_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    try:
        cleared = studio.clear_history(song_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"cleared": cleared, "repair_run_id": None, "status": "original"}


@router.delete("/api/songs/{song_id}/repair-runs/{run_id}")
async def delete_repair_run(song_id: str, run_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    try:
        active_run_id = studio.delete_version(song_id, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {
        "deleted_run_id": run_id,
        "repair_run_id": active_run_id,
        "status": "active" if active_run_id else "original",
    }


@router.post("/api/songs/{song_id}/repair-runs/{run_id}/activate")
async def activate_repair_run(song_id: str, run_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    try:
        studio.activate_version(song_id, run_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"repair_run_id": run_id, "status": "active"}


@router.get("/api/songs/{song_id}/repair-runs/{run_id}/artifacts/{artifact:path}")
async def get_repair_artifact(
    song_id: str,
    run_id: str,
    artifact: str,
    request: Request,
) -> FileResponse:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    work = Path(song["work_dir"])
    try:
        path = versions_store.artifact_path(work, run_id, artifact)
    except FileNotFoundError as exc:
        raise HTTPException(404, "repair artifact unavailable") from exc
    media_type = "audio/wav" if path.suffix.lower() == ".wav" else None
    return FileResponse(path, media_type=media_type, filename=path.name)
