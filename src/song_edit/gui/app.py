"""song-edit Studio FastAPI 应用。

在 VocalStudio（song-beautify-demo）工作台接口契约的基础上，融合 song-edit 的
分轨（MelBandRoformer）、词轴（FireRedASR2S）、局部改词（YingMusic）、
局部改旋律（SoulX-SVS）、混音（stems/delta）以及 DeepSeek 编辑助手 Agent，
并托管 ``src/song_edit/frontend/dist`` Vue SPA。
"""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Callable, Dict

from fastapi import FastAPI, Request
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from .jobs import GpuCoordinator, JobManager
from .routes import ALL_ROUTERS
from .routes.agent import make_default_agent_runner
from .routes.models import (
    MAX_UPLOAD_BYTES,
    AnalyzeBody,
    AnalyzeStructureBody,
    ArrangeBeatsBody,
    ArrangeGenerateBody,
    ArrangeHarmonizeBody,
    ArrangeRestyleBody,
    ChatBody,
    ChordSegmentItem,
    FixBody,
    MelodyBody,
    MidiNoteItem,
    MixParamsBody,
    PreviewMidiBody,
    RenderMidiBody,
    SaveArrangeChordsBody,
    SaveStemMidiBody,
    SaveStructureBody,
    StretchBody,
    StructureItem,
    TechniqueBody,
    UpdateSegmentsBody,
    WordTimingPatch,
    _parse_detect_mode,
)
from .studio import StudioManager, StudioOps

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"

__all__ = [
    "FRONTEND_DIST",
    "MAX_UPLOAD_BYTES",
    "AnalyzeBody",
    "AnalyzeStructureBody",
    "ArrangeBeatsBody",
    "ArrangeGenerateBody",
    "ArrangeHarmonizeBody",
    "ArrangeRestyleBody",
    "ChatBody",
    "ChordSegmentItem",
    "FixBody",
    "MelodyBody",
    "MidiNoteItem",
    "MixParamsBody",
    "PreviewMidiBody",
    "RenderMidiBody",
    "SPAStaticFiles",
    "SaveArrangeChordsBody",
    "SaveStemMidiBody",
    "SaveStructureBody",
    "StretchBody",
    "StructureItem",
    "TechniqueBody",
    "UpdateSegmentsBody",
    "WordTimingPatch",
    "_parse_detect_mode",
    "create_app",
]


class SPAStaticFiles(StaticFiles):
    """Vue History 路由：静态文件不存在时回退到 index.html（不拦截 /api）。"""

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or path.startswith("api/") or path == "api":
                raise
            return await super().get_response("index.html", scope)


def create_app(
    *,
    extra_roots: tuple[str | Path, ...] = (),
    max_concurrent: int = 1,
    data_dir: str | Path | None = None,
    frontend_dist: str | Path | None = None,
    agent_runner: Callable[[dict[str, Any], Callable[[dict[str, Any]], None]], dict[str, Any]]
    | None = None,
    studio_ops: StudioOps | None = None,
    default_gpu: int | None = None,
) -> FastAPI:
    """构建 song-edit Studio FastAPI 应用实例。"""
    del extra_roots  # 兼容旧 cmd_gui 签名；Studio 按 song_id 隔离在 data_dir 内
    gpu_coordinator = GpuCoordinator()
    job_manager = JobManager(max_concurrent=max_concurrent, gpu_coordinator=gpu_coordinator)
    studio_kwargs: Dict[str, Any] = {
        "data_dir": Path(data_dir) if data_dir is not None else None,
        "ops": studio_ops,
        "default_gpu": default_gpu,
    }
    if "gpu_coordinator" in inspect.signature(StudioManager.__init__).parameters:
        studio_kwargs["gpu_coordinator"] = gpu_coordinator
    studio = StudioManager(**studio_kwargs)
    dist_dir = Path(frontend_dist).resolve() if frontend_dist is not None else FRONTEND_DIST

    app = FastAPI(
        title="song-edit Studio",
        version="0.2.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.studio = studio
    app.state.manager = job_manager
    app.state.gpu_coordinator = gpu_coordinator
    app.state.agent_runner = agent_runner or make_default_agent_runner(job_manager)

    @app.middleware("http")
    async def no_cache_html(request: Request, call_next):
        response = await call_next(request)
        p = request.url.path
        if p == "/" or p.startswith("/editor") or p.endswith(".html"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    for router in ALL_ROUTERS:
        app.include_router(router)

    # ------------------------------------------------------------------
    # 静态 SPA 托管（正式部署同端口服务 frontend/dist + /api）
    # ------------------------------------------------------------------
    if dist_dir.is_dir():
        app.mount("/", SPAStaticFiles(directory=str(dist_dir), html=True), name="spa")

    return app
