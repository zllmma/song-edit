"""song-edit Studio FastAPI 应用。

在 VocalStudio（song-beautify-demo）工作台接口契约的基础上，融合 song-edit 的
分轨（MelBandRoformer）、词轴（FireRedASR2S）、局部改词（YingMusic）、
局部改旋律（SoulX-SVS）、混音（stems/delta）以及 DeepSeek 编辑助手 Agent，
并托管 ``src/song_edit/frontend/dist`` Vue SPA。
"""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.staticfiles import StaticFiles

from .. import audio as audio_mod, beautify, midi_synth, pipeline, structure
from ..agent import AgentError, DeepSeekLLM, SegmentTools, describe as agent_describe, run_chat
from . import versions
from .jobs import REPO, JobManager
from .studio import (
    StudioManager,
    StudioOps,
    parse_bpm,
    parse_multipart_form,
    parse_time_signature,
    sentences_to_timeline,
)

FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024


class SPAStaticFiles(StaticFiles):
    """Vue History 路由：静态文件不存在时回退到 index.html（不拦截 /api）。"""

    async def get_response(self, path: str, scope):
        try:
            return await super().get_response(path, scope)
        except StarletteHTTPException as exc:
            if exc.status_code != 404 or path.startswith("api/") or path == "api":
                raise
            return await super().get_response("index.html", scope)


class AnalyzeBody(BaseModel):
    detect: str = "algorithm"


class FixBody(BaseModel):
    issue_ids: List[str] = Field(default_factory=list)


class TechniqueBody(BaseModel):
    start: float
    end: float
    technique: str
    mode: Optional[str] = None
    strength: float = Field(default=0.65, ge=0.05, le=1.0)
    rate_hz: float = Field(default=5.4, ge=3.0, le=8.5)
    semitones: float = Field(default=1.8, ge=0.3, le=5.0)


class StretchBody(BaseModel):
    start: float
    end: float
    delta_beats: Optional[float] = Field(default=None, ge=-8.0, le=16.0)
    delta_sec: Optional[float] = Field(default=None, ge=-10.0, le=20.0)
    bpm: Optional[float] = Field(default=None, ge=30.0, le=300.0)
    sync_accompaniment: bool = True
    protect_consonant: bool = True
    word_text: Optional[str] = None


class MelodyBody(BaseModel):
    start: float
    end: float
    mode: str = "transpose"
    transpose: Optional[int] = Field(default=None, ge=-24, le=24)
    notes: Optional[List[int]] = None
    backend: Optional[str] = None


class MixParamsBody(BaseModel):
    vocal_gain: float = Field(default=0.0, ge=-24.0, le=24.0)
    accomp_gain: float = Field(default=0.0, ge=-24.0, le=24.0)


class WordTimingPatch(BaseModel):
    sentence_index: int
    word_index: int
    start: float
    end: float


class UpdateSegmentsBody(BaseModel):
    variant: str = "orig"
    updates: List[WordTimingPatch] = Field(default_factory=list)


class MidiNoteItem(BaseModel):
    start: float = Field(ge=0.0)
    end: float
    midi: int = Field(ge=0, le=127)
    velocity: int = Field(default=84, ge=1, le=127)


class SaveStemMidiBody(BaseModel):
    notes: List[MidiNoteItem] = Field(default_factory=list)
    instrument: Optional[str] = None


class RenderMidiBody(BaseModel):
    instrument: str = "piano"
    pattern: Optional[str] = None
    notes: Optional[List[MidiNoteItem]] = None
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = None
    stem_id: Optional[str] = None
    blend_mode: str = "layer"
    gain_db: float = Field(default=-3.0, ge=-24.0, le=12.0)
    reverb: float = Field(default=0.2, ge=0.0, le=1.0)


class PreviewMidiBody(BaseModel):
    instrument: str = "piano"
    notes: List[MidiNoteItem] = Field(default_factory=list)
    start: float = Field(default=0.0, ge=0.0)
    end: Optional[float] = None
    reverb: float = Field(default=0.2, ge=0.0, le=1.0)


class ChordSegmentItem(BaseModel):
    bar: int = 1
    start: float = Field(ge=0.0)
    end: float
    chord: str = "N"


class SaveArrangeChordsBody(BaseModel):
    segments: List[ChordSegmentItem] = Field(default_factory=list)
    key: Optional[str] = None
    mode: Optional[str] = None


class AnalyzeStructureBody(BaseModel):
    revision: Optional[str] = None
    audio_only: bool = False


class StructureItem(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    editStart: float = Field(ge=0, allow_inf_nan=False)
    label: str


class SaveStructureBody(BaseModel):
    revision: str
    segments: List[StructureItem]


class ArrangeBeatsBody(BaseModel):
    input_kind: str = "auto"


class ArrangeHarmonizeBody(BaseModel):
    chord_style: str = "POP_STANDARD"
    key: str = "auto"
    mode: str = "major"
    chords_per_bar: int = Field(default=1, ge=1, le=2)


class ArrangeGenerateBody(BaseModel):
    structure_revision: Optional[str] = None
    prompt: str = "pop_ballad"
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = None
    use_prefix_context: bool = True
    snap_to_bars: bool = True
    steps: int = Field(default=50, ge=10, le=100)
    seed: int = 42


class ArrangeRestyleBody(BaseModel):
    prompt: str = "cinematic_strings"
    model: str = "medium"
    noise_level: float = Field(default=0.45, ge=0.10, le=0.85)
    start: Optional[float] = Field(default=None, ge=0.0)
    end: Optional[float] = None
    snap_to_bars: bool = True
    seed: int = 42


class ChatBody(BaseModel):
    message: str
    history: List[Dict[str, Any]] = Field(default_factory=list)
    selection: Optional[List[float]] = None
    gpu: Optional[int] = None


def _parse_detect_mode(raw: Optional[str]) -> str:
    text = str(raw or "algorithm").strip().lower()
    if text in {"model", "musicbert"}:
        return "model"
    if text in {"algorithm", "algo", "pipeline", ""}:
        return "algorithm"
    raise HTTPException(400, "detect 只能是 algorithm 或 model")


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
    job_manager = JobManager(max_concurrent=max_concurrent)
    studio = StudioManager(
        data_dir=Path(data_dir) if data_dir is not None else None,
        ops=studio_ops,
        default_gpu=default_gpu,
    )
    dist_dir = Path(frontend_dist).resolve() if frontend_dist is not None else FRONTEND_DIST
    agent_cache: dict[tuple, Any] = {}

    def default_agent_runner(
        request: dict[str, Any],
        emit: Callable[[dict[str, Any]], None],
    ) -> dict[str, Any]:
        client = DeepSeekLLM.from_env()
        if not client.available:
            raise AgentError(
                "没配置 DEEPSEEK_API_KEY，智能体暂不可用。"
                "在启动服务的终端里 export DEEPSEEK_API_KEY 后重启即可。"
            )
        tools = SegmentTools(
            job_manager,
            path=request["path"],
            start=request.get("start"),
            end=request.get("end"),
            duration_s=request.get("duration_s"),
            can_mix=bool(request.get("can_mix")),
            gpu=request.get("gpu"),
            cache=agent_cache,
            emit=emit,
            preloaded_timeline=request.get("timeline"),
            preloaded_issues=request.get("issues"),
            preloaded_profile=request.get("music_profile"),
        )
        return run_chat(
            path=request["path"],
            start=request.get("start"),
            end=request.get("end"),
            duration_s=request.get("duration_s"),
            can_mix=bool(request.get("can_mix")),
            message=request["message"],
            history=request.get("history"),
            llm=client,
            tools=tools,
            emit=emit,
            profile=request.get("music_profile"),
        )

    app = FastAPI(
        title="song-edit Studio",
        version="0.2.0",
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.studio = studio
    app.state.manager = job_manager
    app.state.agent_runner = agent_runner or default_agent_runner

    @app.middleware("http")
    async def no_cache_html(request: Request, call_next):
        response = await call_next(request)
        p = request.url.path
        if p == "/" or p.startswith("/editor") or p.endswith(".html"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    def _song_or_404(song_id: str) -> Dict[str, Any]:
        song = studio.get_song(song_id)
        if song is None:
            raise HTTPException(404, "song not found")
        return song

    # ------------------------------------------------------------------
    # 健康检查
    # ------------------------------------------------------------------
    @app.get("/api/health")
    async def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "gpu_busy": bool(studio._gpu_lock.locked()),
            "gpu_has_free": not studio._gpu_lock.locked(),
            "gpu_holder": studio._gpu_holder,
            "gpu_queued": 0,
            "upload_busy": False,
            "agent": agent_describe(),
            "beautify_problems": beautify.check_ready(),
        }

    # ------------------------------------------------------------------
    # 歌曲管理（UploadView）
    # ------------------------------------------------------------------
    @app.get("/api/songs")
    async def list_songs() -> List[Dict[str, Any]]:
        return studio.list_songs()

    @app.post("/api/songs")
    async def upload_song(request: Request) -> Dict[str, str]:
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

    @app.post("/api/songs/demo")
    async def create_demo(request: Request) -> Dict[str, str]:
        body = await request.body()
        fields, _ = parse_multipart_form(request.headers.get("content-type", ""), body) if body else ({}, {})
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

    @app.get("/api/songs/{song_id}")
    async def get_song(song_id: str) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        return studio.song_summary_payload(song)

    @app.delete("/api/songs/{song_id}")
    async def delete_song(song_id: str) -> Response:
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
    @app.post("/api/songs/{song_id}/process")
    async def process_song(song_id: str) -> Dict[str, str]:
        _song_or_404(song_id)
        return {"job_id": studio.start_process(song_id)}

    @app.post("/api/songs/{song_id}/analyze")
    async def analyze_song(song_id: str, body: Optional[AnalyzeBody] = None) -> Dict[str, str]:
        _song_or_404(song_id)
        mode = _parse_detect_mode(None if body is None else body.detect)
        return {"job_id": studio.start_analyze(song_id, mode)}

    @app.post("/api/songs/{song_id}/fix")
    async def fix_song(song_id: str, body: FixBody) -> Dict[str, str]:
        _song_or_404(song_id)
        return {"job_id": studio.start_fix(song_id, body.issue_ids, revert=False)}

    @app.post("/api/songs/{song_id}/unfix")
    async def unfix_song(song_id: str, body: FixBody) -> Dict[str, str]:
        _song_or_404(song_id)
        return {"job_id": studio.start_fix(song_id, body.issue_ids, revert=True)}

    @app.post("/api/songs/{song_id}/technique")
    async def technique_song(song_id: str, body: TechniqueBody) -> Dict[str, str]:
        song = _song_or_404(song_id)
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

    @app.post("/api/songs/{song_id}/stretch")
    async def stretch_song(song_id: str, body: StretchBody) -> Dict[str, str]:
        song = _song_or_404(song_id)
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

    @app.post("/api/songs/{song_id}/melody")
    async def melody_song(song_id: str, body: MelodyBody) -> Dict[str, str]:
        song = _song_or_404(song_id)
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

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> Dict[str, Any]:
        job = studio.jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "job not found")
        return {k: v for k, v in job.items() if not k.startswith("_") and k != "plan"}

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> Dict[str, Any]:
        res = studio.cancel_job(job_id)
        if res is None:
            raise HTTPException(404, "job not found")
        return res

    # ------------------------------------------------------------------
    # 谱面 / 音频 / 分轨数据（EditorView）
    # ------------------------------------------------------------------
    @app.get("/api/songs/{song_id}/segments")
    async def get_segments(
        song_id: str,
        variant: str = "orig",
        run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        song = _song_or_404(song_id)
        work = Path(song["work_dir"])
        if variant == "fixed" and run_id:
            try:
                path = versions.artifact_path(work, run_id, "result/editor.json")
                ed = json.loads(path.read_text(encoding="utf-8"))
                return ed.get("sentencesFixed") or []
            except (FileNotFoundError, OSError, json.JSONDecodeError) as exc:
                raise HTTPException(404, "repair run unavailable") from exc
        if variant == "fixed":
            return song.get("sentencesFixed") or []
        if "sentences" not in song:
            raise HTTPException(404, "not processed")
        return song.get("sentencesOrig") or song.get("sentences") or []

    @app.patch("/api/songs/{song_id}/segments")
    async def update_segments(song_id: str, body: UpdateSegmentsBody) -> List[Dict[str, Any]]:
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

    @app.get("/api/songs/{song_id}/notes")
    async def get_notes(song_id: str) -> List[Dict[str, Any]]:
        song = _song_or_404(song_id)
        if "notes" not in song:
            raise HTTPException(404, "not processed")
        return song["notes"]

    @app.get("/api/songs/{song_id}/f0")
    async def get_f0(
        song_id: str,
        variant: str = "orig",
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        work = Path(song["work_dir"])
        hop = float((song.get("f0Orig") or {}).get("hopSec") or beautify.HOP_SEC)
        if variant == "fixed" and run_id:
            try:
                path = versions.artifact_path(work, run_id, "result/f0.npy")
                hz = np.load(path, allow_pickle=False).astype(float).tolist()
                return {"hopSec": hop, "hz": hz}
            except (FileNotFoundError, OSError, ValueError):
                # 某些版本（如纯混音）未改 F0 时退回 orig
                if "f0Orig" in song:
                    return song["f0Orig"]
                raise HTTPException(404, "repair run unavailable")
        key = "f0Fixed" if variant == "fixed" else "f0Orig"
        if key not in song:
            if key == "f0Fixed" and "f0Orig" in song:
                return song["f0Orig"]
            raise HTTPException(404, "not processed")
        return song[key]

    @app.get("/api/songs/{song_id}/waveform")
    async def get_waveform(song_id: str) -> List[float]:
        song = _song_or_404(song_id)
        if "waveform" not in song:
            raise HTTPException(404, "not processed")
        return song["waveform"]

    @app.get("/api/songs/{song_id}/mel")
    async def get_mel(
        song_id: str,
        variant: str = "orig",
        run_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        work = Path(song["work_dir"])
        if variant == "fixed" and run_id:
            try:
                path = versions.artifact_path(work, run_id, "result/mel_u8.json")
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

    @app.get("/api/songs/{song_id}/issues")
    async def get_issues(song_id: str) -> List[Dict[str, Any]]:
        song = _song_or_404(song_id)
        return song.get("issues") or []

    @app.get("/api/songs/{song_id}/audio")
    async def get_audio(
        song_id: str,
        variant: str = "orig",
        run_id: Optional[str] = None,
    ) -> FileResponse:
        song = _song_or_404(song_id)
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
                    fixed = versions.artifact_path(work, run_id, rel)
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

    @app.post("/api/songs/{song_id}/mix-params")
    async def update_mix_params(song_id: str, body: MixParamsBody) -> Dict[str, float]:
        _song_or_404(song_id)
        return studio.set_mix_params(song_id, body.vocal_gain, body.accomp_gain)

    @app.get("/api/songs/{song_id}/export")
    async def export_song(
        song_id: str,
        run_id: Optional[str] = None,
        vocal_gain: Optional[float] = None,
        accomp_gain: Optional[float] = None,
    ) -> FileResponse:
        song = _song_or_404(song_id)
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

    @app.get("/api/songs/{song_id}/stems/{stem_id}")
    async def get_stem(song_id: str, stem_id: str, variant: str = "orig") -> FileResponse:
        path = studio.stem_file(song_id, stem_id, variant=variant)
        if path is None:
            raise HTTPException(404, "stem not found")
        return FileResponse(path, media_type="audio/wav", filename=path.name)

    @app.get("/api/songs/{song_id}/stems/{stem_id}/midi")
    async def get_stem_midi(song_id: str, stem_id: str, variant: str = "orig") -> Dict[str, Any]:
        _song_or_404(song_id)
        data = await asyncio.to_thread(studio.get_stem_midi, song_id, stem_id, variant=variant)
        if data is None:
            raise HTTPException(404, "stem midi not available")
        return data

    @app.get("/api/midi/instruments")
    async def list_midi_instruments() -> Dict[str, Any]:
        return midi_synth.describe_capabilities()

    @app.post("/api/midi/preview")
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

    @app.put("/api/songs/{song_id}/stems/{stem_id}/midi")
    async def save_stem_midi_endpoint(
        song_id: str,
        stem_id: str,
        body: SaveStemMidiBody,
        variant: str = "orig",
    ) -> Dict[str, Any]:
        _song_or_404(song_id)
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

    @app.post("/api/songs/{song_id}/midi/render")
    async def render_midi_endpoint(song_id: str, body: RenderMidiBody) -> Dict[str, str]:
        song = _song_or_404(song_id)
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

    @app.get("/api/songs/{song_id}/stems/{stem_id}/midi/download")
    async def download_stem_midi(song_id: str, stem_id: str, variant: str = "orig") -> FileResponse:
        song = _song_or_404(song_id)
        path = await asyncio.to_thread(studio.stem_midi_download_path, song_id, stem_id, variant=variant)
        if path is None:
            raise HTTPException(404, "stem midi file not found")
        fname = f"{song.get('name') or song_id}_{stem_id}.mid"
        return FileResponse(path, media_type="audio/midi", filename=fname)

    # ------------------------------------------------------------------
    # 端到端伴奏编辑（Beat This! + 可编辑和弦轨 + MIDI-SAG / Stable Audio 3）
    # ------------------------------------------------------------------
    @app.get("/api/songs/{song_id}/arrange/state")
    async def get_arrange_state_endpoint(song_id: str) -> Dict[str, Any]:
        _song_or_404(song_id)
        return await asyncio.to_thread(studio.get_arrange_state, song_id)

    @app.post("/api/songs/{song_id}/arrange/structure")
    async def analyze_structure(song_id: str, body: AnalyzeStructureBody) -> Dict[str, str]:
        _song_or_404(song_id)
        return {"job_id": studio.start_structure(song_id, body.revision, body.audio_only)}

    @app.put("/api/songs/{song_id}/arrange/structure")
    async def save_structure(song_id: str, body: SaveStructureBody) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        try:
            return await asyncio.to_thread(
                structure.save_edits, Path(song["work_dir"]), body.revision,
                [s.model_dump() for s in body.segments],
            )
        except structure.RevisionConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.put("/api/songs/{song_id}/arrange/chords")
    async def save_arrange_chords_endpoint(song_id: str, body: SaveArrangeChordsBody) -> Dict[str, Any]:
        _song_or_404(song_id)
        segs = [s.model_dump() for s in body.segments]
        return await asyncio.to_thread(
            studio.save_arrange_chords, song_id, segs, key=body.key, mode=body.mode
        )

    @app.post("/api/songs/{song_id}/arrange/beats")
    async def arrange_beats_endpoint(song_id: str, body: Optional[ArrangeBeatsBody] = None) -> Dict[str, str]:
        _song_or_404(song_id)
        kind = body.input_kind if body else "auto"
        job_id = studio.start_arrange_beats(song_id, input_kind=kind)
        return {"job_id": job_id}

    @app.post("/api/songs/{song_id}/arrange/harmonize")
    async def arrange_harmonize_endpoint(song_id: str, body: Optional[ArrangeHarmonizeBody] = None) -> Dict[str, str]:
        _song_or_404(song_id)
        b = body or ArrangeHarmonizeBody()
        job_id = studio.start_arrange_harmonize(
            song_id,
            chord_style=b.chord_style,
            key=b.key,
            mode=b.mode,
            chords_per_bar=b.chords_per_bar,
        )
        return {"job_id": job_id}

    @app.post("/api/songs/{song_id}/arrange/generate")
    async def arrange_generate_endpoint(song_id: str, body: ArrangeGenerateBody) -> Dict[str, str]:
        _song_or_404(song_id)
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

    @app.post("/api/songs/{song_id}/arrange/restyle")
    async def arrange_restyle_endpoint(song_id: str, body: ArrangeRestyleBody) -> Dict[str, str]:
        _song_or_404(song_id)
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

    # ------------------------------------------------------------------
    # 版本历史（repair-runs）
    # ------------------------------------------------------------------
    @app.get("/api/songs/{song_id}/repair-runs")
    async def get_repair_runs(song_id: str) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        work = Path(song["work_dir"])
        try:
            current = versions.load_current(work)
        except (OSError, json.JSONDecodeError):
            current = None
        return {"current": current, "runs": versions.list_runs(work)}

    @app.get("/api/songs/{song_id}/repair-runs/{run_id}")
    async def get_repair_run(song_id: str, run_id: str) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        work = Path(song["work_dir"])
        try:
            return versions.load_manifest(work, run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, "repair run unavailable") from exc

    @app.post("/api/songs/{song_id}/repair-runs/reset")
    async def reset_repair_runs(song_id: str) -> Dict[str, Any]:
        try:
            studio.reset_to_original(song_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"repair_run_id": None, "status": "original"}

    @app.delete("/api/songs/{song_id}/repair-runs")
    async def clear_repair_runs(song_id: str) -> Dict[str, Any]:
        try:
            cleared = studio.clear_history(song_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"cleared": cleared, "repair_run_id": None, "status": "original"}

    @app.delete("/api/songs/{song_id}/repair-runs/{run_id}")
    async def delete_repair_run(song_id: str, run_id: str) -> Dict[str, Any]:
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

    @app.post("/api/songs/{song_id}/repair-runs/{run_id}/activate")
    async def activate_repair_run(song_id: str, run_id: str) -> Dict[str, Any]:
        try:
            studio.activate_version(song_id, run_id)
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"repair_run_id": run_id, "status": "active"}

    @app.get("/api/songs/{song_id}/repair-runs/{run_id}/artifacts/{artifact:path}")
    async def get_repair_artifact(song_id: str, run_id: str, artifact: str) -> FileResponse:
        song = _song_or_404(song_id)
        work = Path(song["work_dir"])
        try:
            path = versions.artifact_path(work, run_id, artifact)
        except FileNotFoundError as exc:
            raise HTTPException(404, "repair artifact unavailable") from exc
        media_type = "audio/wav" if path.suffix.lower() == ".wav" else None
        return FileResponse(path, media_type=media_type, filename=path.name)

    # ------------------------------------------------------------------
    # 编辑助手（增量接入 song-edit Agent：改词 / 改旋律 / 配方 / 多步 / 分轨 / 混音）
    # ------------------------------------------------------------------
    @app.get("/api/songs/{song_id}/profile")
    async def get_song_profile(song_id: str) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        return studio.get_music_profile(song) or {}

    def _prepare_chat_payload(
        song_id: str,
        song: Dict[str, Any],
        body: ChatBody,
    ) -> tuple[Dict[str, Any], Path]:
        msg = (body.message or "").strip()
        if not msg:
            raise HTTPException(400, "指令不能为空")

        start: Optional[float] = None
        end: Optional[float] = None
        if body.selection and len(body.selection) == 2:
            a, b = float(body.selection[0]), float(body.selection[1])
            if b > a:
                start, end = round(a, 3), round(b, 3)

        vocals_path = studio.active_vocals_path(song)
        duration_s = float(song.get("duration") or 0.0)
        sents = song.get("sentencesFixed") or song.get("sentencesOrig") or song.get("sentences") or []
        timeline = sentences_to_timeline(sents, duration_s)
        music_profile = studio.get_music_profile(song)
        try:
            arr_state = studio.get_arrange_state(song_id)
            arr_chords = (arr_state.get("chords") or {}).get("segments")
            if isinstance(music_profile, dict) and arr_chords:
                music_profile = dict(music_profile)
                music_profile["chords"] = [
                    {
                        "start": float(c["start"]),
                        "end": float(c["end"]),
                        "chord": str(c.get("display") or c.get("chord") or "N"),
                    }
                    for c in arr_chords
                ]
                if arr_state.get("beatGrid") and arr_state["beatGrid"].get("bpm"):
                    music_profile["bpm"] = float(arr_state["beatGrid"]["bpm"])
        except Exception:
            pass

        req_payload: Dict[str, Any] = {
            "song_id": song_id,
            "path": str(vocals_path),
            "start": start,
            "end": end,
            "duration_s": duration_s,
            "can_mix": studio.accompaniment_path(song) is not None,
            "message": msg,
            "history": body.history,
            "gpu": body.gpu if body.gpu is not None else studio.default_gpu,
            "timeline": timeline,
            "issues": song.get("issues") or [],
            "music_profile": music_profile,
        }
        return req_payload, vocals_path

    def _dispatch_chat_plan(
        song_id: str,
        vocals_path: Path,
        plan: Dict[str, Any],
    ) -> Dict[str, Any]:
        action = str((plan or {}).get("action") or "none")
        say = str((plan or {}).get("say") or "").strip() or "已处理。"
        ui_action: Optional[Dict[str, Any]] = None
        job_id: Optional[str] = None

        if action == "select":
            iv = plan.get("interval")
            if iv and len(iv) == 2:
                ui_action = {"type": "select", "start": float(iv[0]), "end": float(iv[1])}
        elif action == "trim":
            iv = plan.get("interval")
            if iv and len(iv) == 2 and vocals_path.is_file():
                thr = float((plan.get("trim") or {}).get("threshold_db", -40.0))
                try:
                    clip = audio_mod.load(vocals_path)
                    a_s, b_s = float(iv[0]), float(iv[1])
                    seg = audio_mod.slice_clip(clip, a_s, b_s)
                    bounds = audio_mod.voiced_bounds(seg, threshold_db=thr)
                    if bounds is not None:
                        t0, t1 = a_s + float(bounds[0]), a_s + float(bounds[1])
                    else:
                        t0, t1 = a_s, b_s
                    ui_action = {"type": "select", "start": round(t0, 3), "end": round(t1, 3)}
                except Exception as exc:
                    raise HTTPException(400, f"去首尾静音失败：{exc}") from exc
        elif (
            action in (
                "lyric", "melody", "beautify", "technique", "stretch", "midi",
                "arrange_generate", "arrange_restyle", "arrange_chords",
                "recipe", "multi", "separate", "mix",
            )
            and plan.get("execute", True)
        ):
            job_id = studio.start_agent_action(song_id, plan)
            iv = plan.get("interval")
            if not iv and action == "multi":
                iv = next((s.get("interval") for s in (plan.get("steps") or []) if s.get("interval")), None)
            if iv and len(iv) == 2:
                ui_action = {"type": "select", "start": float(iv[0]), "end": float(iv[1])}

        return {
            "say": say,
            "plan": plan,
            "job_id": job_id,
            "ui_action": ui_action,
        }

    @app.post("/api/songs/{song_id}/chat")
    async def chat_song(song_id: str, body: ChatBody) -> Dict[str, Any]:
        song = _song_or_404(song_id)
        req_payload, vocals_path = _prepare_chat_payload(song_id, song, body)
        events: List[Dict[str, Any]] = []
        try:
            plan = await asyncio.to_thread(app.state.agent_runner, req_payload, events.append)
        except AgentError as exc:
            raise HTTPException(400, str(exc)) from exc
        except Exception as exc:
            raise HTTPException(500, f"智能体解析失败：{exc}") from exc

        res = _dispatch_chat_plan(song_id, vocals_path, plan)
        res["events"] = events
        return res

    @app.post("/api/songs/{song_id}/chat/stream")
    async def chat_song_stream(song_id: str, body: ChatBody) -> StreamingResponse:
        song = _song_or_404(song_id)
        req_payload, vocals_path = _prepare_chat_payload(song_id, song, body)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[tuple[str, Dict[str, Any]]]] = asyncio.Queue()

        def emit(ev: Dict[str, Any]) -> None:
            etype = str((ev or {}).get("type") or "status")
            loop.call_soon_threadsafe(queue.put_nowait, (etype, ev))

        def _worker() -> None:
            try:
                plan = app.state.agent_runner(req_payload, emit)
                loop.call_soon_threadsafe(queue.put_nowait, ("__plan_ready", plan))
            except AgentError as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", {"message": str(exc)}))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("error", {"message": f"智能体解析失败：{exc}"}))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        async def event_stream():
            task = asyncio.create_task(asyncio.to_thread(_worker))
            try:
                while True:
                    item = await queue.get()
                    if item is None:
                        break
                    etype, data = item
                    if etype == "__plan_ready":
                        try:
                            res = _dispatch_chat_plan(song_id, vocals_path, data)
                            payload = json.dumps(res, ensure_ascii=False)
                            yield f"event: done\ndata: {payload}\n\n"
                        except HTTPException as exc:
                            err = json.dumps({"message": str(exc.detail)}, ensure_ascii=False)
                            yield f"event: error\ndata: {err}\n\n"
                        except Exception as exc:
                            err = json.dumps({"message": f"调度执行失败：{exc}"}, ensure_ascii=False)
                            yield f"event: error\ndata: {err}\n\n"
                        continue
                    payload = json.dumps(data, ensure_ascii=False)
                    yield f"event: {etype}\ndata: {payload}\n\n"
            finally:
                if task.done():
                    try:
                        await task
                    except Exception:
                        pass

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------
    # 静态 SPA 托管（正式部署同端口服务 frontend/dist + /api）
    # ------------------------------------------------------------------
    if dist_dir.is_dir():
        app.mount("/", SPAStaticFiles(directory=str(dist_dir), html=True), name="spa")

    return app
