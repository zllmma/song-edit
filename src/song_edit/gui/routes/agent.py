"""编辑助手 Agent 路由（歌曲画像 / 对话 / SSE 流式对话）。"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from ... import audio as audio_mod
from ...agent import AgentError, DeepSeekLLM, SegmentTools, run_chat
from ..studio import sentences_to_timeline
from .models import ChatBody, _get_agent_runner, _get_studio, _song_or_404

if TYPE_CHECKING:
    from ..jobs import JobManager
    from ..studio import StudioManager

logger = logging.getLogger(__name__)

router = APIRouter()


def make_default_agent_runner(
    job_manager: JobManager,
) -> Callable[[dict[str, Any], Callable[[dict[str, Any]], None]], dict[str, Any]]:
    """构建默认的 DeepSeek 编辑助手执行器（每个 app 实例持有独立缓存）。"""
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

    return default_agent_runner


def _prepare_chat_payload(
    studio: StudioManager,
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
    except Exception as exc:
        logger.debug("合并编曲和弦到 music_profile 失败（song_id=%s）：%s", song_id, exc)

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
    studio: StudioManager,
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


@router.get("/api/songs/{song_id}/profile")
async def get_song_profile(song_id: str, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    song = _song_or_404(studio, song_id)
    return studio.get_music_profile(song) or {}


@router.post("/api/songs/{song_id}/chat")
async def chat_song(song_id: str, body: ChatBody, request: Request) -> Dict[str, Any]:
    studio = _get_studio(request)
    agent_runner = _get_agent_runner(request)
    song = _song_or_404(studio, song_id)
    req_payload, vocals_path = _prepare_chat_payload(studio, song_id, song, body)
    events: List[Dict[str, Any]] = []
    try:
        plan = await asyncio.to_thread(agent_runner, req_payload, events.append)
    except AgentError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"智能体解析失败：{exc}") from exc

    res = _dispatch_chat_plan(studio, song_id, vocals_path, plan)
    res["events"] = events
    return res


@router.post("/api/songs/{song_id}/chat/stream")
async def chat_song_stream(
    song_id: str,
    body: ChatBody,
    request: Request,
) -> StreamingResponse:
    studio = _get_studio(request)
    agent_runner = _get_agent_runner(request)
    song = _song_or_404(studio, song_id)
    req_payload, vocals_path = _prepare_chat_payload(studio, song_id, song, body)
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Optional[tuple[str, Dict[str, Any]]]] = asyncio.Queue()

    def emit(ev: Dict[str, Any]) -> None:
        etype = str((ev or {}).get("type") or "status")
        loop.call_soon_threadsafe(queue.put_nowait, (etype, ev))

    def _worker() -> None:
        try:
            plan = agent_runner(req_payload, emit)
            loop.call_soon_threadsafe(queue.put_nowait, ("__plan_ready", plan))
        except AgentError as exc:
            loop.call_soon_threadsafe(queue.put_nowait, ("error", {"message": str(exc)}))
        except Exception as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                ("error", {"message": f"智能体解析失败：{exc}"}),
            )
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
                        res = _dispatch_chat_plan(studio, song_id, vocals_path, data)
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
                except Exception as exc:
                    logger.debug("chat/stream 后台任务清理异常：%s", exc)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
