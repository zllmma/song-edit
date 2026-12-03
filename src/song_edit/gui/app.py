"""FastAPI 应用：把 song_edit 的能力包成一组 HTTP 接口。

设计上刻意「薄」：区间长度、句子数、旋律参数这些语义校验全交给 CLI，
这里只负责三件事——路径白名单、任务排队、文件流。这样规则只有一处，
不会出现界面放过了、命令行报错的割裂感。

前端在 static/ 下，纯原生 JS，没有构建步骤也不引 CDN，内网断网可用。
"""
from __future__ import annotations

import asyncio
import json
import mimetypes
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .. import asr, audio, curve, pipeline, score as score_mod, workspace
from ..agent import AgentError, DeepSeekLLM, SegmentTools, describe as agent_describe, run_chat
from .jobs import REPO, JobError, JobManager

AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".m4a", ".aac", ".ogg", ".opus", ".aiff", ".aif"})
MAX_UPLOAD_BYTES = 200 * 1024 * 1024

_GPU_CACHE: tuple[float, list[dict[str, Any]]] | None = None


# 请求体模型必须是模块级：本文件开了 `from __future__ import annotations`，
# 注解是字符串，FastAPI 靠模块全局命名空间解析；定义在 create_app 里会解析失败，
# 表现是 body 被当成 query 参数，报 "Field required"。
class ProbeIn(BaseModel):
    path: str
    n: int = 2000


class PeaksIn(BaseModel):
    path: str
    start: float
    end: float
    n: int = 1600


class JobIn(BaseModel):
    kind: str
    params: dict[str, Any]


class CurveIn(BaseModel):
    output: str


class TrimIn(BaseModel):
    path: str
    start: float
    end: float
    threshold_db: float = -40.0
    margin_ms: float = 20.0


class TimelineIn(BaseModel):
    path: str


class HistoryDetailIn(BaseModel):
    out: str


def _hydrate_melody_slots(manifest: dict[str, Any]) -> dict[str, Any]:
    """为旧的改旋律 manifest 补齐 slots，方便历史回顾画钢琴卷帘。"""
    if manifest.get("slots") or not ("syllables" in manifest or "plan" in manifest):
        return manifest

    out = dict(manifest)
    artifacts = manifest.get("artifacts") or {}
    pre_dir = artifacts.get("pre")
    target_path = artifacts.get("target")
    if pre_dir and target_path:
        pre_meta = Path(pre_dir) / "metadata.json"
        target_file = Path(target_path)
        if pre_meta.is_file() and target_file.is_file():
            try:
                orig_segs = json.loads(pre_meta.read_text(encoding="utf-8"))
                targ_segs = json.loads(target_file.read_text(encoding="utf-8"))
                if orig_segs and targ_segs:
                    orig_score = score_mod.parse_segment(orig_segs[0])
                    targ_score = score_mod.parse_segment(targ_segs[0])
                    targ_pitches = targ_score.token_pitches
                    if len(orig_score.token_pitches) == len(targ_pitches):
                        tok_map = dict(enumerate(targ_pitches))
                        out["slots"] = pipeline._slot_rows(orig_score, tok_map)
                        return out
            except Exception:                               # noqa: BLE001 —— 缓存损坏时降级走 syllables
                pass

    syllables = manifest.get("syllables") or []
    out["slots"] = [
        {
            "i": k,
            "tok": k,
            "syl": int(s.get("i", k)),
            "text": str(s.get("text", "")),
            "orig": int(s["orig"]),
            "new": int(s["new"]),
        }
        for k, s in enumerate(syllables)
        if isinstance(s, dict) and "orig" in s and "new" in s
    ]
    return out


class AgentIn(BaseModel):
    """一句指令。history 只放纯文本，见 agent/loop.py 里的说明。"""

    path: str
    start: float | None = None
    end: float | None = None
    message: str
    history: list[dict[str, Any]] = Field(default_factory=list)
    gpu: int | None = None
    can_mix: bool = False


def _collapse_roots(roots: list[str | Path]) -> list[Path]:
    """把根目录列表去重、去嵌套，只留最外层的那几个。

    项目目录本来就在家目录底下，两个都留着没意义，提示信息也会很长。
    """
    out: list[Path] = []
    for raw in roots:
        try:
            r = Path(raw).expanduser().resolve()
        except OSError:
            continue
        # 已经被已有的根覆盖了
        if any(r == o or o in r.parents for o in out):
            continue
        # 反过来，这个根覆盖了已有的
        out = [o for o in out if not (o == r or r in o.parents)]
        out.append(r)
    return out


def _gpu_list(ttl: float = 5.0) -> list[dict[str, Any]]:
    """nvidia-smi 查一下卡的占用。5 秒缓存，免得界面轮询把 GPU 打满。"""
    global _GPU_CACHE
    now = time.time()
    if _GPU_CACHE is not None and now - _GPU_CACHE[0] < ttl:
        return _GPU_CACHE[1]

    query = "index,name,memory.total,memory.used,utilization.gpu"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        _GPU_CACHE = (now, [])
        return []

    gpus: list[dict[str, Any]] = []
    for line in out.stdout.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "memory_total_mb": int(parts[2]),
                "memory_used_mb": int(parts[3]),
                "util": int(parts[4]),
            })
        except ValueError:
            continue
    _GPU_CACHE = (now, gpus)
    return gpus


def create_app(
    *,
    extra_roots: tuple[str | Path, ...] = (),
    max_concurrent: int = 1,
    agent_runner: Callable[[dict[str, Any], Callable[[dict[str, Any]], None]], dict[str, Any]]
    | None = None,
) -> FastAPI:
    """建一个应用实例。

    extra_roots: 额外允许读写的目录。
                 默认放开项目目录 + 家目录（项目本身就在家目录底下，会被折叠成
                 家目录一项），日常找歌够用了；要摸别的地方用 --allow-root。
    agent_runner: 一轮 AI 指令解析。默认接 DeepSeek（缺 key 就报错），
                  测试里可以塞一个假的进来，不必联网。
    """
    roots = _collapse_roots([REPO, Path.home(), *extra_roots])
    manager = JobManager(max_concurrent=max_concurrent)
    static_dir = Path(__file__).parent / "static"

    # 识别/谱面结果跨请求复用：一次 ASR 冷启动 40 秒，多轮对话里不该重跑
    agent_cache: dict[tuple, Any] = {}

    def default_agent_runner(
        request: dict[str, Any], emit: Callable[[dict[str, Any]], None]
    ) -> dict[str, Any]:
        client = DeepSeekLLM.from_env()
        if not client.available:
            raise AgentError(
                "没配置 DEEPSEEK_API_KEY，AI 助手用不了。"
                "在启动服务的终端里 export 一下再重启。"
            )
        tools = SegmentTools(
            manager,
            path=request["path"],
            start=request.get("start"),
            end=request.get("end"),
            duration_s=request.get("duration_s"),
            can_mix=bool(request.get("can_mix")),
            gpu=request.get("gpu"),
            cache=agent_cache,
            emit=emit,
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
        )

    app = FastAPI(
        title="song-edit",
        version="0.1.0",
        # 默认的 /docs 会从 CDN 拉 swagger-ui，内网用不了，直接关掉
        docs_url=None,
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.manager = manager
    app.state.roots = roots
    app.state.agent_runner = agent_runner or default_agent_runner

    @app.middleware("http")
    async def freshen_static(request: Request, call_next):
        """前端资源不让浏览器自作主张缓存。

        Starlette 只发 ETag / Last-Modified，没有 Cache-Control，浏览器会
        按「距今多久」猜一个过期时间。结果就是改了 app.js、刷新页面却还是
        旧代码，新加的按钮带着 HTML 里写死的 disabled，怎么点都没反应。

        no-cache 不是「不缓存」，是「每次使用前必须拿 ETag 验一下」——
        没变化就是 304，几乎没开销。
        """
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    # ----------------------------------------------------------------------
    # 路径白名单
    # ----------------------------------------------------------------------
    def resolve(raw: str, *, must_exist: bool = True) -> Path:
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = REPO / p
        try:
            p = p.resolve()
        except OSError as exc:
            raise HTTPException(400, f"路径无法解析：{raw}") from exc
        if not any(p == r or r in p.parents for r in roots):
            allowed = "、".join(str(r) for r in roots)
            raise HTTPException(
                403,
                f"路径不在允许范围内：{p}\n"
                f"当前允许：{allowed}\n"
                f"要放开别的目录，启动时加 --allow-root <目录>（可以用 / 表示全部）。",
            )
        if must_exist and not p.exists():
            raise HTTPException(404, f"文件不存在：{p}")
        return p

    # ----------------------------------------------------------------------
    # 环境信息
    # ----------------------------------------------------------------------
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        envs = []
        env_root = REPO / "envs"
        if env_root.is_dir():
            for env_dir in sorted(env_root.iterdir()):
                if not env_dir.is_dir() or not (env_dir / "env.conf").is_file():
                    continue
                # 上游库各自一个 venv，位置是 envs/<name>/.venv
                ready = any(
                    (env_dir / sub / "bin" / "python").is_file()
                    for sub in (".venv", "")
                )
                envs.append({"name": env_dir.name, "ready": ready})
        return {
            "ok": True,
            "repo": str(REPO),
            "python": sys.version.split()[0],
            "roots": [str(r) for r in roots],
            "envs": envs,
            "gpus": _gpu_list(),
        }

    # ----------------------------------------------------------------------
    # 音频读取
    # ----------------------------------------------------------------------
    # 界面同一时刻只看一个文件，把解码结果缓存一份：拖选区时不用反复读盘。
    # MP3 每次 open 都要重新解析 ID3（慢，而且 libmpg123 会重复刷标签警告），
    # 缓存之后放大选区是微秒级。只保留当前一个文件，245s 立体声约 86MB。
    clip_cache: dict[str, tuple[tuple[int, int], audio.Clip]] = {}

    def current_clip(path: Path) -> audio.Clip:
        stat = path.stat()
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = clip_cache.get(str(path))
        if cached is not None and cached[0] == signature:
            return cached[1]
        clip = audio.load(path)
        clip_cache.clear()
        clip_cache[str(path)] = (signature, clip)
        return clip

    @app.post("/api/probe")
    def probe(body: ProbeIn) -> dict[str, Any]:
        """打开文件：元信息 + 全曲波形包络，一次读盘出全。"""
        p = resolve(body.path)
        if p.suffix.lower() not in AUDIO_EXTS:
            raise HTTPException(400, f"不支持的音频格式：{p.suffix or '(无后缀)'}")
        try:
            clip = current_clip(p)
        except Exception as exc:  # soundfile 对坏文件会抛各种异常
            raise HTTPException(400, f"读不了这个文件：{exc}") from exc
        mins, maxs = audio.envelope(clip, body.n)
        return {
            "path": str(p),
            **audio.describe(clip),
            "peaks": {"min": mins, "max": maxs},
        }

    @app.post("/api/peaks")
    def peaks(body: PeaksIn) -> dict[str, Any]:
        """选区放大后的波形细节。和 /api/probe 分开是为了两个分辨率互不牵制。"""
        p = resolve(body.path)
        if body.end <= body.start:
            raise HTTPException(400, "选区终点必须大于起点")
        try:
            clip = current_clip(p)
        except Exception as exc:
            raise HTTPException(400, f"读不了这个文件：{exc}") from exc
        if body.start >= clip.duration:
            raise HTTPException(400, f"选区起点超出文件时长（{clip.duration:.2f}s）")
        mins, maxs = audio.envelope(clip, body.n, start=body.start, end=body.end)
        return {"start": body.start, "end": body.end, "min": mins, "max": maxs}

    @app.post("/api/timeline")
    def timeline(body: TimelineIn) -> dict[str, Any]:
        """读取已缓存的整曲字级时间轴（只读缓存，不触发模型推理）。"""
        p = resolve(body.path)
        data = asr.load_cached_timeline(p)
        return {"cached": data is not None, "timeline": data}

    @app.get("/api/media")
    def media(path: str, download: bool = False) -> FileResponse:
        """音频流。默认 inline 给 <audio> 播，带 download=1 就变成下载。

        FileResponse 自带 Range 支持，播放器才能拖动进度条。
        """
        p = resolve(path)
        if p.suffix.lower() not in AUDIO_EXTS:
            raise HTTPException(400, "不是音频文件")
        mime = mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        return FileResponse(
            p,
            media_type=mime,
            filename=p.name,
            content_disposition_type="attachment" if download else "inline",
        )

    # ----------------------------------------------------------------------
    # 上传 / 浏览
    # ----------------------------------------------------------------------
    @app.post("/api/upload")
    async def upload(request: Request, name: str) -> dict[str, Any]:
        suffix = Path(name).suffix.lower()
        if suffix not in AUDIO_EXTS:
            raise HTTPException(400, f"不支持的音频格式：{suffix or '(无后缀)'}")

        dest_dir = REPO / "outputs" / "uploads"
        dest_dir.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^\w.\-]+", "_", Path(name).stem)[:60] or "upload"
        dest = dest_dir / f"{stem}{suffix}"
        index = 1
        while dest.exists():
            dest = dest_dir / f"{stem}-{index}{suffix}"
            index += 1

        size = 0
        try:
            with dest.open("wb") as fh:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(413, f"文件超过 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB")
                    fh.write(chunk)
        except HTTPException:
            dest.unlink(missing_ok=True)
            raise
        except OSError as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(500, f"写文件失败：{exc}") from exc

        if size == 0:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, "上传内容为空")
        return {"path": str(dest), "size": size}

    @app.get("/api/browse")
    def browse(path: str = "") -> dict[str, Any]:
        target = resolve(path or str(REPO))
        if target.is_file():
            target = target.parent

        entries = []
        try:
            children = sorted(target.iterdir(), key=lambda c: (not c.is_dir(), c.name.lower()))
        except OSError as exc:
            raise HTTPException(400, f"读不了目录：{exc}") from exc

        for child in children:
            if child.name.startswith("."):
                continue
            is_dir = child.is_dir()
            if not is_dir and child.suffix.lower() not in AUDIO_EXTS | {".json", ".txt"}:
                continue
            try:
                stat = child.stat()
            except OSError:
                continue
            entries.append({
                "name": child.name,
                "path": str(child),
                "dir": is_dir,
                "size": None if is_dir else stat.st_size,
                "mtime": stat.st_mtime,
            })
            if len(entries) >= 2000:
                break

        parent = "" if any(target == r for r in roots) else str(target.parent)
        return {"cwd": str(target), "parent": parent, "entries": entries}

    # ----------------------------------------------------------------------
    # AI 助手：一句话 -> 表单参数
    # ----------------------------------------------------------------------
    @app.get("/api/agent/info")
    def agent_info() -> dict[str, Any]:
        """界面用它决定要不要把指令框点亮，顺便提示 key 配没配。"""
        return agent_describe()

    @app.post("/api/agent/chat")
    async def agent_chat(body: AgentIn) -> StreamingResponse:
        """解析一句指令，把事件流回去。

        用 SSE 是因为中间会经历「思考中 -> 识别唱词(几十秒) -> 分析谱面 -> 结果」，
        一次 JSON 请求会让人干等且看不出卡在哪。格式和任务日志那套一样。
        """
        p = resolve(body.path)
        if (body.start is None) != (body.end is None):
            raise HTTPException(400, "区间起点和终点必须同时给出，或者都留空")
        if body.start is not None and body.end is not None and body.end <= body.start:
            raise HTTPException(400, "区间终点必须大于起点")
        message = (body.message or "").strip()
        if not message:
            raise HTTPException(400, "先说要怎么改")

        duration_s: float | None = None
        try:
            duration_s = round(audio.probe_duration(p), 3)
        except Exception:
            pass

        request = {
            "path": str(p),
            "start": body.start,
            "end": body.end,
            "duration_s": duration_s,
            "can_mix": body.can_mix,
            "message": message,
            "history": body.history,
            "gpu": body.gpu,
        }
        runner = app.state.agent_runner
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def emit(event: dict[str, Any]) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, event)
            except RuntimeError:            # 事件循环已经关了（服务在退出）
                pass

        def work() -> None:
            try:
                runner(request, emit)
            except Exception as exc:        # noqa: BLE001 —— 线程里的异常必须变成事件
                emit({"type": "error", "message": str(exc) or type(exc).__name__})
            finally:
                emit({"type": "end"})

        # 调模型和跑工具子进程都是阻塞的，扔到线程里，事件靠队列回到事件循环
        threading.Thread(target=work, name="agent-chat", daemon=True).start()

        async def stream():
            while True:
                event = await queue.get()
                yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                if event.get("type") == "end":
                    return

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    # ----------------------------------------------------------------------
    # 任务
    # ----------------------------------------------------------------------
    @app.post("/api/trim")
    def trim_selection(body: TrimIn) -> dict[str, Any]:
        """把选区两端贴到真正发声的地方，中间不动。"""
        p = resolve(body.path)
        if body.end <= body.start:
            raise HTTPException(400, "选区终点必须大于起点")
        try:
            clip = current_clip(p)
        except Exception as exc:
            raise HTTPException(400, f"读不了这个文件：{exc}") from exc

        segment = audio.slice_clip(clip, body.start, body.end)
        bounds = audio.voiced_bounds(
            segment,
            threshold_db=body.threshold_db,
            margin_s=body.margin_ms / 1000.0,
        )
        if bounds is None:
            raise HTTPException(
                400, f"这段里没检测到声音（阈值 {body.threshold_db:g} dBFS）"
            )

        new_start = round(body.start + bounds[0], 3)
        new_end = round(body.start + bounds[1], 3)

        # 再量一次，看还有多少没裁掉。判断依据是「这个阈值下已经到边界了，
        # 但实际还有更低电平的残留」——用户可以据此换更严格的档位。
        residual = audio.voiced_bounds(
            audio.slice_clip(clip, new_start, new_end), margin_s=0.0,
        )
        res_head = res_tail = 0.0
        if residual is not None:
            res_head = round(residual[0], 3)
            res_tail = round((new_end - new_start) - residual[1], 3)

        return {
            "start": new_start,
            "end": new_end,
            "removed_head": round(bounds[0], 3),
            "removed_tail": round(body.end - body.start - bounds[1], 3),
            "duration": round(new_end - new_start, 3),
            "residual_head": res_head,
            "residual_tail": res_tail,
        }

    @app.get("/api/history")
    def history(limit: int = 200) -> list[dict[str, Any]]:
        """运行历史。读 index.jsonl，不扫盘。"""
        rows = workspace.read_index()
        rows.reverse()                      # 最新的在前
        out: list[dict[str, Any]] = []
        for row in rows[: max(1, min(limit, 1000))]:
            item = dict(row)
            rel = item.get("out")
            if rel:
                item["out"] = str((workspace.OUTPUTS / rel).resolve())
            out.append(item)
        return out

    @app.post("/api/history/detail")
    def history_detail(body: HistoryDetailIn) -> dict[str, Any]:
        """读取单条历史产物对应的 manifest.json，并在需要时补齐旋律槽位。"""
        p = resolve(body.out)
        meta_path = workspace.find_manifest(p)
        if meta_path is None:
            candidate = p.parent / workspace.MANIFEST
            if candidate.is_file():
                meta_path = candidate
        if meta_path is None or not meta_path.is_file():
            return {"manifest": None}
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {"manifest": None}
        if not isinstance(data, dict):
            return {"manifest": None}
        return {"manifest": _hydrate_melody_slots(data), "manifest_path": str(meta_path)}

    @app.post("/api/melody/curve")
    def melody_curve(body: CurveIn) -> dict[str, Any]:
        """拿一条改旋律结果，返回原曲 / 期望 / 实际三条旋律曲线。

        工作区就是产物所在的目录（edit_melody 默认把 edited_vocals.wav
        写在工作区根上），里面 pre/、target.json、svs/ 都是现成的。
        """
        p = resolve(body.output)
        try:
            return curve.melody_curves(p.parent)
        except curve.CurveError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/jobs")
    def create_job(body: JobIn) -> dict[str, Any]:
        try:
            job = manager.submit(body.kind, body.params)
        except JobError as exc:
            raise HTTPException(400, str(exc)) from exc
        except KeyError as exc:
            # build_argv 直接下标取值，缺参数就是个 KeyError
            raise HTTPException(400, f"缺少参数：{exc}") from exc
        return job.snapshot(full=True)

    @app.get("/api/jobs")
    def list_jobs(limit: int = 30) -> list[dict[str, Any]]:
        return manager.list(limit)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "任务不存在")
        return job.snapshot(full=True)

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str, since: int = 0) -> StreamingResponse:
        job = manager.get(job_id)
        if job is None:
            raise HTTPException(404, "任务不存在")

        async def stream():
            cursor = since
            while True:
                snap = job.snapshot(cursor)
                cursor = snap["next_seq"]
                yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                if job.finished:
                    return
                await asyncio.sleep(0.4)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                # nginx 之类反代要关掉缓冲，否则事件会攒着一起到
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        return {"ok": manager.cancel(job_id)}

    # ----------------------------------------------------------------------
    # 静态文件
    # ----------------------------------------------------------------------
    if static_dir.is_dir():
        app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def index() -> FileResponse:
        page = static_dir / "index.html"
        if not page.is_file():
            raise HTTPException(500, "前端文件缺失（src/song_edit/gui/static/index.html）")
        return FileResponse(page, media_type="text/html")

    return app
