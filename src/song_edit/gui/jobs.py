"""GUI 的任务队列：把 CLI 子命令当子进程跑，日志和进度流式回传。

为什么跑子进程而不是直接调 pipeline 函数：

- 和终端里敲命令走的是同一条代码路径，行为不会漂移
- 模型把显存吃满或者直接崩掉，也炸不到 web 服务
- 取消任务时 kill 整个进程组就行，不用担心线程里卡着一个 CUDA 调用

进度来自 stderr 里的 `@@progress {...}` 单行 JSON，由 pipeline._progress
输出；它只在 SONG_EDIT_PROGRESS 环境变量存在时才打，所以手敲命令时终端
里不会多出机器格式的行。
"""
from __future__ import annotations

import json
import logging
import os
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from ..runtime import (
    DEFAULT_KILL_GRACE_S,
    INHERIT_PGID_ENV,
    REPO,
    list_pgid_alive_pids,
    safe_signal_pgid,
    terminate_process_group,
)

logger = logging.getLogger(__name__)

TERMINAL = frozenset({"done", "failed", "cancelled"})
PROGRESS_PREFIX = "@@progress "

# 排队久了任务会堆内存，超过这个数量就丢掉最早的已完成任务
MAX_KEPT_JOBS = 60


def normalize_gpu_id(gpu: Any) -> int | None:
    """将显式 GPU 编号规范化为非负整数；无法静态确定实际 GPU 时返回 ``None``。"""
    if gpu is None or isinstance(gpu, bool):
        return None
    if isinstance(gpu, int):
        return gpu if gpu >= 0 else None
    if isinstance(gpu, str):
        text = gpu.strip()
        if text.isdigit():
            return int(text)
    return None


class GpuCoordinator:
    """跨 asyncio（StudioManager）与后台线程（JobManager）的按卡 GPU 协调器。

    调度规则：
    - 显式同一张 GPU（如 ``gpu=0`` 与 ``gpu=0``）严格串行；
    - 显式不同 GPU（如 ``gpu=0`` 与 ``gpu=1``）允许并行；
    - 未指定或无法确定实际 GPU（``gpu=None``）走保守全局排他，与任意显式卡及未知卡互斥，
      防止自动选卡与显式任务抢占同一张卡；
    - ``status()`` 保留 ``busy`` / ``holder`` / ``queued`` 向后兼容字段，并附带各卡明细。
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._gpu_holders: dict[int, str] = {}
        self._wildcard_holder: str | None = None
        self._queued = 0

    def _can_acquire_locked(self, gpu_id: int | None) -> bool:
        if gpu_id is None:
            return self._wildcard_holder is None and not self._gpu_holders
        return self._wildcard_holder is None and gpu_id not in self._gpu_holders

    @property
    def is_busy(self) -> bool:
        with self._cond:
            return self._wildcard_holder is not None or bool(self._gpu_holders)

    def is_busy_for(self, gpu: Any = None) -> bool:
        gpu_id = normalize_gpu_id(gpu)
        with self._cond:
            return not self._can_acquire_locked(gpu_id)

    def acquire(
        self,
        holder: str,
        *,
        gpu: Any = None,
        cancel_check: Callable[[], bool] | None = None,
        poll_s: float = 0.05,
    ) -> bool:
        """阻塞等待目标 GPU（或未知卡全局排他槽）空闲并登记占用；等待中取消则返回 False。"""
        gpu_id = normalize_gpu_id(gpu)
        with self._cond:
            if not self._can_acquire_locked(gpu_id):
                self._queued += 1
                try:
                    while not self._can_acquire_locked(gpu_id):
                        if cancel_check is not None and cancel_check():
                            return False
                        self._cond.wait(timeout=poll_s)
                finally:
                    self._queued -= 1
            if cancel_check is not None and cancel_check():
                return False
            if gpu_id is None:
                self._wildcard_holder = holder
            else:
                self._gpu_holders[gpu_id] = holder
            return True

    def release(self, gpu: Any = None, *, holder: str | None = None) -> None:
        gpu_id = normalize_gpu_id(gpu)
        with self._cond:
            if gpu_id is None:
                if self._wildcard_holder is not None and (
                    holder is None or self._wildcard_holder == holder
                ):
                    self._wildcard_holder = None
                elif holder is not None:
                    for gid, cur in list(self._gpu_holders.items()):
                        if cur == holder:
                            self._gpu_holders.pop(gid, None)
                            break
            else:
                if gpu_id in self._gpu_holders and (
                    holder is None or self._gpu_holders[gpu_id] == holder
                ):
                    self._gpu_holders.pop(gpu_id, None)
            self._cond.notify_all()

    def wakeup(self) -> None:
        with self._cond:
            self._cond.notify_all()

    def status(self) -> dict[str, Any]:
        with self._cond:
            holders = dict(self._gpu_holders)
            busy = self._wildcard_holder is not None or bool(holders)
            if self._wildcard_holder is not None:
                primary_holder: str | None = self._wildcard_holder
            elif holders:
                primary_holder = holders[min(holders)]
            else:
                primary_holder = None
            return {
                "busy": busy,
                "holder": primary_holder,
                "queued": self._queued,
            }

    def detailed_status(self) -> dict[str, Any]:
        with self._cond:
            base = self.status()
            base["holders"] = dict(self._gpu_holders)
            base["wildcard_holder"] = self._wildcard_holder
            base["busy_gpus"] = sorted(self._gpu_holders.keys())
            return base


class JobError(ValueError):
    """参数不合法。上层直接回 400，消息面向用户。"""


# --------------------------------------------------------------------------
# 参数 -> 命令行
# --------------------------------------------------------------------------
def _num(value: Any) -> str:
    """浮点转命令行字符串，去掉 `69.6600` 这种尾巴。"""
    text = f"{float(value):.4f}".rstrip("0").rstrip(".")
    return text or "0"


def build_argv(kind: str, p: dict[str, Any]) -> list[str]:
    """把前端交上来的参数字典翻译成 CLI 参数。

    这里刻意只做翻译、不校验语义（区间长度、文本句数这些由 CLI 自己判断），
    免得同一条规则写两遍以后两边不一致。
    """
    argv: list[str] = []

    if kind == "edit":
        argv = [
            "edit",
            "--vocals", str(p["vocals"]),
            "--start", _num(p["start"]),
            "--end", _num(p["end"]),
            "--ref-text", str(p["ref_text"]),
            "--gen-text", str(p["gen_text"]),
            "--json",
        ]
        for key, flag in (
            ("seed", "--seed"),
            ("nfe_step", "--nfe-step"),
            ("cfg", "--cfg"),
            ("t_shift", "--t-shift"),
            ("max_stretch", "--max-stretch"),
        ):
            if p.get(key) is not None:
                argv += [flag, str(p[key])]

    elif kind == "melody":
        plan = p.get("plan") or {}
        op = plan.get("kind")
        argv = [
            "melody",
            "--vocals", str(p["vocals"]),
            "--start", _num(p["start"]),
            "--end", _num(p["end"]),
        ]
        if op is None:
            # 不指定操作 + dry_run = 只分析谱面，CLI 会自己用 identity
            if not p.get("dry_run"):
                raise JobError("melody 任务要么给旋律操作，要么带 dry_run 只分析")
        elif op == "transpose":
            argv += ["--transpose", str(int(plan["value"]))]
        elif op == "invert":
            argv += ["--invert"]
        elif op == "retrograde":
            argv += ["--retrograde"]
        elif op == "notes":
            argv += ["--notes", " ".join(str(int(v)) for v in plan["value"])]
        else:
            raise JobError(f"未知的旋律操作：{op!r}")
        argv.append("--json")
        if p.get("max_jump") is not None:
            argv += ["--max-jump", str(int(p["max_jump"]))]
        if p.get("backend"):
            argv += ["--backend", str(p["backend"])]
        if p.get("no_fp16"):
            argv += ["--no-fp16"]
        # 界面上「分析这段」用的就是 dry-run：只抽出谱面算新音高，不合成。
        # 第一次跑要预处理（慢），之后走缓存，毫秒级返回。
        if p.get("dry_run"):
            argv += ["--dry-run"]

    elif kind == "asr":
        argv = [
            "transcribe",
            "--vocals", str(p["vocals"]),
            "--start", _num(p["start"]),
            "--end", _num(p["end"]),
            "--json",
        ]

    elif kind == "timeline":
        argv = [
            "transcribe",
            "--vocals", str(p["vocals"]),
            "--timeline",
            "--json",
        ]
        if p.get("force"):
            argv.append("--force")

    elif kind == "separate":
        argv = ["separate", "--input", str(p["input"]), "--json"]
        if p.get("out_dir"):
            argv += ["--out-dir", str(p["out_dir"])]
        if p.get("device"):
            argv += ["--device", str(p["device"])]

    elif kind == "mix":
        argv = [
            "mix",
            "--vocals-original", str(p["vocals_original"]),
            "--vocals-edited", str(p["vocals_edited"]),
        ]
        if p.get("mix"):
            argv += ["--mix", str(p["mix"])]
        if p.get("out"):
            argv += ["--out", str(p["out"])]
        argv.append("--json")
        if p.get("accompaniment"):
            argv += ["--accompaniment", str(p["accompaniment"])]
        if p.get("mode"):
            argv += ["--mode", str(p["mode"])]
        if p.get("vocal_gain") is not None:
            argv += ["--vocal-gain", _num(p["vocal_gain"])]
        if p.get("accomp_gain") is not None:
            argv += ["--accomp-gain", _num(p["accomp_gain"])]

    else:
        raise JobError(f"未知的任务类型：{kind!r}（支持 edit / melody / separate / mix / asr / timeline）")

    # --gpu 是所有子命令共用的
    if p.get("gpu") is not None:
        argv += ["--gpu", str(int(p["gpu"]))]

    return [sys.executable, "-m", "song_edit.cli", *argv]


# --------------------------------------------------------------------------
# 单个任务
# --------------------------------------------------------------------------
class Job:
    """一次子进程执行。状态和日志都加锁，因为 web 线程在读、worker 在写。"""

    def __init__(self, *, kind: str, argv: list[str], params: dict[str, Any]) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.kind = kind
        self.argv = argv
        self.params = params

        self.status = "queued"
        self.stage = "排队中"
        self.pct = 0.0
        self.result: Any = None
        self.error: str | None = None
        self.cancel_requested = False

        self.created_at = time.time()
        self.started_at: float | None = None
        self.finished_at: float | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.pgid: int | None = None
        self.sigterm_sent_at: float | None = None
        self._kill_timer: threading.Timer | None = None
        self._worker_claimed = False

        self._log: list[dict[str, Any]] = []
        self._seq = 0
        self._lock = threading.Lock()

        self.add_log(f"$ {' '.join(argv)}", "system")

    # ---- 日志 / 进度 ----
    def add_log(self, text: str, stream: str = "stderr") -> None:
        with self._lock:
            self._seq += 1
            self._log.append({
                "seq": self._seq,
                "t": round(self._elapsed(), 3),
                "stream": stream,
                "text": text,
            })

    def set_stage(self, stage: str, pct: float | None = None) -> None:
        with self._lock:
            if stage:
                self.stage = stage
            if pct is not None:
                # 进度只许前进，避免某个阶段算出来的百分比往回跳
                self.pct = max(self.pct, min(1.0, float(pct)))

    def _elapsed(self) -> float:
        return time.time() - (self.started_at or self.created_at)

    @property
    def finished(self) -> bool:
        return self.status in TERMINAL

    # ---- 快照 ----
    def snapshot(self, since: int = 0, *, full: bool = False) -> dict[str, Any]:
        """front 端的轮询单位。since 之后的日志才会带上，避免每次全量重传。"""
        with self._lock:
            data: dict[str, Any] = {
                "id": self.id,
                "kind": self.kind,
                "status": self.status,
                "stage": self.stage,
                "pct": round(self.pct, 4),
                "created_at": self.created_at,
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "elapsed_s": round(self._elapsed(), 2) if self.started_at else 0.0,
                "params": self.params,
                "next_seq": self._seq,
                "log": [e for e in self._log if e["seq"] > since],
                "error": self.error,
            }
            # result / argv 只在结束帧（或显式请求）才带，平时没必要每 0.4s 传一遍
            if full or self.finished:
                data["result"] = self.result
                data["argv"] = self.argv
            return data


# --------------------------------------------------------------------------
# 队列 + worker
# --------------------------------------------------------------------------
class JobManager:
    """串行执行任务。

    默认 max_concurrent=1：交互式编辑一次只跑一个区间，串行最省心，也不会
    出现两个任务抢同一张卡把显存撑爆。真要并行就把 gpu 指定开。
    """

    def __init__(
        self,
        *,
        max_concurrent: int = 1,
        gpu_coordinator: GpuCoordinator | None = None,
        kill_grace_s: float = DEFAULT_KILL_GRACE_S,
    ) -> None:
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []
        self._guard = threading.Lock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._gpu_coordinator = gpu_coordinator
        self._max_concurrent = max(1, int(max_concurrent))
        self._kill_grace_s = max(0.0, float(kill_grace_s))
        for i in range(self._max_concurrent):
            threading.Thread(target=self._worker, name=f"job-worker-{i}", daemon=True).start()

    # ---- 对外接口 ----
    def submit(self, kind: str, params: dict[str, Any]) -> Job:
        argv = build_argv(kind, params)
        job = Job(kind=kind, argv=argv, params=params)
        with self._guard:
            self._jobs[job.id] = job
            self._order.append(job.id)
            self._prune_locked()
        self._queue.put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._guard:
            return self._jobs.get(job_id)

    def list(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._guard:
            ids = self._order[-limit:][::-1]
            jobs = [self._jobs[i] for i in ids if i in self._jobs]
        # 列表页不要日志正文，只给个摘要
        return [
            {
                "id": j.id,
                "kind": j.kind,
                "status": j.status,
                "stage": j.stage,
                "pct": round(j.pct, 4),
                "created_at": j.created_at,
                "params": j.params,
                "error": j.error,
            }
            for j in jobs
        ]

    def _signal_job_cancel_locked(self, job: Job) -> tuple[int | None, bool]:
        pgid = job.pgid
        should_signal = False
        if pgid is not None and job.sigterm_sent_at is None:
            job.sigterm_sent_at = time.monotonic()
            should_signal = True
        return pgid, should_signal

    def _dispatch_cancel_signal(self, job: Job, pgid: int) -> None:
        """非阻塞向整个进程组发 SIGTERM，并安排后台定时器在宽限后升级 SIGKILL。"""
        safe_signal_pgid(pgid, signal.SIGTERM)
        timer = threading.Timer(
            self._kill_grace_s,
            _kill_pgid_if_alive,
            args=(pgid,),
        )
        timer.daemon = True
        with self._guard:
            if job.pgid == pgid:
                old = job._kill_timer
                if old is not None:
                    old.cancel()
                job._kill_timer = timer
                timer.start()

    def cancel(self, job_id: str) -> bool:
        with self._guard:
            job = self._jobs.get(job_id)
            if job is None or job.finished:
                return False
            job.cancel_requested = True
            pgid, should_signal = self._signal_job_cancel_locked(job)
            if pgid is None and not job._worker_claimed:
                # 还在排队未被 worker 领取，直接标记即可
                job.status = "cancelled"
                job.stage = "已取消"
                job.finished_at = time.time()

        if self._gpu_coordinator is not None:
            self._gpu_coordinator.wakeup()
        if pgid is not None and should_signal:
            self._dispatch_cancel_signal(job, pgid)
        return True

    def shutdown(self) -> None:
        for _ in range(self._max_concurrent):
            self._queue.put(None)

    # ---- 内部 ----
    def _prune_locked(self) -> None:
        while len(self._order) > MAX_KEPT_JOBS:
            old = self._order.pop(0)
            job = self._jobs.get(old)
            if job is not None and not job.finished:
                # 还在跑的任务不能丢，放回去
                self._order.append(old)
                break
            self._jobs.pop(old, None)

    def _worker(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                return
            with self._guard:
                job = self._jobs.get(job_id)
                if job is None or job.cancel_requested or job.finished:
                    if job is not None and job.cancel_requested and not job.finished:
                        job.status = "cancelled"
                        job.stage = "已取消"
                        job.finished_at = job.finished_at or time.time()
                    continue
                job._worker_claimed = True
            self._run(job)

    def _run(self, job: Job) -> None:
        coordinator = self._gpu_coordinator
        job_gpu = normalize_gpu_id(job.params.get("gpu"))
        holder = f"agent:{job.kind}:{job.id}"
        acquired = False
        if coordinator is not None:
            if coordinator.is_busy_for(job_gpu):
                job.set_stage("等待 GPU 空闲", 0.0)
            acquired = coordinator.acquire(
                holder,
                gpu=job_gpu,
                cancel_check=lambda: job.cancel_requested,
            )
            if not acquired:
                with self._guard:
                    job.status = "cancelled"
                    job.stage = "已取消"
                    job.finished_at = job.finished_at or time.time()
                return
        try:
            self._run_subprocess(job)
        finally:
            if acquired and coordinator is not None:
                coordinator.release(gpu=job_gpu, holder=holder)

    def _run_subprocess(self, job: Job) -> None:
        with self._guard:
            if job.cancel_requested:
                job.status = "cancelled"
                job.stage = "已取消"
                job.finished_at = job.finished_at or time.time()
                return
            job.status = "running"
            job.started_at = time.time()
        job.set_stage("启动中", 0.01)

        env = os.environ.copy()
        env["SONG_EDIT_PROGRESS"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env[INHERIT_PGID_ENV] = "1"

        try:
            proc = subprocess.Popen(
                job.argv,
                cwd=str(REPO),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except OSError as exc:
            job.status = "failed"
            job.error = f"启动失败：{exc}"
            job.stage = "启动失败"
            job.finished_at = time.time()
            return

        pgid = proc.pid
        proc._song_edit_own_pgid = True  # type: ignore[attr-defined]
        proc._song_edit_pgid = pgid  # type: ignore[attr-defined]
        with self._guard:
            job.proc = proc
            job.pgid = pgid
            already_cancelled = job.cancel_requested
            if already_cancelled and job.sigterm_sent_at is None:
                job.sigterm_sent_at = time.monotonic()
        if already_cancelled:
            self._dispatch_cancel_signal(job, pgid)

        out_chunks: list[str] = []
        t_out = threading.Thread(target=_pump_stdout, args=(job, proc.stdout, out_chunks), daemon=True)
        t_err = threading.Thread(target=_pump_stderr, args=(job, proc.stderr), daemon=True)
        t_out.start()
        t_err.start()

        returncode = -1
        try:
            returncode = proc.wait()
            t_out.join(timeout=5)
            t_err.join(timeout=5)
        finally:
            with self._guard:
                timer = job._kill_timer
                job._kill_timer = None
                sigterm_sent_at = job.sigterm_sent_at
                cancel_requested = job.cancel_requested
            if timer is not None:
                timer.cancel()
            # 无论组长是否提前退出、后代是否关闭管道或忽略 SIGTERM，
            # 必须在释放 GPU 协调器前确认整个进程组无存活成员。
            if cancel_requested or proc.poll() is None or list_pgid_alive_pids(pgid):
                if sigterm_sent_at is not None:
                    rem_grace = max(0.0, self._kill_grace_s - (time.monotonic() - sigterm_sent_at))
                    already_sent = True
                else:
                    rem_grace = self._kill_grace_s
                    already_sent = False
                terminate_process_group(
                    pgid,
                    proc=proc,
                    grace_s=rem_grace,
                    sigterm_already_sent=already_sent,
                )
            t_out.join(timeout=2)
            t_err.join(timeout=2)
            with self._guard:
                job.proc = None
                job.pgid = None
            job.finished_at = time.time()

        if job.cancel_requested:
            job.status = "cancelled"
            job.stage = "已取消"
            job.add_log("任务已被用户取消", "system")
            return

        if returncode != 0:
            job.status = "failed"
            job.error = f"退出码 {returncode}"
            job.stage = "失败"
            return

        text = "".join(out_chunks).strip()
        if text:
            try:
                job.result = json.loads(text)
            except json.JSONDecodeError:
                # 有的子命令 --json 输出被别的打印污染了，退化成日志
                job.add_log(text, "stdout")
        job.status = "done"
        job.set_stage("完成", 1.0)


# --------------------------------------------------------------------------
# 子进程泵
# --------------------------------------------------------------------------
def _pump_stdout(job: Job, pipe: Any, chunks: list[str]) -> None:
    """stdout 是给机器看的 manifest，攒起来最后一次性 json.loads。"""
    if pipe is None:
        return
    try:
        for line in pipe:
            chunks.append(line)
    except (ValueError, OSError):
        pass
    finally:
        try:
            pipe.close()
        except (OSError, ValueError) as exc:
            logger.debug("关闭子进程 stdout 管道失败：%s", exc)


def _pump_stderr(job: Job, pipe: Any) -> None:
    if pipe is None:
        return
    try:
        for raw in pipe:
            line = raw.rstrip("\n")
            if not line:
                continue
            if line.startswith(PROGRESS_PREFIX):
                try:
                    payload = json.loads(line[len(PROGRESS_PREFIX):])
                except json.JSONDecodeError:
                    job.add_log(line, "stderr")
                    continue
                job.set_stage(payload.get("msg") or payload.get("stage", ""), payload.get("pct"))
            else:
                job.add_log(line, "stderr")
    except (ValueError, OSError):
        pass
    finally:
        try:
            pipe.close()
        except (OSError, ValueError) as exc:
            logger.debug("关闭子进程 stderr 管道失败：%s", exc)


def _kill_pgid_if_alive(pgid: int) -> None:
    """后台定时器补刀：即使组长已退出，只要进程组仍有活后代就发送 SIGKILL。"""
    if list_pgid_alive_pids(pgid):
        safe_signal_pgid(pgid, signal.SIGKILL)


def _kill_tree(proc: subprocess.Popen, sig: int) -> None:
    """杀整个进程组：song-edit 下面还套着 envs/xxx/python 那层。"""
    pgid = getattr(proc, "_song_edit_pgid", None)
    if pgid is None:
        try:
            pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, PermissionError, OSError):
            pgid = None
    if pgid is not None and pgid != os.getpgrp():
        safe_signal_pgid(int(pgid), sig)
        return
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(sig)
    except (ProcessLookupError, OSError):
        pass


def _kill_tree_if_alive(proc: subprocess.Popen) -> None:
    pgid = getattr(proc, "_song_edit_pgid", None)
    if pgid is not None and pgid != os.getpgrp():
        _kill_pgid_if_alive(int(pgid))
    elif proc.poll() is None:
        _kill_tree(proc, signal.SIGKILL)
