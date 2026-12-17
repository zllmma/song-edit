"""主包公共运行时工具（torch-free）。

集中管理：
- 仓库根路径 ``REPO`` 与各独立推理环境路径 ``env_python()``；
- 子进程 CUDA / PYTHONPATH 环境变量构造 ``build_cuda_env()``；
- 可取消子进程执行与进程组清理（``CancellationToken`` / ``bind_cancel_token`` / ``run_subprocess``），
  使 Studio 任务取消能立即终止底层推理进程组，释放 GPU 显存；
- Worker stdout 末行 JSON 收据解析 ``parse_receipt()`` 与进度输出 ``emit_progress()``；
- 通用音频/音高纯数学工具 ``hz_to_midi()`` / ``rms()`` / ``match_rms()``。
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, overload

import numpy as np

REPO: Path = Path(__file__).resolve().parents[2]
PROGRESS_ENV = "SONG_EDIT_PROGRESS"

_tls = threading.local()


class ProcessCancelled(RuntimeError):
    """当前工作线程绑定的任务已被取消，子进程已终止。"""


def env_python(env_name: str) -> Path:
    """返回 ``envs/<env_name>/.venv/bin/python`` 路径。"""
    return REPO / "envs" / env_name / ".venv" / "bin" / "python"


def build_cuda_env(
    gpu: int | None = None,
    *,
    pythonpath: Sequence[str | Path] | None = None,
    extra: Mapping[str, str] | None = None,
    defaults: Mapping[str, str] | None = None,
    replace_pythonpath: bool = False,
) -> dict[str, str]:
    """构建推理子进程环境变量。"""
    env = os.environ.copy()
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if pythonpath:
        entries = [str(p) for p in pythonpath]
        if not replace_pythonpath:
            prev = env.get("PYTHONPATH")
            if prev:
                entries.append(prev)
        env["PYTHONPATH"] = os.pathsep.join(entries)
    if defaults:
        for key, value in defaults.items():
            env.setdefault(key, value)
    if extra:
        env.update(extra)
    return env


def emit_progress(stage: str, pct: float, msg: str = "") -> None:
    """结构化进度输出到 stderr（仅在设置 ``SONG_EDIT_PROGRESS`` 时启用）。"""
    if not os.environ.get(PROGRESS_ENV):
        return
    payload: dict[str, Any] = {"stage": stage, "pct": round(float(pct), 4)}
    if msg:
        payload["msg"] = msg
    print("@@progress " + json.dumps(payload, ensure_ascii=False), file=sys.stderr, flush=True)


def parse_receipt(
    stdout: str,
    *,
    err_cls: type[Exception] = RuntimeError,
    label: str = "worker",
    default: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """从 worker 标准输出末尾向前寻找 JSON 对象收据。"""
    for raw in reversed((stdout or "").splitlines()):
        line = raw.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    if default is not None:
        return dict(default)
    raise err_cls(f"{label} 未输出 JSON 收据，stdout 尾部：\n{(stdout or '')[-400:]}")


@overload
def hz_to_midi(hz: float) -> float: ...


@overload
def hz_to_midi(hz: np.ndarray) -> np.ndarray: ...


def hz_to_midi(hz: float | np.ndarray) -> float | np.ndarray:
    """将正频率（Hz）转换为连续 MIDI 音高（支持标量或 numpy 数组）。"""
    if isinstance(hz, np.ndarray):
        return 69.0 + 12.0 * np.log2(hz / 440.0)
    return 69.0 + 12.0 * math.log2(float(hz) / 440.0)


def rms(x: np.ndarray) -> float:
    """计算音频数组的均方根能量。"""
    if x.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def match_rms(src: np.ndarray, ref_rms: float, *, peak_limit: float = 0.92) -> np.ndarray:
    """将音频能量对齐到 ``ref_rms``，同时防止峰值超过 ``peak_limit``。"""
    cur = rms(src)
    if cur < 1e-8 or ref_rms < 1e-8:
        return src
    peak = max(float(np.max(np.abs(src))), 1e-8)
    gain = min(ref_rms / cur, peak_limit / peak)
    return src * gain


def kill_process_group(proc: subprocess.Popen[Any], grace_s: float = 1.5) -> None:
    """终止由 ``start_new_session=True`` 启动的子进程及其整个进程组。"""
    if proc.poll() is not None:
        return
    pgid: int | None = None
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(pgid if pgid is not None else os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=1.0)


class CancellationToken:
    """线程安全的任务取消令牌：取消时立即终止所有绑定在此令牌下的活动子进程组。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._procs: set[subprocess.Popen[Any]] = set()

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def register(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            if self._cancelled:
                should_kill = True
            else:
                self._procs.add(proc)
                should_kill = False
        if should_kill:
            kill_process_group(proc)
            raise ProcessCancelled("任务已取消")

    def unregister(self, proc: subprocess.Popen[Any]) -> None:
        with self._lock:
            self._procs.discard(proc)

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            procs = list(self._procs)
        for proc in procs:
            kill_process_group(proc)


def current_cancel_token() -> CancellationToken | None:
    """获取当前工作线程绑定的取消令牌（未绑定时返回 ``None``）。"""
    return getattr(_tls, "cancel_token", None)


@contextlib.contextmanager
def bind_cancel_token(token: CancellationToken | None) -> Iterator[CancellationToken | None]:
    """在当前线程上下文内绑定取消令牌，供底层 ``run_subprocess`` 自动挂接。"""
    prev = getattr(_tls, "cancel_token", None)
    _tls.cancel_token = token
    try:
        yield token
    finally:
        _tls.cancel_token = prev


def run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: str | Path | None = None,
    env: Mapping[str, str] | None = None,
    timeout: float | None = None,
    capture_output: bool = True,
    text: bool = True,
    encoding: str = "utf-8",
    errors: str = "replace",
    cancel_token: CancellationToken | None = None,
) -> subprocess.CompletedProcess[Any]:
    """启动独立进程组子进程，支持超时强杀与 ``CancellationToken`` 及时中止。"""
    token = cancel_token if cancel_token is not None else current_cancel_token()
    if token is not None and token.is_cancelled:
        raise ProcessCancelled("任务已取消")

    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd is not None else None,
        "env": dict(env) if env is not None else None,
        "start_new_session": True,
    }
    if capture_output:
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
    if text:
        popen_kwargs["text"] = True
        popen_kwargs["encoding"] = encoding
        popen_kwargs["errors"] = errors

    with subprocess.Popen(list(cmd), **popen_kwargs) as proc:
        if token is not None:
            token.register(proc)

        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            kill_process_group(proc)
            with contextlib.suppress(Exception):
                out, err = proc.communicate(timeout=1.0)
                exc.stdout = out
                exc.stderr = err
            if token is not None and token.is_cancelled:
                raise ProcessCancelled("任务已取消") from None
            raise
        finally:
            if token is not None:
                token.unregister(proc)

        if token is not None and token.is_cancelled:
            raise ProcessCancelled("任务已取消")

        return subprocess.CompletedProcess(
            args=list(cmd),
            returncode=proc.returncode,
            stdout=stdout,
            stderr=stderr,
        )
