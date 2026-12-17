"""主包公共运行时工具（torch-free）。

集中管理：
- 仓库根路径 ``REPO`` 与各独立推理环境路径 ``env_python()``；
- 子进程 CUDA / PYTHONPATH 环境变量构造 ``build_cuda_env()``；
- 可取消子进程执行与进程组/进程树清理（``CancellationToken`` / ``bind_cancel_token`` /
  ``run_subprocess`` / ``terminate_process_group`` / ``terminate_process_tree``），
  确保 Studio 与 JobManager->CLI->worker 嵌套取消/超时无残留进程、不提前释放锁、不误杀调用者，
  且取消调用本身非阻塞；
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
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, overload

import numpy as np

REPO: Path = Path(__file__).resolve().parents[2]
PROGRESS_ENV = "SONG_EDIT_PROGRESS"
INHERIT_PGID_ENV = "SONG_EDIT_INHERIT_PGID"
DEFAULT_KILL_GRACE_S = 1.5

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
    replace_pythonpath: bool = False,
    defaults: Mapping[str, str] | None = None,
    extra: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """构建推理子进程环境变量。

    Parameters
    ----------
    gpu:
        若提供则覆盖 ``CUDA_VISIBLE_DEVICES``。
    pythonpath:
        要注入 ``PYTHONPATH`` 的路径序列；默认追加到既有 ``PYTHONPATH`` 前面，
        ``replace_pythonpath=True`` 时直接覆盖。
    defaults:
        仅在对应变量未设置时写入（``setdefault``），适合模型缓存目录等默认值。
    extra:
        强制覆盖写入的环境变量。
    """
    env = os.environ.copy()
    if defaults:
        for key, val in defaults.items():
            env.setdefault(key, val)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if pythonpath:
        entries = [str(p) for p in pythonpath]
        if not replace_pythonpath:
            prev = env.get("PYTHONPATH")
            if prev:
                entries.append(prev)
        env["PYTHONPATH"] = os.pathsep.join(entries)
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
    """将正频率（Hz，标量或 numpy 数组）转换为连续 MIDI 音高。"""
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


# --------------------------------------------------------------------------
# 进程组 / 进程树探测与安全终止（避免孤儿残留，绝不误杀调用者）
# --------------------------------------------------------------------------
def _read_proc_stat(pid: int) -> tuple[str, int, int] | None:
    """读取 Linux ``/proc/<pid>/stat``，返回 ``(state, ppid, pgrp)``；不可用返回 None。"""
    try:
        raw = Path(f"/proc/{pid}/stat").read_text(encoding="ascii", errors="ignore")
    except OSError:
        return None
    rparen = raw.rfind(")")
    if rparen < 0:
        return None
    fields = raw[rparen + 2 :].split()
    if len(fields) < 3:
        return None
    try:
        return fields[0], int(fields[1]), int(fields[2])
    except ValueError:
        return None


def _iter_proc_stats() -> Iterator[tuple[int, str, int, int]]:
    """枚举当前系统可见进程 ``(pid, state, ppid, pgrp)``（仅 Linux ``/proc``）。"""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return
    for entry in entries:
        name = entry.name
        if not name.isdigit():
            continue
        pid = int(name)
        info = _read_proc_stat(pid)
        if info is not None:
            yield pid, info[0], info[1], info[2]


def pid_is_alive(pid: int) -> bool:
    """判断单个 PID 是否仍为非僵尸活进程。"""
    if pid <= 0:
        return False
    if Path("/proc").is_dir():
        info = _read_proc_stat(pid)
        return info is not None and info[0] not in ("Z", "X")
    try:
        os.kill(pid, 0)
        return True
    except PermissionError:
        return True
    except ProcessLookupError:
        return False
    except OSError:
        return False


def list_pgid_alive_pids(pgid: int, *, exclude_self: bool = True) -> list[int]:
    """列出指定进程组 ``pgid`` 中所有非僵尸活进程 PID。"""
    if pgid <= 0:
        return []
    me = os.getpid()
    if not (exclude_self and pgid == os.getpgrp()):
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return []
        except PermissionError:
            pass
        except OSError:
            return []
    if Path("/proc").is_dir():
        out: list[int] = []
        for pid, state, _ppid, pgrp in _iter_proc_stats():
            if pgrp != pgid or state in ("Z", "X"):
                continue
            if exclude_self and pid == me:
                continue
            out.append(pid)
        return out
    if exclude_self and pgid == os.getpgrp():
        return []
    try:
        os.killpg(pgid, 0)
        return [pgid]
    except PermissionError:
        return [pgid]
    except (ProcessLookupError, OSError):
        return []


def list_descendant_pids(root_pid: int) -> list[int]:
    """返回 ``root_pid`` 的全部非僵尸子孙 PID（不含 ``root_pid`` 和当前进程）。"""
    if root_pid <= 0 or not Path("/proc").is_dir():
        return []
    me = os.getpid()
    children: dict[int, list[int]] = {}
    for pid, state, ppid, _pgrp in _iter_proc_stats():
        if state in ("Z", "X") or pid == me:
            continue
        children.setdefault(ppid, []).append(pid)
    result: list[int] = []
    seen: set[int] = {root_pid, me}
    queue = list(children.get(root_pid, ()))
    while queue:
        cur = queue.pop()
        if cur in seen:
            continue
        seen.add(cur)
        result.append(cur)
        queue.extend(children.get(cur, ()))
    return result


def safe_signal_pgid(pgid: int, sig: int) -> None:
    """安全向独立进程组发信号：若 ``pgid`` 与当前调用者同组则绝不发送。"""
    if pgid <= 0 or pgid == os.getpgrp():
        return
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, sig)


def safe_signal_pids(pids: Iterable[int], sig: int) -> None:
    """安全向指定 PID 集合发信号，严格排除当前调用者进程。"""
    me = os.getpid()
    for pid in pids:
        if pid <= 0 or pid == me:
            continue
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.kill(pid, sig)


def terminate_process_tree(
    proc: subprocess.Popen[Any] | None = None,
    *,
    root_pid: int | None = None,
    extra_pids: Iterable[int] = (),
    grace_s: float = DEFAULT_KILL_GRACE_S,
    sigterm_already_sent: bool = False,
) -> None:
    """终止指定子进程及其全部后代进程树（绝不调用 ``killpg``，不误杀同组调用者）。"""
    me = os.getpid()
    target_root = proc.pid if proc is not None else (root_pid or 0)
    tracked: set[int] = {p for p in extra_pids if p > 0 and p != me}
    if target_root > 0 and target_root != me:
        tracked.add(target_root)
        tracked.update(list_descendant_pids(target_root))

    def _collect_alive() -> list[int]:
        if proc is not None:
            proc.poll()
        if target_root > 0 and target_root != me:
            tracked.update(list_descendant_pids(target_root))
        alive = [p for p in tracked if pid_is_alive(p)]
        if proc is not None and proc.poll() is None and proc.pid not in alive and proc.pid != me:
            alive.append(proc.pid)
        return alive

    alive = _collect_alive()
    if not alive:
        return

    if not sigterm_already_sent:
        safe_signal_pids(alive, signal.SIGTERM)

    deadline = time.monotonic() + max(0.0, float(grace_s))
    while True:
        alive = _collect_alive()
        if not alive:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.02, remaining))

    # 宽限到期仍存活（例如后代忽略 SIGTERM）：升级为 SIGKILL 并等待彻底退出
    kill_deadline = time.monotonic() + 3.0
    while True:
        alive = _collect_alive()
        if not alive:
            break
        safe_signal_pids(alive, signal.SIGKILL)
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=0.05)
        if time.monotonic() >= kill_deadline:
            break
        time.sleep(0.02)
    if proc is not None and proc.poll() is None:
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=1.0)


def terminate_process_group(
    pgid: int,
    *,
    proc: subprocess.Popen[Any] | None = None,
    extra_pids: Iterable[int] = (),
    grace_s: float = DEFAULT_KILL_GRACE_S,
    sigterm_already_sent: bool = False,
) -> None:
    """彻底清理独立进程组 ``pgid``（含组长已退出、后代关闭管道并忽略 SIGTERM 的情形）。"""
    if pgid <= 0 or pgid == os.getpgrp():
        terminate_process_tree(
            proc,
            extra_pids=extra_pids,
            grace_s=grace_s,
            sigterm_already_sent=sigterm_already_sent,
        )
        return

    me = os.getpid()
    tracked_extra: set[int] = {p for p in extra_pids if p > 0 and p != me}

    def _collect_alive() -> list[int]:
        if proc is not None:
            proc.poll()
            if proc.pid > 0 and proc.pid != me:
                tracked_extra.update(list_descendant_pids(proc.pid))
        alive_set = set(list_pgid_alive_pids(pgid))
        for p in list(tracked_extra):
            if pid_is_alive(p):
                alive_set.add(p)
        if proc is not None and proc.poll() is None and proc.pid != me:
            alive_set.add(proc.pid)
        return sorted(alive_set)

    alive = _collect_alive()
    if not alive:
        return

    if not sigterm_already_sent:
        safe_signal_pgid(pgid, signal.SIGTERM)
        safe_signal_pids(alive, signal.SIGTERM)

    deadline = time.monotonic() + max(0.0, float(grace_s))
    while True:
        alive = _collect_alive()
        if not alive:
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.02, remaining))

    # 宽限期满仍存活：向整组及追踪后代补发 SIGKILL，等待全部退出后才返回
    kill_deadline = time.monotonic() + 3.0
    while True:
        alive = _collect_alive()
        if not alive:
            break
        safe_signal_pgid(pgid, signal.SIGKILL)
        safe_signal_pids(alive, signal.SIGKILL)
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                proc.wait(timeout=0.05)
        if time.monotonic() >= kill_deadline:
            break
        time.sleep(0.02)
    if proc is not None and proc.poll() is None:
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.wait(timeout=1.0)


def kill_process_group(proc: subprocess.Popen[Any], grace_s: float = DEFAULT_KILL_GRACE_S) -> None:
    """终止子进程及其所属独立进程组（或仅终止其子树，绝不误杀调用者进程组）。"""
    own_pgid = getattr(proc, "_song_edit_own_pgid", None)
    pgid = getattr(proc, "_song_edit_pgid", None)
    if own_pgid is None:
        try:
            detected_pgid = os.getpgid(proc.pid)
        except (ProcessLookupError, PermissionError, OSError):
            detected_pgid = proc.pid
        own_pgid = detected_pgid > 0 and detected_pgid != os.getpgrp()
        pgid = detected_pgid if own_pgid else None

    if own_pgid and pgid and pgid != os.getpgrp():
        terminate_process_group(int(pgid), proc=proc, grace_s=grace_s)
    else:
        terminate_process_tree(proc, grace_s=grace_s)


@dataclass
class _ManagedProc:
    proc: subprocess.Popen[Any]
    own_pgid: bool
    pgid: int | None
    grace_s: float = DEFAULT_KILL_GRACE_S
    seen_pids: set[int] = field(default_factory=set)
    sigterm_sent_at: float | None = None
    timer: threading.Timer | None = None


def _escalate_entry_sigkill(entry: _ManagedProc) -> None:
    """后台定时器回调：宽限期满后对仍存活的进程组/后代补发 SIGKILL。"""
    if entry.own_pgid and entry.pgid and entry.pgid != os.getpgrp():
        alive = list_pgid_alive_pids(entry.pgid)
        if alive or entry.proc.poll() is None:
            safe_signal_pgid(entry.pgid, signal.SIGKILL)
            safe_signal_pids(alive, signal.SIGKILL)
            safe_signal_pids(entry.seen_pids, signal.SIGKILL)
    else:
        alive = [p for p in entry.seen_pids if pid_is_alive(p)]
        if entry.proc.poll() is None:
            alive.append(entry.proc.pid)
        alive.extend(list_descendant_pids(entry.proc.pid))
        if alive:
            safe_signal_pids(alive, signal.SIGKILL)


class CancellationToken:
    """线程安全的任务取消令牌：``cancel()`` 立即非阻塞发信号并安排 SIGKILL 升级。"""

    def __init__(self, *, grace_s: float = DEFAULT_KILL_GRACE_S) -> None:
        self._lock = threading.Lock()
        self._cancelled = False
        self._grace_s = float(grace_s)
        self._entries: dict[subprocess.Popen[Any], _ManagedProc] = {}

    @property
    def is_cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def register(
        self,
        proc: subprocess.Popen[Any],
        *,
        own_pgid: bool | None = None,
        pgid: int | None = None,
        grace_s: float | None = None,
    ) -> _ManagedProc:
        if own_pgid is None:
            own_pgid = bool(getattr(proc, "_song_edit_own_pgid", True))
        if pgid is None and own_pgid:
            pgid = getattr(proc, "_song_edit_pgid", None) or proc.pid
        eff_grace = self._grace_s if grace_s is None else float(grace_s)
        entry = _ManagedProc(
            proc=proc,
            own_pgid=bool(own_pgid),
            pgid=int(pgid) if (own_pgid and pgid) else None,
            grace_s=eff_grace,
        )
        with self._lock:
            if self._cancelled:
                should_kill = True
            else:
                self._entries[proc] = entry
                should_kill = False
        if should_kill:
            if entry.own_pgid and entry.pgid:
                terminate_process_group(entry.pgid, proc=proc, grace_s=eff_grace)
            else:
                terminate_process_tree(proc, grace_s=eff_grace)
            raise ProcessCancelled("任务已取消")
        return entry

    def unregister(self, proc: subprocess.Popen[Any]) -> _ManagedProc | None:
        with self._lock:
            entry = self._entries.pop(proc, None)
        if entry is not None and entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        return entry

    def cancel(self, *, grace_s: float | None = None) -> None:
        """非阻塞取消：立即发送 SIGTERM 并通过后台定时器在宽限期后升级为 SIGKILL。"""
        now = time.monotonic()
        to_signal: list[tuple[_ManagedProc, float]] = []
        with self._lock:
            self._cancelled = True
            for entry in self._entries.values():
                if entry.sigterm_sent_at is None:
                    eff_grace = entry.grace_s if grace_s is None else float(grace_s)
                    entry.sigterm_sent_at = now
                    entry.grace_s = eff_grace
                    to_signal.append((entry, eff_grace))

        for entry, eff_grace in to_signal:
            me = os.getpid()
            descendants = list_descendant_pids(entry.proc.pid)
            entry.seen_pids.update(p for p in descendants if p != me)
            if entry.proc.pid > 0 and entry.proc.pid != me:
                entry.seen_pids.add(entry.proc.pid)
            if entry.own_pgid and entry.pgid and entry.pgid != os.getpgrp():
                safe_signal_pgid(entry.pgid, signal.SIGTERM)
                safe_signal_pids(entry.seen_pids, signal.SIGTERM)
            else:
                safe_signal_pids(entry.seen_pids, signal.SIGTERM)
            timer = threading.Timer(max(0.0, eff_grace), _escalate_entry_sigkill, args=(entry,))
            timer.daemon = True
            with self._lock:
                if entry.proc in self._entries:
                    entry.timer = timer
                    timer.start()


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
    kill_grace_s: float = DEFAULT_KILL_GRACE_S,
) -> subprocess.CompletedProcess[Any]:
    """启动受管子进程，支持超时与取消清理，保证无残留后代且不误杀调用者。

    当 ``SONG_EDIT_INHERIT_PGID=1`` 且无局部 ``cancel_token`` 时（例如由
    ``JobManager`` 托管的 CLI 子进程），不新建 session，使嵌套推理进程留在外层
    CLI 的同一进程组内；超时时则仅清理当前子进程子树，绝不伤及调用者进程组。
    """
    token = cancel_token if cancel_token is not None else current_cancel_token()
    if token is not None and token.is_cancelled:
        raise ProcessCancelled("任务已取消")

    env_dict = dict(env) if env is not None else None
    inherit_pgid = (
        os.environ.get(INHERIT_PGID_ENV) == "1"
        and token is None
    )
    own_pgid = not inherit_pgid

    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd is not None else None,
        "env": env_dict,
        "start_new_session": own_pgid,
    }
    if capture_output:
        popen_kwargs["stdout"] = subprocess.PIPE
        popen_kwargs["stderr"] = subprocess.PIPE
    if text:
        popen_kwargs["text"] = True
        popen_kwargs["encoding"] = encoding
        popen_kwargs["errors"] = errors

    with subprocess.Popen(list(cmd), **popen_kwargs) as proc:
        pgid: int | None = proc.pid if own_pgid else None
        proc._song_edit_own_pgid = own_pgid  # type: ignore[attr-defined]
        proc._song_edit_pgid = pgid  # type: ignore[attr-defined]

        entry: _ManagedProc | None = None
        if token is not None:
            entry = token.register(proc, own_pgid=own_pgid, pgid=pgid, grace_s=kill_grace_s)

        def _remaining_grace() -> tuple[float, bool]:
            if entry is not None and entry.sigterm_sent_at is not None:
                elapsed = time.monotonic() - entry.sigterm_sent_at
                return max(0.0, entry.grace_s - elapsed), True
            return float(kill_grace_s), False

        def _cleanup_children(*, force: bool) -> None:
            rem_grace, already_sent = _remaining_grace()
            extra = set(entry.seen_pids) if entry is not None else set()
            if own_pgid and pgid is not None and pgid != os.getpgrp():
                if force or proc.poll() is None or list_pgid_alive_pids(pgid) or any(
                    pid_is_alive(p) for p in extra
                ):
                    terminate_process_group(
                        pgid,
                        proc=proc,
                        extra_pids=extra,
                        grace_s=rem_grace,
                        sigterm_already_sent=already_sent,
                    )
            else:
                # own_pgid=False 时只清理本调用拥有的子进程及其真实子孙树，
                # 绝不扫描整组 PID 差集，避免误杀同组并发的无关 sibling；
                # 正常成功退出且未取消时跳过 /proc 扫描，专属整组善后交给外层进程组所有者（如 JobManager）。
                if force or proc.poll() is None or any(pid_is_alive(p) for p in extra):
                    extra.update(list_descendant_pids(proc.pid))
                    terminate_process_tree(
                        proc,
                        extra_pids=extra,
                        grace_s=rem_grace,
                        sigterm_already_sent=already_sent,
                    )

        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            _cleanup_children(force=True)
            with contextlib.suppress(Exception):
                out, err = proc.communicate(timeout=1.0)
                exc.stdout = out
                exc.stderr = err
            if token is not None and token.is_cancelled:
                raise ProcessCancelled("任务已取消") from None
            raise
        finally:
            try:
                was_cancelled = bool(token is not None and token.is_cancelled)
                _cleanup_children(force=was_cancelled)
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
