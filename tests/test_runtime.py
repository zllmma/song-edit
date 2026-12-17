"""runtime.py 单元测试（含真实子进程取消与进程组清理验证）。

    .venv/bin/python tests/test_runtime.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from song_edit import (  # noqa: E402
    arrange,
    asr,
    beautify,
    curve,
    pipeline,
    runtime,
    separate,
    stem_midi,
    yingmusic,
)
from song_edit.agent import profile  # noqa: E402
from song_edit.backends import soulx_svs  # noqa: E402


def _pid_alive(pid: int) -> bool:
    """判断给定 PID 是否仍在运行（已退出或仅剩待回收僵尸进程视为已退出）。"""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():
        try:
            content = stat.read_text(encoding="utf-8", errors="replace")
            after_comm = content.rsplit(")", 1)[-1].strip()
            if after_comm.startswith("Z"):
                return False
        except OSError:
            return False
    return True


def test_repo_and_env_python() -> None:
    assert runtime.REPO.is_dir()
    assert (runtime.REPO / "pyproject.toml").is_file()
    assert runtime.env_python("yingmusic") == runtime.REPO / "envs" / "yingmusic" / ".venv" / "bin" / "python"
    assert runtime.env_python("soulx") == runtime.REPO / "envs" / "soulx" / ".venv" / "bin" / "python"


def test_build_cuda_env() -> None:
    orig_cuda = os.environ.get("CUDA_VISIBLE_DEVICES")
    orig_pp = os.environ.get("PYTHONPATH")
    orig_def = os.environ.get("SONG_EDIT_TEST_DEFAULT")
    try:
        os.environ["PYTHONPATH"] = "/existing/path"
        os.environ["SONG_EDIT_TEST_DEFAULT"] = "keep_me"

        env = runtime.build_cuda_env(
            2,
            pythonpath=[Path("/first/lib"), "/second/lib"],
            defaults={"SONG_EDIT_TEST_DEFAULT": "ignored", "SONG_EDIT_TEST_NEW": "added"},
            extra={"CUSTOM_FLAG": "1"},
        )
        assert env["CUDA_VISIBLE_DEVICES"] == "2"
        assert env["PYTHONPATH"] == os.pathsep.join(["/first/lib", "/second/lib", "/existing/path"])
        assert env["SONG_EDIT_TEST_DEFAULT"] == "keep_me"
        assert env["SONG_EDIT_TEST_NEW"] == "added"
        assert env["CUSTOM_FLAG"] == "1"

        env_rep = runtime.build_cuda_env(
            None,
            pythonpath=["/only/lib"],
            replace_pythonpath=True,
        )
        assert env_rep["PYTHONPATH"] == "/only/lib"
        if orig_cuda is None:
            assert "CUDA_VISIBLE_DEVICES" not in env_rep
        else:
            assert env_rep["CUDA_VISIBLE_DEVICES"] == orig_cuda
    finally:
        if orig_pp is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = orig_pp
        if orig_def is None:
            os.environ.pop("SONG_EDIT_TEST_DEFAULT", None)
        else:
            os.environ["SONG_EDIT_TEST_DEFAULT"] = orig_def


def test_parse_receipt() -> None:
    stdout = "\n".join([
        "loading model...",
        '{"not_last": true}',
        "{malformed json}",
        "[1, 2, 3]",
        '  {"ok": true, "count": 3}  ',
        "trailing log line",
    ])
    parsed = runtime.parse_receipt(stdout)
    assert parsed == {"ok": True, "count": 3}

    fallback = runtime.parse_receipt("no json here", default={"ok": True})
    assert fallback == {"ok": True}
    fallback["ok"] = False
    assert runtime.parse_receipt("still no json", default={"ok": True}) == {"ok": True}

    class DummyError(RuntimeError):
        pass

    try:
        runtime.parse_receipt("plain log only", err_cls=DummyError, label="dummy")
    except DummyError as exc:
        assert "dummy" in str(exc)
    else:
        raise AssertionError("缺少 JSON 收据时应抛出自定义异常")


def test_hz_to_midi() -> None:
    assert abs(runtime.hz_to_midi(440.0) - 69.0) < 1e-9
    assert abs(runtime.hz_to_midi(220.0) - 57.0) < 1e-9
    assert abs(runtime.hz_to_midi(880.0) - 81.0) < 1e-9
    assert isinstance(runtime.hz_to_midi(440.0), float)

    arr = np.array([220.0, 440.0, 880.0], dtype=np.float64)
    out = runtime.hz_to_midi(arr)
    assert isinstance(out, np.ndarray)
    assert np.allclose(out, [57.0, 69.0, 81.0])


def test_rms_and_match_rms() -> None:
    assert runtime.rms(np.zeros(0, dtype=np.float32)) == 0.0
    sig = np.full(1000, 0.2, dtype=np.float32)
    assert abs(runtime.rms(sig) - 0.2) < 1e-6

    matched = runtime.match_rms(sig, 0.4)
    assert abs(runtime.rms(matched) - 0.4) < 1e-5

    # 峰值保护：不超过 peak_limit
    spiky = np.zeros(1000, dtype=np.float32)
    spiky[0] = 0.8
    spiky[1:] = 0.01
    limited = runtime.match_rms(spiky, 0.5, peak_limit=0.92)
    assert float(np.max(np.abs(limited))) <= 0.92 + 1e-5

    # 静音或目标为 0 时原样返回
    silent = np.zeros(100, dtype=np.float32)
    assert runtime.match_rms(silent, 0.3) is silent
    assert runtime.match_rms(sig, 0.0) is sig


def test_emit_progress() -> None:
    orig = os.environ.get(runtime.PROGRESS_ENV)
    try:
        os.environ.pop(runtime.PROGRESS_ENV, None)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            runtime.emit_progress("load", 0.1, "ignored")
        assert buf.getvalue() == ""

        os.environ[runtime.PROGRESS_ENV] = "1"
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            runtime.emit_progress("generate", 0.123456, "合成中")
            runtime.emit_progress("done", 1.0)
        lines = buf.getvalue().strip().splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("@@progress ")
        p0 = json.loads(lines[0].removeprefix("@@progress "))
        assert p0 == {"stage": "generate", "pct": 0.1235, "msg": "合成中"}
        p1 = json.loads(lines[1].removeprefix("@@progress "))
        assert p1 == {"stage": "done", "pct": 1.0}
    finally:
        if orig is None:
            os.environ.pop(runtime.PROGRESS_ENV, None)
        else:
            os.environ[runtime.PROGRESS_ENV] = orig


def test_run_subprocess_ok_and_timeout() -> None:
    proc = runtime.run_subprocess(
        [sys.executable, "-c", "import sys; print('ok'); print('err_msg', file=sys.stderr)"],
        timeout=5.0,
    )
    assert proc.returncode == 0
    assert proc.stdout.strip() == "ok"
    assert proc.stderr.strip() == "err_msg"

    try:
        runtime.run_subprocess(
            [
                sys.executable,
                "-c",
                "import sys, time; sys.stderr.write('before_timeout\\n'); sys.stderr.flush(); time.sleep(10)",
            ],
            timeout=0.3,
        )
    except subprocess.TimeoutExpired as exc:
        assert isinstance(exc.stderr, str)
        assert "before_timeout" in exc.stderr
    else:
        raise AssertionError("超时的子进程应当抛出 subprocess.TimeoutExpired")


def test_cancel_token_kills_process_group() -> None:
    # 1) 已取消的令牌在启动前即直接抛 ProcessCancelled
    pre_cancelled = runtime.CancellationToken()
    pre_cancelled.cancel()
    assert pre_cancelled.is_cancelled
    with runtime.bind_cancel_token(pre_cancelled):
        assert runtime.current_cancel_token() is pre_cancelled
        try:
            runtime.run_subprocess([sys.executable, "-c", "print('should not run')"])
        except runtime.ProcessCancelled:
            pass
        else:
            raise AssertionError("已取消的 token 应当立即抛出 ProcessCancelled")
    assert runtime.current_cancel_token() is None

    # 2) 运行中通过另一线程取消：子进程与孙进程均须在 2 秒内彻底退出，不留孤儿进程
    child_code = (
        "import json, os, subprocess, sys, time\n"
        "pid_file = sys.argv[1]\n"
        "grand = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])\n"
        "with open(pid_file, 'w', encoding='utf-8') as f:\n"
        "    json.dump({'child': os.getpid(), 'grand': grand.pid}, f)\n"
        "time.sleep(30)\n"
    )
    with tempfile.TemporaryDirectory(prefix="song_edit_rt_test_") as td:
        pid_file = Path(td) / "pids.json"
        token = runtime.CancellationToken()
        cancel_ts: list[float] = []
        pids: dict[str, int] = {}

        def _canceller() -> None:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if pid_file.is_file():
                    raw = pid_file.read_text(encoding="utf-8").strip()
                    if raw:
                        try:
                            data = json.loads(raw)
                        except json.JSONDecodeError:
                            pass
                        else:
                            pids.update(data)
                            break
                time.sleep(0.02)
            cancel_ts.append(time.monotonic())
            token.cancel()

        canceller = threading.Thread(target=_canceller, daemon=True)
        canceller.start()

        try:
            with runtime.bind_cancel_token(token):
                runtime.run_subprocess([sys.executable, "-c", child_code, str(pid_file)], timeout=20.0)
        except runtime.ProcessCancelled:
            elapsed_after_cancel = time.monotonic() - (cancel_ts[0] if cancel_ts else time.monotonic())
        else:
            raise AssertionError("取消正在运行的子进程时应当抛出 ProcessCancelled")
        finally:
            canceller.join(timeout=2.0)

        assert cancel_ts, "取消线程未触发"
        assert pids.get("child") and pids.get("grand"), f"未记录子/孙进程 PID：{pids}"
        assert elapsed_after_cancel < 2.0, f"取消响应过慢：{elapsed_after_cancel:.3f}s"

        # 确认进程组内子进程和孙进程均已退出（留短暂时间让 init 回收孙进程）
        reap_deadline = time.monotonic() + 0.5
        while time.monotonic() < reap_deadline:
            if not _pid_alive(pids["child"]) and not _pid_alive(pids["grand"]):
                break
            time.sleep(0.02)
        assert not _pid_alive(pids["child"]), f"子进程未退出：pid={pids['child']}"
        assert not _pid_alive(pids["grand"]), f"孙进程未退出（孤儿残留）：pid={pids['grand']}"


def test_module_runtime_compat_and_cancel_propagation() -> None:
    # 确认各模块对 runtime 公共工具的向后兼容别名与封装可用
    assert arrange.REPO == runtime.REPO
    assert separate.REPO == runtime.REPO
    assert stem_midi.REPO == runtime.REPO
    assert yingmusic.REPO == runtime.REPO
    assert asr.REPO == runtime.REPO
    assert beautify.REPO == runtime.REPO
    assert soulx_svs.REPO == runtime.REPO
    assert pipeline.REPO == runtime.REPO
    assert pipeline.PROGRESS_ENV == runtime.PROGRESS_ENV
    assert asr._progress is runtime.emit_progress
    assert pipeline._progress is runtime.emit_progress
    assert curve._hz_to_midi is runtime.hz_to_midi
    assert profile._hz_to_midi is runtime.hz_to_midi
    assert arrange._rms is runtime.rms
    assert arrange._match_rms is runtime.match_rms
    assert separate._parse_receipt('{"stems": {}}') == {"stems": {}}
    assert stem_midi._parse_receipt('{"results": {}}') == {"results": {}}

    # 确认各推理调度封装不会误吞或误包装 ProcessCancelled
    tok = runtime.CancellationToken()
    tok.cancel()
    with runtime.bind_cancel_token(tok):
        for label, fn in [
            ("arrange", lambda: arrange._run_worker(Path(sys.executable), ["-c", "pass"], gpu=0)),
            ("soulx", lambda: soulx_svs._run([sys.executable, "-c", "pass"], gpu=None, timeout_s=5.0, what="test")),
        ]:
            try:
                fn()
            except runtime.ProcessCancelled:
                pass
            else:
                raise AssertionError(f"{label} 未透传 ProcessCancelled")


def test_inherit_pgid_does_not_kill_concurrent_sibling() -> None:
    """SONG_EDIT_INHERIT_PGID=1 下无论正常完成还是超时，均不得误杀同组并发的独立 sibling。"""
    driver_code = r"""
import json, os, subprocess, sys, threading, time
sys.path.insert(0, sys.argv[1])
from song_edit import runtime

mode = sys.argv[2]
sibling_holder = {}
sibling_ready = threading.Event()

def launch_sibling():
    time.sleep(0.12)
    # 故意不设 start_new_session，与当前 CLI 及 run_subprocess 子进程同属一个进程组
    p = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(5)"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    sibling_holder["proc"] = p
    sibling_ready.set()

t = threading.Thread(target=launch_sibling, daemon=True)
t.start()

child_pid_file = sys.argv[3]
child_code = (
    "import os, sys, time\n"
    "with open(sys.argv[1], 'w') as f:\n"
    "    f.write(str(os.getpid())); f.flush()\n"
    "time.sleep(float(sys.argv[2]))\n"
)

timed_out = False
try:
    if mode == "ok":
        cp = runtime.run_subprocess(
            [sys.executable, "-c", child_code, child_pid_file, "0.45"],
            timeout=5.0,
            kill_grace_s=0.3,
        )
        assert cp.returncode == 0
    else:
        try:
            runtime.run_subprocess(
                [sys.executable, "-c", child_code, child_pid_file, "3.0"],
                timeout=0.32,
                kill_grace_s=0.3,
            )
        except subprocess.TimeoutExpired:
            timed_out = True
    t.join(timeout=2.0)
    assert sibling_ready.is_set()
    sib = sibling_holder["proc"]
    sibling_poll = sib.poll()
    child_pid = int(open(child_pid_file).read().strip())
    child_alive = runtime.pid_is_alive(child_pid)
    print(json.dumps({
        "mode": mode,
        "timed_out": timed_out,
        "sibling_poll": sibling_poll,
        "child_alive": child_alive,
    }))
finally:
    sib = sibling_holder.get("proc")
    if sib is not None and sib.poll() is None:
        sib.kill()
        sib.wait(timeout=2.0)
"""
    with tempfile.TemporaryDirectory() as td:
        env = os.environ.copy()
        env[runtime.INHERIT_PGID_ENV] = "1"
        for mode in ("ok", "timeout"):
            pid_file = Path(td) / f"child_{mode}.pid"
            # 在独立新 session 中模拟由 JobManager 启动的 CLI
            cp = subprocess.run(
                [sys.executable, "-c", driver_code, str(runtime.REPO / "src"), mode, str(pid_file)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10.0,
                start_new_session=True,
            )
            assert cp.returncode == 0, f"mode={mode} 失败: stdout={cp.stdout!r} stderr={cp.stderr!r}"
            data = json.loads(cp.stdout.strip().splitlines()[-1])
            assert data["sibling_poll"] is None, f"mode={mode} 误杀了独立 sibling: {data}"
            assert data["child_alive"] is False, f"mode={mode} 子进程残留: {data}"
            if mode == "timeout":
                assert data["timed_out"] is True


def test_leader_early_exit_with_sigterm_ignoring_closed_pipe_descendant() -> None:
    """组长提前退出、后代关闭管道并忽略 SIGTERM 时，run_subprocess 返回前必须彻底清理后代。"""
    leader_code = (
        "import json, os, signal, subprocess, sys\n"
        "desc_code = (\n"
        "    'import signal, time\\n'\n"
        "    'signal.signal(signal.SIGTERM, signal.SIG_IGN)\\n'\n"
        "    'time.sleep(30)\\n'\n"
        ")\n"
        "p = subprocess.Popen(\n"
        "    [sys.executable, '-c', desc_code],\n"
        "    stdin=subprocess.DEVNULL,\n"
        "    stdout=subprocess.DEVNULL,\n"
        "    stderr=subprocess.DEVNULL,\n"
        ")\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
        "    json.dump({'leader': os.getpid(), 'desc': p.pid}, f)\n"
        "    f.flush()\n"
        "# 组长立即退出，不等待后代\n"
    )
    with tempfile.TemporaryDirectory() as td:
        pid_file = Path(td) / "leader_desc.json"
        cp = runtime.run_subprocess(
            [sys.executable, "-c", leader_code, str(pid_file)],
            timeout=10.0,
            kill_grace_s=0.3,
        )
        assert cp.returncode == 0
        pids = json.loads(pid_file.read_text(encoding="utf-8"))
        assert not _pid_alive(pids["leader"])
        assert not _pid_alive(pids["desc"]), f"忽略 SIGTERM 且关闭管道的后代仍残留：pid={pids['desc']}"


def test_cancel_token_is_nonblocking_for_sigterm_ignoring_child() -> None:
    """CancellationToken.cancel() 必须非阻塞返回，且后台最终用 SIGKILL 清理忽略 SIGTERM 的子进程。"""
    child_code = (
        "import os, signal, sys, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "with open(sys.argv[1], 'w', encoding='utf-8') as f:\n"
        "    f.write(str(os.getpid())); f.flush()\n"
        "time.sleep(30)\n"
    )
    with tempfile.TemporaryDirectory() as td:
        pid_file = Path(td) / "ign.pid"
        token = runtime.CancellationToken(grace_s=0.35)
        result: dict[str, object] = {}

        def _worker() -> None:
            try:
                with runtime.bind_cancel_token(token):
                    runtime.run_subprocess(
                        [sys.executable, "-c", child_code, str(pid_file)],
                        timeout=15.0,
                        kill_grace_s=0.35,
                    )
            except runtime.ProcessCancelled:
                result["cancelled"] = True
            except Exception as exc:  # noqa: BLE001
                result["err"] = exc

        wt = threading.Thread(target=_worker, daemon=True)
        wt.start()

        child_pid = 0
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if pid_file.is_file():
                txt = pid_file.read_text(encoding="utf-8").strip()
                if txt.isdigit():
                    child_pid = int(txt)
                    break
            time.sleep(0.02)
        assert child_pid > 0 and _pid_alive(child_pid)

        t0 = time.monotonic()
        token.cancel()
        cancel_call_dt = time.monotonic() - t0
        assert cancel_call_dt < 0.15, f"token.cancel() 阻塞了调用方：{cancel_call_dt:.3f}s"

        wt.join(timeout=3.0)
        assert not wt.is_alive(), "工作线程未在 SIGKILL 补刀后退出"
        assert result.get("cancelled") is True, result
        assert not _pid_alive(child_pid), f"忽略 SIGTERM 的子进程未清理：pid={child_pid}"


TESTS = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]


def main() -> int:
    passed = failed = 0
    for name, fn in TESTS:
        try:
            fn()
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"  ✖  {name}")
            print("     " + traceback.format_exc().replace("\n", "\n     ").rstrip())
        else:
            passed += 1
            print(f"  ✔  {name}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
