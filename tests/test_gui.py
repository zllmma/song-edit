"""GUI 层的单测：参数翻译、波形包络、路径白名单。

不碰模型和 GPU——参数翻译本来就是纯字符串拼接，波形包络只走 numpy。
跑法：

    .venv/bin/python tests/test_gui.py
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from song_edit import audio  # noqa: E402
from song_edit.audio import Clip  # noqa: E402
from song_edit.gui.jobs import JobError, build_argv  # noqa: E402

TMP = Path("/data/local/tmp/song_edit_gui_test")
SR = 44100


def tone(duration_s: float = 2.0, freq: float = 440.0, channels: int = 1) -> Clip:
    t = np.arange(int(duration_s * SR), dtype=np.float32) / SR
    mono = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return Clip(np.stack([mono] * channels, axis=1), SR)


def _cli_args(argv: list[str]) -> list[str]:
    """去掉 `python -m song_edit.cli` 前缀，只留子命令那部分。"""
    assert argv[1] == "-m" and argv[2] == "song_edit.cli", argv[:3]
    return argv[3:]


# --------------------------------------------------------------------------
# build_argv
# --------------------------------------------------------------------------
def test_build_edit() -> None:
    args = _cli_args(build_argv("edit", {
        "vocals": "out/vocals.wav",
        "start": 69.66,
        "end": 83.18,
        "ref_text": "春眠|不觉晓",
        "gen_text": "夜来|风雨声",
        "seed": 7,
        "nfe_step": 16,
        "cfg": 2.5,
        "t_shift": 0.4,
        "gpu": 2,
    }))
    assert args[0] == "edit"
    assert "--json" in args
    assert args[args.index("--start") + 1] == "69.66"
    assert args[args.index("--end") + 1] == "83.18"
    assert args[args.index("--ref-text") + 1] == "春眠|不觉晓"
    assert args[args.index("--seed") + 1] == "7"
    assert args[args.index("--nfe-step") + 1] == "16"
    assert args[args.index("--cfg") + 1] == "2.5"
    assert args[args.index("--gpu") + 1] == "2"


def test_build_edit_integer_floats() -> None:
    """70.0 不该写成 70.0000，也别写成空串。"""
    args = _cli_args(build_argv("edit", {
        "vocals": "a.wav", "start": 70.0, "end": 82.0,
        "ref_text": "a", "gen_text": "b",
    }))
    assert args[args.index("--start") + 1] == "70"
    assert args[args.index("--end") + 1] == "82"


def test_build_melody_plans() -> None:
    base = {"vocals": "a.wav", "start": 1.0, "end": 5.0}
    cases = [
        ({"kind": "transpose", "value": -3}, ["--transpose", "-3"]),
        ({"kind": "invert"}, ["--invert"]),
        ({"kind": "retrograde"}, ["--retrograde"]),
        ({"kind": "notes", "value": [60, 62, 64]}, ["--notes", "60 62 64"]),
    ]
    for plan, expected in cases:
        args = _cli_args(build_argv("melody", dict(base, plan=plan)))
        assert args[0] == "melody"
        assert "--json" in args
        start = args.index(expected[0])
        assert args[start:start + len(expected)] == expected, (plan, args)


def test_build_melody_dry_run() -> None:
    args = _cli_args(build_argv("melody", {
        "vocals": "a.wav", "start": 1.0, "end": 5.0,
        "plan": {"kind": "transpose", "value": 1},
        "dry_run": True,
    }))
    assert "--dry-run" in args


def test_build_asr() -> None:
    args = _cli_args(build_argv("asr", {
        "vocals": "v.wav", "start": 69.66, "end": 83.18, "gpu": 1,
    }))
    assert args[0] == "transcribe"
    assert "--json" in args
    assert args[args.index("--start") + 1] == "69.66"
    assert args[args.index("--end") + 1] == "83.18"
    assert args[args.index("--gpu") + 1] == "1"


def test_build_timeline() -> None:
    args = _cli_args(build_argv("timeline", {"vocals": "v.wav", "gpu": 2}))
    assert args[0] == "transcribe"
    assert "--timeline" in args and "--json" in args
    assert "--force" not in args
    assert args[args.index("--gpu") + 1] == "2"

    forced = _cli_args(build_argv("timeline", {"vocals": "v.wav", "force": True}))
    assert "--timeline" in forced and "--force" in forced


def test_build_melody_analysis_only() -> None:
    """不带操作 + dry_run = 只分析谱面，命令行里不该出现任何变换参数。"""
    args = _cli_args(build_argv("melody", {
        "vocals": "a.wav", "start": 1.0, "end": 5.0, "dry_run": True,
    }))
    assert "--dry-run" in args
    for flag in ("--transpose", "--invert", "--retrograde", "--notes"):
        assert flag not in args, f"只分析时不该带 {flag}"


def test_build_melody_needs_plan_or_dry_run() -> None:
    try:
        build_argv("melody", {"vocals": "a.wav", "start": 1.0, "end": 5.0})
    except JobError as exc:
        assert "dry_run" in str(exc)
    else:
        raise AssertionError("没操作又没 dry_run 应该拒绝")


def test_build_separate() -> None:
    args = _cli_args(build_argv("separate", {
        "input": "song.wav", "out_dir": "out/sep", "device": "cuda", "gpu": 1,
    }))
    assert args[0] == "separate"
    assert args[args.index("--input") + 1] == "song.wav"
    assert args[args.index("--out-dir") + 1] == "out/sep"
    assert args[args.index("--gpu") + 1] == "1"


def test_build_mix() -> None:
    args = _cli_args(build_argv("mix", {
        "mix": "song.wav",
        "vocals_original": "v0.wav",
        "vocals_edited": "v1.wav",
        "out": "final.wav",
        "mode": "delta",
    }))
    assert args[0] == "mix"
    assert "--json" in args
    assert args[args.index("--mode") + 1] == "delta"


def test_build_mix_stems_default() -> None:
    args = _cli_args(build_argv("mix", {
        "vocals_original": "v0.wav",
        "vocals_edited": "v1.wav",
        "mode": "stems",
        "vocal_gain": 1.5,
        "accomp_gain": -2.0,
    }))
    assert args[0] == "mix"
    assert "--mix" not in args
    assert args[args.index("--mode") + 1] == "stems"
    assert args[args.index("--vocal-gain") + 1] == "1.5"
    assert args[args.index("--accomp-gain") + 1] == "-2"


def test_build_rejects_unknown_kind() -> None:
    try:
        build_argv("nope", {})
    except JobError as exc:
        assert "未知的任务类型" in str(exc)
    else:
        raise AssertionError("应该拒绝未知任务类型")


def test_build_rejects_unknown_plan() -> None:
    try:
        build_argv("melody", {
            "vocals": "a.wav", "start": 1.0, "end": 5.0,
            "plan": {"kind": "wobble"},
        })
    except JobError as exc:
        assert "旋律操作" in str(exc)
    else:
        raise AssertionError("应该拒绝未知旋律操作")


def test_build_missing_param() -> None:
    try:
        build_argv("edit", {"vocals": "a.wav", "start": 1.0, "end": 5.0})
    except KeyError:
        pass
    else:
        raise AssertionError("缺参数应该抛 KeyError，由上层转 400")


# --------------------------------------------------------------------------
# peaks
# --------------------------------------------------------------------------
def test_peaks_shape() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "tone.wav"
    audio.save(path, tone(2.0))

    mins, maxs = audio.peaks(path, 100)
    assert len(mins) == len(maxs) == 100
    assert all(lo <= hi for lo, hi in zip(mins, maxs))
    # 2 秒 440Hz 正弦，峰值应该在 0.5 附近
    assert 0.45 < max(maxs) < 0.55
    assert min(mins) < -0.45


def test_peaks_range() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "tone2.wav"
    audio.save(path, tone(4.0))

    # 前 2 秒有一半是静音（这里用切片验证 start/end 真的生效）
    mins, maxs = audio.peaks(path, 8, start=0.0, end=2.0)
    assert len(mins) == 8
    assert abs(max(maxs) - 0.5) < 0.05

    mins2, maxs2 = audio.peaks(path, 8, start=2.0, end=4.0)
    assert len(mins2) == 8
    assert abs(max(maxs2) - 0.5) < 0.05


def test_peaks_empty_range() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "tone3.wav"
    audio.save(path, tone(1.0))
    assert audio.peaks(path, 10, start=5.0, end=6.0) == ([], [])


def test_peaks_clamps_bucket_count() -> None:
    """桶数多于样本数时不能崩，实际桶数会变少。"""
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "short.wav"
    audio.save(path, tone(0.001))
    mins, maxs = audio.peaks(path, 1000)
    assert len(mins) == len(maxs) > 0
    assert len(mins) <= 1000


def test_envelope_matches_peaks() -> None:
    """envelope 和 peaks 必须是同一条路径算出来的，不能有微小差异。"""
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "env.wav"
    audio.save(path, tone(2.0))
    clip = audio.load(path)
    assert audio.envelope(clip, 64) == audio.peaks(path, 64)


def test_probe_reads_once() -> None:
    """probe 一次读盘要同时给出元信息和包络。"""
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "probe.wav"
    audio.save(path, tone(2.0, channels=2))

    info = audio.probe(path, 64)
    assert info["channels"] == 2
    assert abs(info["duration_s"] - 2.0) < 1e-3
    assert len(info["peaks"]["min"]) == 64
    # 0.5 振幅的正弦，峰值就是 -6.02 dBFS
    assert abs(info["peak_dbfs"] - (-6.02)) < 0.05


def test_describe_peak_uses_all_channels() -> None:
    """单声道峰值不能靠平均声道算，否则左右反相会被算成静音。"""
    TMP.mkdir(parents=True, exist_ok=True)
    path = TMP / "anti.wav"
    a = tone(1.0, channels=1)
    flip = np.stack([a.samples[:, 0], -a.samples[:, 0]], axis=1).astype(np.float32)
    audio.save(path, Clip(flip, SR))

    info = audio.describe(audio.load(path))
    # 两声道完全反相，平均是 0，但真实峰值仍是 0.5
    assert abs(info["peak_dbfs"] - (-6.02)) < 0.05


def test_peaks_rejects_zero_buckets() -> None:
    try:
        audio.peaks("whatever.wav", 0)
    except ValueError:
        pass
    else:
        raise AssertionError("n_buckets=0 应该报错")


# --------------------------------------------------------------------------
# 应用：路径白名单
# --------------------------------------------------------------------------
def test_app_blocks_outside_paths() -> None:
    """路径白名单是唯一的防线，必须挡住项目目录以外的读。"""
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001
        print(f"    （跳过：{exc}）")
        return

    from song_edit.gui.app import create_app

    app = create_app()
    client = TestClient(app)

    outside = Path("/etc/passwd").resolve()
    if any(outside == r or r in outside.parents for r in app.state.roots):
        print("    （跳过：/etc/passwd 也在白名单里，这台机器的 HOME 太宽）")
        return

    resp = client.get("/api/media", params={"path": "/etc/passwd"})
    assert resp.status_code == 403, resp.status_code

    resp = client.post("/api/probe", json={"path": "/etc/passwd"})
    assert resp.status_code == 403, resp.status_code


def test_media_disposition() -> None:
    """默认 inline 给播放器；带 download=1 才是附件下载。"""
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001
        print(f"    （跳过：{exc}）")
        return

    from song_edit.gui.app import create_app

    sample = ROOT / "example" / "audio.wav"
    if not sample.is_file():
        print("    （跳过：没有示例音频）")
        return

    client = TestClient(create_app())
    # 只读 1 个字节就够看响应头，别把 11MB 全拉一遍
    ranged = {"Range": "bytes=0-0"}

    play = client.get("/api/media", params={"path": "example/audio.wav"}, headers=ranged)
    assert play.status_code == 206, play.status_code
    assert play.headers["content-disposition"].startswith("inline")

    save = client.get(
        "/api/media", params={"path": "example/audio.wav", "download": 1}, headers=ranged
    )
    assert save.status_code == 206, save.status_code
    assert save.headers["content-disposition"].startswith("attachment")
    assert "audio.wav" in save.headers["content-disposition"]


def test_app_serves_index() -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001
        print(f"    （跳过：{exc}）")
        return

    from song_edit.gui.app import create_app

    client = TestClient(create_app())
    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["ok"] is True



# --------------------------------------------------------------------------
# AI 助手：配置、事件流、参数校验
# --------------------------------------------------------------------------
def _sse(text: str) -> list[dict]:
    """把 SSE 响应体切回事件列表（和前端 sseParse 同一套规则）。"""
    out: list[dict] = []
    for frame in text.split("\n\n"):
        for line in frame.split("\n"):
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    out.append(json.loads(payload))
    return out


def _agent_client(runner=None):
    """建一个只用来打 /api/agent 的客户端；没装 fastapi 就返回 None。"""
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001
        print(f"    （跳过：{exc}）")
        return None

    from song_edit.gui.app import create_app

    if runner is not None:
        return TestClient(create_app(agent_runner=runner))
    return TestClient(create_app())


AGENT_BODY = {
    "path": "example/audio.wav",
    "start": 69.66,
    "end": 83.18,
    "message": "把这两句改成夜来风雨声，花落知多少",
}


def test_agent_info_shape() -> None:
    """界面靠这个接口决定指令框点不点得亮，字段缺一个就白屏。"""
    client = _agent_client()
    if client is None:
        return
    info = client.get("/api/agent/info").json()
    for key in ("available", "model", "base_url", "env_var"):
        assert key in info, info
    assert isinstance(info["available"], bool)
    assert "api_key" not in info, "别把 key 回给前端"


def test_agent_chat_streams_plan() -> None:
    if not (ROOT / "example" / "audio.wav").is_file():
        print("    （跳过：没有示例音频）")
        return

    seen: dict = {}

    def runner(request, emit):
        seen.update(request)
        emit({"type": "status", "text": "思考中…"})
        emit({"type": "tool", "name": "get_lyrics", "text": "识别这段的唱词…"})
        emit({"type": "tool_done", "name": "get_lyrics", "ok": True, "text": "识别到 2 句"})
        emit({"type": "plan", "plan": {
            "action": "lyric", "say": "换成夜来风雨声",
            "lyric": {"ref": ["春眠不觉晓"], "gen": ["夜来风雨声"]},
            "melody": None, "score": None, "warnings": [],
        }})

    client = _agent_client(runner)
    if client is None:
        return

    body = dict(AGENT_BODY, message="  把这两句改掉  ",
                history=[{"role": "user", "content": "上一句"}])
    resp = client.post("/api/agent/chat", json=body)
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _sse(resp.text)
    assert [e["type"] for e in events] == ["status", "tool", "tool_done", "plan", "end"]
    assert events[3]["plan"]["action"] == "lyric"

    # 路由把路径解析成绝对路径、把指令去掉首尾空白，才交给 agent
    assert seen["path"].endswith("example/audio.wav")
    assert seen["message"] == "把这两句改掉"
    assert seen["history"] == [{"role": "user", "content": "上一句"}]
    assert (seen["start"], seen["end"]) == (69.66, 83.18)


def test_agent_chat_turns_crash_into_error_event() -> None:
    """线程里的异常不能变成空响应，前端得看得见原因。"""
    if not (ROOT / "example" / "audio.wav").is_file():
        print("    （跳过：没有示例音频）")
        return

    def boom(request, emit):
        raise RuntimeError("没配置 DEEPSEEK_API_KEY")

    client = _agent_client(boom)
    if client is None:
        return
    events = _sse(client.post("/api/agent/chat", json=AGENT_BODY).text)
    assert [e["type"] for e in events] == ["error", "end"]
    assert "DEEPSEEK_API_KEY" in events[0]["message"]


def test_agent_chat_rejects_bad_input() -> None:
    if not (ROOT / "example" / "audio.wav").is_file():
        print("    （跳过：没有示例音频）")
        return

    client = _agent_client(lambda request, emit: None)
    if client is None:
        return

    empty = client.post("/api/agent/chat", json=dict(AGENT_BODY, message="   "))
    assert empty.status_code == 400, empty.status_code

    flipped = client.post("/api/agent/chat", json=dict(AGENT_BODY, start=90.0, end=89.0))
    assert flipped.status_code == 400, flipped.status_code


def test_agent_chat_allows_no_selection() -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001
        print(f"    （跳过：{exc}）")
        return

    import shutil
    from song_edit.gui.app import create_app

    tmp = TMP / "agent_nosel"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        wav = tmp / "song.wav"
        audio.save(wav, tone(3.0))
        seen: dict = {}

        def runner(request, emit):
            seen.update(request)
            emit({"type": "plan", "plan": {
                "action": "separate", "say": "开始分离", "execute": True,
                "interval": None, "separate": {"out_dir": None}, "warnings": [],
            }})

        client = TestClient(create_app(extra_roots=(tmp,), agent_runner=runner))

        # 只给一边边界应该 400
        half = client.post("/api/agent/chat", json={
            "path": str(wav), "start": 1.0, "end": None, "message": "分离",
        })
        assert half.status_code == 400

        # start=None, end=None 允许通过并透传 duration_s 与 can_mix
        ok = client.post("/api/agent/chat", json={
            "path": str(wav), "start": None, "end": None, "can_mix": True, "message": "分离一下",
        })
        assert ok.status_code == 200, ok.text
        events = _sse(ok.text)
        assert [e["type"] for e in events] == ["plan", "end"]
        assert seen["start"] is None and seen["end"] is None
        assert abs(seen["duration_s"] - 3.0) < 0.05
        assert seen["can_mix"] is True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_api_timeline_cache_and_whitelist() -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001
        print(f"    （跳过：{exc}）")
        return

    import shutil
    from song_edit import asr, workspace
    from song_edit.gui.app import create_app

    app = create_app()
    client = TestClient(app)

    outside = Path("/etc/passwd").resolve()
    if not any(outside == r or r in outside.parents for r in app.state.roots):
        assert client.post("/api/timeline", json={"path": "/etc/passwd"}).status_code == 403

    sample = ROOT / "example" / "audio.wav"
    if not sample.is_file():
        print("    （跳过：没有示例音频）")
        return

    cache_tmp = TMP / "timeline_api_cache"
    if cache_tmp.exists():
        shutil.rmtree(cache_tmp)
    old_outputs = workspace.OUTPUTS
    workspace.OUTPUTS = cache_tmp
    try:
        miss = client.post("/api/timeline", json={"path": str(sample)})
        assert miss.status_code == 200, miss.text
        assert miss.json() == {"cached": False, "timeline": None}

        asr.save_timeline_cache(sample, {
            "version": asr.TIMELINE_VERSION,
            "duration_s": 10.0,
            "vad_segments": [],
            "sentences": [{"index": 0, "text": "测试", "start": 1.0, "end": 2.0}],
            "words": [],
        })
        hit = client.post("/api/timeline", json={"path": str(sample)})
        assert hit.status_code == 200, hit.text
        body = hit.json()
        assert body["cached"] is True
        assert body["timeline"]["sentences"][0]["text"] == "测试"
    finally:
        workspace.OUTPUTS = old_outputs
        shutil.rmtree(cache_tmp, ignore_errors=True)


def test_api_history_detail_manifest_and_whitelist() -> None:
    try:
        from fastapi.testclient import TestClient
    except Exception as exc:  # noqa: BLE001
        print(f"    （跳过：{exc}）")
        return

    import shutil
    from song_edit.gui.app import create_app

    hist_tmp = TMP / "hist_detail"
    if hist_tmp.exists():
        shutil.rmtree(hist_tmp)
    hist_tmp.mkdir(parents=True, exist_ok=True)
    try:
        app = create_app(extra_roots=(hist_tmp,))
        client = TestClient(app)

        outside = Path("/etc/passwd").resolve()
        if not any(outside == r or r in outside.parents for r in app.state.roots):
            assert client.post("/api/history/detail", json={"out": "/etc/passwd"}).status_code == 403

        # 1) 没有 manifest.json 的目录返回 manifest=None
        no_meta = hist_tmp / "plain.wav"
        audio.save(no_meta, tone(1.0))
        r_none = client.post("/api/history/detail", json={"out": str(no_meta)})
        assert r_none.status_code == 200, r_none.text
        assert r_none.json() == {"manifest": None}

        # 2) 旧 melody manifest 缺 slots 时自动从 syllables 补齐
        run_dir = hist_tmp / "run1"
        run_dir.mkdir(parents=True, exist_ok=True)
        out_wav = run_dir / "edited_vocals.wav"
        audio.save(out_wav, tone(1.0))
        (run_dir / "manifest.json").write_text(json.dumps({
            "version": 1,
            "interval": [10.0, 15.0],
            "plan": "整体移调 +2 半音",
            "syllables": [
                {"i": 0, "text": "春", "orig": 60, "new": 62},
                {"i": 1, "text": "眠", "orig": 64, "new": 66},
            ],
        }, ensure_ascii=False), encoding="utf-8")

        r_ok = client.post("/api/history/detail", json={"out": str(out_wav)})
        assert r_ok.status_code == 200, r_ok.text
        m = r_ok.json()["manifest"]
        assert m is not None and len(m["slots"]) == 2
        assert m["slots"][0]["orig"] == 60 and m["slots"][0]["new"] == 62
        assert m["slots"][1]["text"] == "眠"
    finally:
        shutil.rmtree(hist_tmp, ignore_errors=True)


# --------------------------------------------------------------------------
TESTS = [(name, fn) for name, fn in sorted(globals().items())
         if name.startswith("test_") and callable(fn)]


def main() -> int:
    passed = failed = 0
    for name, fn in TESTS:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  ✖  {name}: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        else:
            passed += 1
            print(f"  ✔  {name}")
    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
