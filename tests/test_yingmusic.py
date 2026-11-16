"""yingmusic.py 的纯逻辑测试——不加载模型、不占 GPU。

    .venv/bin/python tests/test_yingmusic.py

真正跑推理的端到端验证不在这里（那要 GPU + 一段真实人声）。
"""
from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from song_edit import yingmusic as ym  # noqa: E402

TMP = Path("/data/local/tmp/song_edit_ying_test")


def test_validate_text_pair() -> None:
    ym.validate_text_pair("甲|乙", "丙|丁")            # 正常
    ym.validate_text_pair("甲", "丙")                  # 单句也合法

    for ref, gen, why in [
        ("", "丙", "空原词"),
        ("甲", "  ", "空白新词"),
        ("甲|乙", "丙", "句数不一致"),
    ]:
        try:
            ym.validate_text_pair(ref, gen)
        except ValueError as e:
            assert why.replace(" ", "")[:2] in str(e) or "不能为空" in str(e) or "必须一致" in str(e), e
        else:
            raise AssertionError(f"{why} 应当报错")


def test_request_roundtrip() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    wav = TMP / "seg.wav"
    wav.write_bytes(b"RIFF")                    # 只测路径处理，不解析音频

    req = ym.SynthRequest(
        id="job42", vocals_path=wav,
        ref_text="忘了有多久|再没听到你",
        gen_text="忘了有多久|再没听见你",
        seed=7, nfe_step=16,
    )
    row = req.to_jsonl()

    assert row["id"] == "job42"
    assert row["melody_ref_path"] == row["timbre_ref_path"] == str(wav.resolve())
    assert row["timbre_ref_text"] == req.ref_text and row["gen_text"] == req.gen_text
    assert set(row) == {"id", "melody_ref_path", "timbre_ref_path", "timbre_ref_text", "gen_text"}
    json.dumps(row, ensure_ascii=False)          # 必须可序列化


def test_request_rejects_empty_text() -> None:
    TMP.mkdir(parents=True, exist_ok=True)
    for ref, gen in [("", "乙"), ("甲", "")]:
        try:
            ym.SynthRequest(id="x", vocals_path=TMP / "seg.wav", ref_text=ref, gen_text=gen)
        except ValueError:
            pass
        else:
            raise AssertionError(f"ref={ref!r} gen={gen!r} 应当报错")


def test_build_command() -> None:
    cmd = ym.build_command(Path("/tmp/in.jsonl"), Path("/tmp/out"), overwrite=True)
    joined = " ".join(cmd)

    assert cmd[0] == str(ym.ENV_PYTHON)
    assert cmd[1] == "inference_mp.py"
    for flag in ["--input_type", "--input_path", "--output_dir", "--ckpt_path", "--num_gpus"]:
        assert flag in cmd, flag
    assert cmd[cmd.index("--num_gpus") + 1] == "1"      # 只用一张卡
    assert "--overwrite" in cmd
    assert str(ym.CKPT_DIR) in joined
    assert "jsonl" in cmd


def test_build_env() -> None:
    env = ym._build_env(2)
    assert env["PYTHONPATH"] == str(ym.LIB_DIR)
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert "HF_HOME" in env

    env = ym._build_env(None)
    assert "CUDA_VISIBLE_DEVICES" not in env or env.get("CUDA_VISIBLE_DEVICES") == \
        __import__("os").environ.get("CUDA_VISIBLE_DEVICES")


def test_check_ready_shape() -> None:
    problems = ym.check_ready()
    assert isinstance(problems, list)
    assert all(isinstance(p, str) for p in problems)
    # 这个仓库当前应该是就绪的；就绪时必须是空列表
    assert problems == [], problems


def test_check_ready_detects_missing() -> None:
    """把路径指向不存在的目录，check_ready 应当报出来。"""
    saved = (ym.ENV_PYTHON, ym.CKPT_DIR, ym.LIB_DIR)
    try:
        ym.ENV_PYTHON = Path("/nonexistent/python")
        ym.CKPT_DIR = Path("/nonexistent/ckpt")
        ym.LIB_DIR = Path("/nonexistent/lib")
        problems = ym.check_ready()
        assert len(problems) == 3, problems
        assert any("install.sh" in p for p in problems)
    finally:
        ym.ENV_PYTHON, ym.CKPT_DIR, ym.LIB_DIR = saved


def test_synthesize_rejects_bad_input() -> None:
    req = ym.SynthRequest(
        id="x", vocals_path=Path("/nonexistent/seg.wav"),
        ref_text="甲", gen_text="乙",
    )
    try:
        ym.synthesize_batch([req], TMP)
    except ym.SynthError as e:
        assert "不存在" in str(e), e
    else:
        raise AssertionError("输入不存在应当报错")


def test_synthesize_empty_batch() -> None:
    assert ym.synthesize_batch([], TMP) == []


# --------------------------------------------------------------------------
TESTS = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    passed = failed = 0
    for name, fn in TESTS:
        try:
            fn()
        except Exception:                                    # noqa: BLE001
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
