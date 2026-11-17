"""curve.py 的纯逻辑测试：只验数据整形，不做音频分析、不碰模型。

    .venv/bin/python tests/test_curve.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from song_edit.curve import (  # noqa: E402
    Curve,
    CurveError,
    _follow_stats,
    _frame_curve,
    _token_curve,
    melody_curves,
)


# --------------------------------------------------------------------------
def test_token_curve_is_a_staircase() -> None:
    """逐 token 的数据 -> 每个音的起点，画出来就是阶梯。"""
    seg = {"duration": "0.5 0.5 1.0", "note_pitch": "60 0 64"}
    c = _token_curve(seg, "note_pitch")
    assert c.t == [0.0, 0.5, 1.0]
    assert c.midi == [60.0, None, 64.0], c.midi   # 0 表示休止
    assert c.total == 2.0


def test_token_curve_rejects_mismatch() -> None:
    seg = {"duration": "0.5 0.5", "note_pitch": "60"}
    try:
        _token_curve(seg, "note_pitch")
    except CurveError as exc:
        assert "长度不一致" in str(exc)
    else:
        raise AssertionError("长度不一致应该报错")


def test_frame_curve_splits_evenly() -> None:
    """逐帧的 f0 -> 按总时长均分时间轴，Hz 转 MIDI。"""
    seg = {"f0": "0 440 220"}
    c = _frame_curve(seg, "f0", 3.0)
    assert c.t == [0.0, 1.0, 2.0]
    assert c.midi[0] is None                     # 0Hz = 无声
    assert abs(c.midi[1] - 69.0) < 0.01          # 440Hz = A4 = 69
    assert abs(c.midi[2] - 57.0) < 0.01          # 220Hz = A3 = 57
    assert c.total == 3.0


def test_follow_stats_uses_note_windows() -> None:
    """按音符窗口取实际 F0 的中位数，再和期望比。"""
    target = Curve(t=[0.0, 1.0, 2.0], midi=[60.0, None, 62.0], total=3.0)
    actual = Curve(
        t=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5],
        midi=[60.2, 60.1, None, None, 63.0, 62.9],
        total=3.0,
    )
    st = _follow_stats(target, actual)
    assert st["n_notes"] == 2                     # 中间那个休止不算
    # 音 0: (60.15 - 60) = +0.15；音 1: (62.95 - 62) = +0.95
    assert abs(st["mean_signed"] - 0.55) < 0.01, st
    assert abs(st["mean_abs"] - 0.55) < 0.01, st
    assert abs(st["max_abs"] - 0.95) < 0.01, st
    assert st["within_half"] == 0.5
    assert st["within_one"] == 1.0


def test_follow_stats_handles_silence() -> None:
    target = Curve(t=[0.0], midi=[None], total=1.0)
    actual = Curve(t=[0.0, 0.5], midi=[None, None], total=1.0)
    assert _follow_stats(target, actual) == {"n_notes": 0}


def test_missing_artifacts_raise() -> None:
    try:
        melody_curves("/tmp/song_edit_no_such_workdir")
    except CurveError as exc:
        assert "找不到" in str(exc)
    else:
        raise AssertionError("工作区不存在时应该报错")


# --------------------------------------------------------------------------
TESTS = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]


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
