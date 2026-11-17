"""score.py / melody.py 的纯逻辑测试（不碰模型、不占 GPU）。

    .venv/bin/python tests/test_melody.py
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from song_edit.melody import (  # noqa: E402
    MelodyError,
    MelodyPlan,
    apply_plan,
    check_range,
    current_slots,
    jump_warnings,
    n_slots,
    summarise,
)
from song_edit.score import parse_segment  # noqa: E402


def make_segment() -> dict:
    """复刻上游 metadata 的结构：含 1 个 melisma 延续音和 2 个静音。"""
    return {
        "index": "synthetic",
        "language": "Mandarin",
        "time": [0, 3000],
        "text": "<SP> 我 愿 愿 变 成 <SP> 童 话 里",
        "phoneme": "<SP> zh_wo3 zh_yuan4 zh_yuan4 zh_bian4 zh_cheng2 <SP> zh_tong2 zh_hua4 zh_li3",
        "note_pitch": "0 49 59 61 59 58 0 58 59 58",
        "note_type": "1 2 2 3 2 2 1 2 2 2",
        "duration": "0.15 0.30 0.22 0.30 0.32 0.78 0.24 0.36 0.30 0.76",
        "f0": " ".join(["200.0"] * 40),
    }


def score():
    return parse_segment(make_segment())


# --------------------------------------------------------------------------
def test_syllable_grouping() -> None:
    s = score()
    assert len(s.syllables) == 7, [x.text for x in s.syllables]
    assert [x.text for x in s.syllables] == list("我愿变成童话里")
    # 第 2 个音节（愿）带一个 type=3 的延续音
    assert s.syllables[1].token_indices == [2, 3]
    assert s.syllables[1].pitches == [59, 61]
    assert s.syllables[1].pitch == 59
    # 静音不进音节
    assert all(x.text != "<SP>" for x in s.syllables)


def test_transpose() -> None:
    s = score()
    new = apply_plan(MelodyPlan.transpose(5), s)
    tp = s.token_pitches
    for i, p in new.items():
        assert p == tp[i] + 5, (i, p, tp[i])
    # 静音不动
    assert 0 not in new and 6 not in new
    # 延续音也整体平移，相对音程保持 +2
    assert new[3] - new[2] == 2


def test_invert_keeps_median() -> None:
    s = score()
    new = apply_plan(MelodyPlan.invert(), s)
    orig = [x.pitch for x in s.syllables]
    got = [new[x.token_indices[0]] for x in s.syllables]
    from statistics import median as med

    assert abs(med(got) - med(orig)) <= 0.5
    # 最高的音变成最低的
    hi_i = orig.index(max(orig))
    lo_i = orig.index(min(orig))
    assert got[hi_i] <= got[lo_i]


def test_retrograde_reverses_pitch_only() -> None:
    s = score()
    new = apply_plan(MelodyPlan.retrograde(), s)
    orig = [x.pitch for x in s.syllables]
    got = [new[x.token_indices[0]] for x in s.syllables]
    assert got == list(reversed(orig)), (got, orig)
    # 时长完全没动
    assert s.segment["duration"] == make_segment()["duration"]
    # 延续音跟着父音节走
    assert new[s.syllables[1].token_indices[1]] - new[s.syllables[1].token_indices[0]] == 2


def test_notes_exact_and_melisma() -> None:
    s = score()
    values = [60, 62, 64, 65, 67, 69, 71]
    new = apply_plan(MelodyPlan.notes(values), s)
    got = [new[x.token_indices[0]] for x in s.syllables]
    assert got == values
    # 延续音 = 主音 + 原有相对音程（+2）
    assert new[s.syllables[1].token_indices[1]] == 62 + 2


def test_notes_token_granularity() -> None:
    """给「音符槽」数量时逐槽生效，可以写出转音。"""
    s = score()
    n_tok = n_slots(s)
    assert n_tok == 8, n_tok                      # 合成样例里 8 个发声槽
    values = [60] * n_tok
    values[1], values[2] = 60, 72                 # 「愿」两个槽：主音 + 转音
    new = apply_plan(MelodyPlan.notes(values), s)
    assert new[s.syllables[1].token_indices[0]] == 60
    assert new[s.syllables[1].token_indices[1]] == 72   # 转音槽生效，不被压平


def test_notes_count_mismatch() -> None:
    s = score()
    n_syl, n_tok = len(s.syllables), n_slots(s)
    for bad in ([60, 62], [60] * 20, [60] * (n_tok + 1)):
        try:
            apply_plan(MelodyPlan.notes(bad), s)
        except MelodyError as e:
            msg = str(e)
            assert str(n_tok) in msg and str(n_syl) in msg, msg
            assert "--notes" in msg, msg          # 给出可照抄的模板
        else:
            raise AssertionError(f"{len(bad)} 个音高应当被拒绝")


def test_current_slots_is_valid_template() -> None:
    s = score()
    slots = current_slots(s)
    assert len(slots) == n_slots(s)
    # 直接拿来当 --notes 应当可用
    apply_plan(MelodyPlan.notes(slots), s)


def test_jump_warnings() -> None:
    s = score()
    small = apply_plan(MelodyPlan.transpose(2), s)
    assert jump_warnings(s, small) == []
    big = apply_plan(MelodyPlan.notes([60 + 20] * n_slots(s)), s)
    warns = jump_warnings(s, big)
    assert warns and "可能唱不到位" in warns[0]


def test_scale_maps_into_scale() -> None:
    from song_edit.melody import SCALES

    s = score()
    for name, pcs in SCALES.items():
        if name == "chromatic":
            continue
        new = apply_plan(MelodyPlan.scale(name), s)
        for p in new.values():
            if p:
                assert p % 12 in pcs, (name, p)


def test_plan_requires_nonzero_transpose() -> None:
    try:
        MelodyPlan.transpose(0)
    except MelodyError:
        pass
    else:
        raise AssertionError("transpose(0) 应当报错")


def test_check_range() -> None:
    check_range([58, 60, 62], lo=50, hi=70)          # 正常
    check_range([58, 60, 75], lo=50, hi=70)          # 超出 5 个半音，仍在 tolerance 内
    for bad in ([20, 30], [100, 110]):
        try:
            check_range(bad, lo=50, hi=70)
        except MelodyError as e:
            assert "音域" in str(e) or "MIDI" in str(e)
        else:
            raise AssertionError(f"{bad} 应当被拒绝")


def test_roundtrip_token_pitches() -> None:
    s = score()
    new = apply_plan(MelodyPlan.transpose(3), s)
    seg = s.with_token_pitches(new)
    again = parse_segment(seg)
    assert again.text == s.text                     # 歌词不变
    assert [x.pitch for x in again.syllables] == [
        new[x.token_indices[0]] for x in s.syllables
    ]


def test_summarise() -> None:
    st = summarise([58, 60, 62], [63, 65, 67])
    assert st["n_syllables"] == 3
    assert st["delta_median"] == 5.0


# --------------------------------------------------------------------------
TESTS = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]


def main() -> int:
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
