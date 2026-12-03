"""整曲字级时间轴（DSP 尾音修正、分句归属、缓存）单测。

不依赖 GPU / FireRedASR2S 权重，构造合成波形验证纯逻辑。
跑法：

    .venv/bin/python tests/test_timeline.py
"""
from __future__ import annotations

import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from song_edit import asr, audio, workspace  # noqa: E402
from song_edit.audio import Clip  # noqa: E402

TMP = Path("/data/local/tmp/song_edit_timeline_test")
SR = 16000


def _tone_segments(total_s: float, active_ranges: list[tuple[float, float]]) -> Clip:
    n = int(round(total_s * SR))
    samples = np.zeros((n, 1), dtype=np.float32)
    t = np.arange(n, dtype=np.float32) / SR
    for s, e in active_ranges:
        i0 = max(0, int(round(s * SR)))
        i1 = min(n, int(round(e * SR)))
        if i1 > i0:
            samples[i0:i1, 0] = 0.4 * np.sin(2 * np.pi * 330.0 * t[i0:i1])
    return Clip(samples, SR)


def test_refine_extends_trailing_sustained_note() -> None:
    """长拖音后接大段静音：尾边界应延展到发声末尾，不能停在 CTC 尖峰也不吞进静音。"""
    clip = _tone_segments(3.0, [(0.50, 1.80)])
    words = [{"text": "天", "start": 0.50, "end": 0.60}]
    vads = [{"start": 0.48, "end": 1.84}]

    refined = asr.refine_word_boundaries(clip, words, vads)
    assert len(refined) == 1
    w = refined[0]
    assert w["start"] <= w["raw_start"] <= w["raw_end"] <= w["end"]
    assert 1.78 <= w["end"] <= 1.90, f"延展位置异常：{w}"


def test_refine_respects_next_word_boundary() -> None:
    """连续演唱的两字之间，前字尾音不应越过下一字起点。"""
    clip = _tone_segments(2.0, [(0.40, 1.60)])
    words = [
        {"text": "春", "start": 0.40, "end": 0.55},
        {"text": "眠", "start": 0.90, "end": 1.10},
    ]
    vads = [{"start": 0.35, "end": 1.65}]

    refined = asr.refine_word_boundaries(clip, words, vads)
    assert len(refined) == 2
    w0, w1 = refined
    assert w0["end"] <= 0.90, f"前字越过下一字起点：{w0}"
    assert w1["start"] >= w0["end"], f"两字重叠：{w0} / {w1}"
    assert w1["end"] >= 1.58, f"句尾末字未延展：{w1}"


def test_build_timeline_groups_sentences_and_fallback() -> None:
    """标点拆句应正确分配字归属；缺少 words 时用句子均分兜底。"""
    clip = _tone_segments(4.0, [(0.40, 3.60)])
    chars = list("春眠不觉晓处处闻啼鸟")
    words_raw = [
        {"text": ch, "start_ms": int((0.4 + i * 0.3) * 1000), "end_ms": int((0.55 + i * 0.3) * 1000)}
        for i, ch in enumerate(chars)
    ]
    raw = {
        "text": "春眠不觉晓，处处闻啼鸟。",
        "sentences": [{"start_ms": 400, "end_ms": 3400, "text": "春眠不觉晓，处处闻啼鸟。"}],
        "words": words_raw,
        "vad_segments_ms": [[380, 3620]],
    }
    tl = asr.build_timeline(raw, clip)
    assert tl["version"] == asr.TIMELINE_VERSION
    assert len(tl["sentences"]) == 2
    assert tl["sentences"][0]["text"] == "春眠不觉晓"
    assert tl["sentences"][1]["text"] == "处处闻啼鸟"
    assert tl["sentences"][0]["word_start"] == 0 and tl["sentences"][0]["word_end"] == 4
    assert tl["sentences"][1]["word_start"] == 5 and tl["sentences"][1]["word_end"] == 9
    assert [w["sentence"] for w in tl["words"]] == [0] * 5 + [1] * 5

    # 缺少 words 时的均分估算兜底
    raw_no_words = {
        "text": "春眠不觉晓。",
        "sentences": [{"start_ms": 500, "end_ms": 2500, "text": "春眠不觉晓。"}],
        "words": [],
        "vad_segments_ms": [[450, 2550]],
    }
    tl_fb = asr.build_timeline(raw_no_words, clip)
    assert len(tl_fb["words"]) == 5
    assert all(w.get("estimated") for w in tl_fb["words"])
    assert tl_fb["sentences"][0]["text"] == "春眠不觉晓"


def test_timeline_cache_roundtrip_and_no_empty_dir() -> None:
    """缓存未命中不能建空目录；写入后命中；文件内容变了不能误命中。"""
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    wav = TMP / "vocals.wav"
    audio.save(wav, _tone_segments(1.5, [(0.2, 1.0)]))

    old_outputs = workspace.OUTPUTS
    workspace.OUTPUTS = TMP / "outputs"
    try:
        cache_path = asr.timeline_cache_path(wav)
        assert not cache_path.parent.exists(), "未命中前不应该建缓存目录"
        assert asr.load_cached_timeline(wav) is None
        assert not cache_path.parent.exists(), "读未命中后仍不应该建空目录"

        payload = {
            "version": asr.TIMELINE_VERSION,
            "duration_s": 1.5,
            "vad_segments": [],
            "sentences": [],
            "words": [],
        }
        saved = asr.save_timeline_cache(wav, payload)
        assert saved == cache_path and saved.is_file()
        loaded = asr.load_cached_timeline(wav)
        assert loaded is not None and loaded["duration_s"] == 1.5

        # 修改音频文件内容 -> sha8 改变 -> 不应命中旧缓存
        audio.save(wav, _tone_segments(1.5, [(0.3, 1.2)]))
        assert asr.load_cached_timeline(wav) is None
    finally:
        workspace.OUTPUTS = old_outputs
        shutil.rmtree(TMP, ignore_errors=True)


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
