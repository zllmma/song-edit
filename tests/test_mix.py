"""混音逻辑单测：默认 stems 模式与 delta 参数校验。

不依赖模型与 GPU。跑法：

    .venv/bin/python tests/test_mix.py
"""
from __future__ import annotations

import shutil
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from song_edit import audio, mix  # noqa: E402
from song_edit.audio import Clip  # noqa: E402

TMP = Path("/data/local/tmp/song_edit_mix_test")
SR = 44100


def _tone(freq: float, amp: float = 0.2, duration_s: float = 1.0) -> Clip:
    t = np.arange(int(duration_s * SR), dtype=np.float32) / SR
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return Clip(np.stack([mono, mono], axis=1), SR)


def test_mix_back_defaults_to_stems_without_original_mix() -> None:
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    try:
        v0 = TMP / "vocals.wav"
        acc = TMP / "accompaniment.wav"
        v1 = TMP / "edited_vocals.wav"
        out = TMP / "final_mix.wav"

        audio.save(v0, _tone(220.0))
        audio.save(acc, _tone(440.0))
        audio.save(v1, _tone(330.0))

        result = mix.mix_back(None, v0, v1, out)
        assert result.mode == "stems"
        assert out.is_file()
        loaded = audio.load(out)
        assert len(loaded) == SR
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


def test_mix_back_delta_requires_original_mix() -> None:
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True, exist_ok=True)
    try:
        v0 = TMP / "vocals.wav"
        acc = TMP / "accompaniment.wav"
        v1 = TMP / "edited_vocals.wav"
        out = TMP / "final_mix.wav"

        audio.save(v0, _tone(220.0))
        audio.save(acc, _tone(440.0))
        audio.save(v1, _tone(330.0))

        try:
            mix.mix_back(None, v0, v1, out, mode="delta")
        except mix.MixError as exc:
            assert "delta" in str(exc) and "原始混音" in str(exc)
        else:
            raise AssertionError("delta 模式未给原始混音时应该报错")
    finally:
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
