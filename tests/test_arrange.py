"""MIDI-SAG 分轨响度和局部拼接回归，不需要模型或 GPU。"""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from song_edit import arrange


def _generate(base_level, *, region=False, silent=False):
    sr = arrange.SR
    vocal = np.sin(np.arange(4 * sr) * (440 * 2 * np.pi / sr)) * 0.12
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        (d / "grid.json").write_text('{"downbeats":[]}')
        (d / "chords.json").write_text('{"segments":[]}')
        sf.write(d / "v.wav", vocal, sr, subtype="FLOAT")
        base = None
        if base_level is not None:
            base = d / "a.wav"
            sf.write(base, vocal * base_level, sr, subtype="FLOAT")

        def worker(python, cmd, **kwargs):
            nonlocal prefix
            prefix = "--prefix-audio" in cmd
            n = sr if region else 4 * sr
            wave = vocal[:n] * (0 if silent else 1.5)
            sf.write(cmd[cmd.index("--out-wav") + 1], np.column_stack([wave, wave]), sr)
            return {}

        prefix = False
        with patch.object(arrange, "_run_worker", worker):
            arrange.generate_accompaniment_sag(
                d / "v.wav",
                d / "grid.json",
                d / "chords.json",
                d / "out.wav",
                base_accomp_path=base,
                start_s=2 if region else None,
                end_s=3 if region else None,
            )
        audio, rate = sf.read(d / "out.wav")
        assert rate == sr and audio.shape == (len(vocal), 2)
        return audio[:, 0], vocal, prefix


def test_whole_track():
    for level in (None, 0, 0.018, 0.8):
        audio, vocal, _ = _generate(level)
        expected = level if level == 0.8 else 10 ** (-4 / 20)
        assert abs(arrange._rms(audio) / arrange._rms(vocal) - expected) < 1e-4


def test_partial():
    sr = arrange.SR
    for level in (None, 0.018, 0.8):
        audio, vocal, prefix = _generate(level, region=True)
        assert prefix == (level == 0.8)
        expected = vocal * (level or 0)
        assert np.allclose(audio[: 2 * sr], expected[: 2 * sr], atol=2e-7)
        assert np.allclose(audio[3 * sr :], expected[3 * sr :], atol=2e-7)
        assert arrange._rms(audio[2 * sr : 3 * sr]) > 0.04


def test_silent():
    try:
        _generate(0.018, silent=True)
    except arrange.ArrangeError:
        return
    raise AssertionError("静音生成结果不应保存为成功版本")


def test_edge_dynamics():
    sr = 8000
    original = np.full((6 * sr, 2), 0.1, dtype=np.float64)
    original[0] = (0.995, -0.991)
    original[-1] = (0.977, 0.998)
    generated = np.full((4 * sr, 2), 0.2, dtype=np.float32)
    generated[2 * sr :] *= 2
    before = generated.copy()
    out = arrange.equal_power_splice(original, generated, 1, 5, sr)
    assert np.array_equal(out[:sr], original[:sr])
    assert np.array_equal(out[5 * sr :], original[5 * sr :])
    assert np.array_equal(out[2 * sr : 4 * sr], generated[sr : 3 * sr])
    assert np.array_equal(generated, before)
    assert np.allclose(out[sr : sr + sr // 10], 0.1, atol=1e-6)
    assert np.allclose(out[5 * sr - 1], original[5 * sr - 1])
    assert 0.1 < out[5 * sr - sr // 4, 0] < 0.4


def test_local_peak():
    sr = 1000
    original = np.full((4 * sr, 2), 0.1, dtype=np.float32)
    generated = np.full((2 * sr, 2), 0.2, dtype=np.float32)
    generated[sr] = (1.6, -0.8)
    out = arrange.equal_power_splice(original, generated, 1, 3, sr)
    assert np.max(np.abs(out)) <= 0.960001
    assert np.allclose(out[2 * sr], [0.96, -0.48])
    assert np.all(out[2 * sr - 100 : 2 * sr - 50] == 0.2)
    assert np.all(out[2 * sr + 50 : 2 * sr + 100] == 0.2)
    assert np.array_equal(out[:sr], original[:sr])
    assert np.array_equal(out[3 * sr :], original[3 * sr :])


def test_silent_edge_and_short_edit():
    sr = 1000
    orig = np.zeros(3 * sr, dtype=np.float32)
    new = np.full(sr, 0.2, dtype=np.float32)
    out = arrange.equal_power_splice(orig, new, 0, 1, sr)
    assert np.allclose(out[:800], 0.2)
    assert out[999] == 0 and np.all(out[sr:] == 0)
    for start, end in [(1, 1.2), (2, 1), (None, 2), (4, 5)]:
        try:
            arrange._edit_range(start, end, 3, [])
        except arrange.ArrangeError:
            continue
        raise AssertionError("无效选区不应覆盖全曲")
    assert arrange._edit_range(None, None, 3, []) == (False, 0, 3)


def test_restyle_outside_exact():
    sr = arrange.SR
    rng = np.random.default_rng(7)
    original = rng.uniform(-0.15, 0.15, (sr * 3, 2))
    original[0, 0] = 0.995
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)

        def worker(python, cmd, **kwargs):
            sf.write(
                cmd[cmd.index("--out-wav") + 1], np.full(sr, 0.2), sr, subtype="FLOAT"
            )
            return {}

        for subtype in ("PCM_24", "PCM_32", "FLOAT", "DOUBLE"):
            sf.write(d / "base.wav", original, sr, subtype=subtype)
            with patch.object(arrange, "_run_worker", worker):
                arrange.restyle_accompaniment_sa3(
                    d / "base.wav", d / "out.wav", start_s=1, end_s=2
                )
            a, _ = sf.read(d / "base.wav")
            b, _ = sf.read(d / "out.wav")
            assert np.array_equal(a[:sr], b[:sr]) and np.array_equal(
                a[2 * sr :], b[2 * sr :]
            )
            assert np.allclose(b[sr + sr // 2], 0.2)


TESTS = [
    ("边缘匹配与段内动态", test_edge_dynamics),
    ("局部峰值保护与声道联动", test_local_peak),
    ("静音边缘及无效选区", test_silent_edge_and_short_edit),
    ("SA3 高位深选区外逐采样一致", test_restyle_outside_exact),
    ("全曲伴奏响度参照", test_whole_track),
    ("局部清唱拼接", test_partial),
    ("拒绝静音结果", test_silent),
]

if __name__ == "__main__":
    for name, test in TESTS:
        test()
        print("✔", name)
