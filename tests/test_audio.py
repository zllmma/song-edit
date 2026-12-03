"""audio.py 的冒烟测试。不依赖 pytest，直接跑：

    .venv/bin/python tests/test_audio.py

覆盖：读写往返、切片淡入淡出、去静音、精确长度、时间拉伸、
拼接不变量（等长 + 区间外不变 + 边界连续）、响度匹配、重采样、声道、错误路径。
"""
from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from song_edit import audio  # noqa: E402
from song_edit.audio import Clip  # noqa: E402

TMP = Path("/data/local/tmp/song_edit_audio_test")
SR = 44100


# --------------------------------------------------------------------------
def tone(duration_s: float = 3.0, freq: float = 220.0, channels: int = 2,
         amp: float = 0.3, sr: int = SR) -> Clip:
    t = np.arange(int(duration_s * sr), dtype=np.float32) / sr
    mono = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return Clip(np.stack([mono] * channels, axis=1), sr)


def silence(duration_s: float, channels: int = 2) -> Clip:
    return Clip(np.zeros((int(duration_s * SR), channels), dtype=np.float32), SR)


def concat(*clips: Clip) -> Clip:
    return Clip(np.concatenate([c.samples for c in clips], axis=0), clips[0].sr)


def peak_db(clip: Clip) -> float:
    return 20 * np.log10(max(float(np.abs(clip.samples).max()), 1e-12))


# --------------------------------------------------------------------------
def test_load_save_roundtrip() -> None:
    src = tone(1.5)
    path = TMP / "roundtrip.wav"
    audio.save(path, src)
    back = audio.load(path)

    assert back.sr == SR, back.sr
    assert back.channels == 2
    assert back.samples.dtype == np.float32
    assert abs(back.duration - 1.5) < 1e-3, back.duration
    assert abs(float(audio.probe_duration(path)) - 1.5) < 1e-3
    # PCM_24 往返后应几乎无损
    assert np.abs(back.samples - src.samples).max() < 1e-4


def test_slice_and_fades() -> None:
    src = tone(3.0)
    seg = audio.slice_clip(src, 1.0, 2.0, fade_in_s=0.01, fade_out_s=0.01)

    assert len(seg) == SR, len(seg)
    assert abs(seg.duration - 1.0) < 1e-6
    # 淡入淡出让首尾样本贴近 0
    assert abs(float(seg.samples[0].max())) < 1e-3, seg.samples[0]
    assert abs(float(seg.samples[-1].max())) < 1e-3, seg.samples[-1]
    # 中段保留原幅度（取窗口峰值，单点会撞上正弦零交叉）
    mid = seg.sr // 2
    window = np.abs(seg.samples[mid - 500 : mid + 500])
    assert 0.25 < float(window.max()) < 0.35


def test_trim_silence() -> None:
    src = concat(silence(0.4), tone(1.0), silence(0.4))
    trimmed = audio.trim_silence(src)
    assert abs(trimmed.duration - 1.0) < 0.08, trimmed.duration
    assert peak_db(trimmed) > -12


def test_pad_or_trim_to() -> None:
    src = tone(1.0)
    assert len(audio.pad_or_trim_to(src, len(src) + 500)) == len(src) + 500
    assert len(audio.pad_or_trim_to(src, 1000)) == 1000
    assert len(audio.pad_or_trim_to(src, len(src))) == len(src)


def test_fit_to_length() -> None:
    src = tone(2.0)
    n = len(src)

    same, rate = audio.fit_to_length(src, n, tolerance_samples=0)
    assert len(same) == n and rate == 1.0

    target = n + 9000                                   # +9000/88200 ≈ +10.2%
    fitted, rate = audio.fit_to_length(src, target, tolerance_samples=0)
    assert len(fitted) == target, len(fitted)
    assert 1.09 < rate < 1.12, rate

    near, rate = audio.fit_to_length(src, n + 100, tolerance_samples=200)
    assert len(near) == n + 100 and rate == 1.0


def test_stretch() -> None:
    src = tone(2.0)
    out = audio.stretch(src, 1.25)
    assert abs(out.duration - 2.5) < 0.05, out.duration
    assert out.channels == src.channels
    # 能量不应有明显损失
    assert abs(peak_db(out) - peak_db(src)) < 3


def test_splice_invariants() -> None:
    base = tone(4.0)
    repl = tone(1.5, freq=330.0)
    i0, i1 = int(1.0 * SR), int(2.5 * SR)

    out = audio.splice(base, repl, 1.0, 2.5)

    assert len(out) == len(base), (len(out), len(base))
    # 边界样本仍等于原信号（crossfade 完全在区间内完成）
    assert np.allclose(out.samples[i0], base.samples[i0], atol=1e-6)
    assert np.allclose(out.samples[i1 - 1], base.samples[i1 - 1], atol=1e-6)
    # 区间外逐点不变
    assert audio.assert_outside_unchanged(base, out, 1.0, 2.5, tolerance_db=-120)
    # 区间中段确实换成了新信号（比窗口 RMS，单点会撞上零交叉）
    mid = (i0 + i1) // 2
    win = slice(mid - 2000, mid + 2000)
    rms_diff = np.sqrt(np.mean((out.samples[win] - base.samples[win]) ** 2))
    assert rms_diff > 0.05, rms_diff
    # 无样本级跳变
    jumps = np.abs(np.diff(out.samples[:, 0]))
    assert float(jumps.max()) < 0.2, float(jumps.max())


def test_replace_region() -> None:
    base = tone(6.0)
    generated = concat(silence(0.2), tone(2.1, freq=440.0), silence(0.2))

    out, report = audio.replace_region(base, 2.0, 4.0, generated, max_stretch=0.5)

    assert len(out) == len(base)
    assert audio.assert_outside_unchanged(base, out, 2.0, 4.0)
    for key in ("region", "stretch_ratio", "output_len_samples",
                "gen_voiced_s", "ref_voiced_s", "ref_head_silence_s"):
        assert key in report, key
    assert report["output_len_samples"] == len(base)
    assert abs(report["stretch_ratio"] - 1.0) < 0.06, report["stretch_ratio"]


def test_replace_region_rejects_bad_stretch() -> None:
    base = tone(6.0)
    too_short = tone(0.4)                       # 2s 槽位塞 0.4s，拉伸比 5x
    try:
        audio.replace_region(base, 1.0, 3.0, too_short, max_stretch=0.2)
    except ValueError as e:
        assert "偏差" in str(e), e
    else:
        raise AssertionError("应该因为拉伸比过大而拒绝")


def test_match_loudness() -> None:
    loud = tone(2.0, amp=0.6)
    quiet = tone(2.0, amp=0.06)
    before = audio.measure(quiet)
    # 两者相差 20dB，不放开上限会被默认的 12dB 限幅拦住
    out = audio.match_loudness(quiet, loud, max_gain_db=30.0)
    after = audio.measure(out)

    if before["lufs"] is None or after["lufs"] is None:
        # 没有 pyloudnorm 时走 RMS 分支
        delta = after["rms_dbfs"] - audio.measure(loud)["rms_dbfs"]
        assert abs(delta) < 1.0, delta
    else:
        delta = after["lufs"] - audio.measure(loud)["lufs"]
        assert abs(delta) < 1.0, delta
    assert after["peak_dbfs"] <= 0.0


def test_resample_and_channels() -> None:
    src = tone(1.0, channels=1)
    up = audio.resample(src, 48000)
    assert up.sr == 48000
    assert abs(up.duration - 1.0) < 1e-3, up.duration
    back = audio.resample(up, SR)
    assert abs(back.duration - 1.0) < 1e-3

    stereo = audio.to_channels(src, 2)
    assert stereo.channels == 2
    assert abs(stereo.duration - 1.0) < 1e-6
    mono = audio.to_mono(stereo)
    assert mono.channels == 1
    assert np.abs(mono.samples[:, 0] - src.samples[:, 0]).max() < 1e-6


def test_errors() -> None:
    src = tone(3.0)
    for fn, kw in [
        (audio.slice_clip, dict(start=-1.0, end=1.0)),
        (audio.slice_clip, dict(start=2.0, end=1.0)),
    ]:
        try:
            fn(src, **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"应当报错: {fn.__name__} {kw}")

    try:
        audio.pad_or_trim_to(src, -1)
    except ValueError:
        pass
    else:
        raise AssertionError("负数长度应当报错")

    try:
        audio.fit_to_length(Clip(np.zeros((0, 2), dtype=np.float32), SR), 100)
    except ValueError:
        pass
    else:
        raise AssertionError("空片段应当报错")


def test_prevent_clipping() -> None:
    import warnings as _w
    normal = tone(1.0, amp=0.5)
    assert audio.prevent_clipping(normal) is normal           # 正常信号原样返回
    assert abs(audio.peak_linear(normal) - 0.5) < 1e-3

    hot = Clip(normal.samples * np.float32(3.2), SR)          # 峰值 +10 dBFS (1.6)
    fixed = audio.prevent_clipping(hot, ceiling_db=-0.1)
    ceiling = 10 ** (-0.1 / 20)
    assert audio.peak_linear(fixed) <= ceiling + 1e-6, audio.peak_linear(fixed)
    assert audio.measure(fixed)["peak_dbfs"] <= 0.0

    empty = Clip(np.zeros((0, 2), dtype=np.float32), SR)
    assert audio.peak_linear(empty) == 0.0
    assert audio.prevent_clipping(empty) is empty

    # 写 PCM 时对过载文件应告警
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        audio.save(TMP / "hot.wav", hot)
    assert any("削波" in str(c.message) for c in caught), [str(c.message) for c in caught]



def test_replace_region_resamples() -> None:
    """生成片段采样率与底轨不同时，必须先重采样再比长度。"""
    base = tone(6.0, sr=44100)
    gen = tone(2.0, freq=330.0, sr=24000)          # 2s @ 24k
    out, rep = audio.replace_region(base, 2.0, 4.0, gen, max_stretch=0.10)

    assert len(out) == len(base)
    # 2s 对 2s，比例应接近 1，而不是 44100/24000=1.84
    assert abs(rep["stretch_ratio"] - 1.0) < 0.05, rep["stretch_ratio"]
    assert audio.assert_outside_unchanged(base, out, 2.0, 4.0)



# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
def test_align_voiced_ignores_silence_padding() -> None:
    """参考区间两端有静音时，只缩放发声段，不能把歌声一起拉长。

    旧做法是 trim 完再拉伸到整段长度：这里 4 秒的歌声会被拉到 8 秒，
    拉伸比 2.0，完全走样。
    """
    ref = concat(silence(2.0), tone(4.0, amp=0.3), silence(2.0))
    gen = concat(silence(0.5), tone(4.0, freq=330.0, amp=0.3), silence(0.5))

    fitted, rate, detail = audio.align_voiced(gen, ref, max_stretch=0.1)

    assert len(fitted) == len(ref)
    assert abs(rate - 1.0) < 0.02, f"发声段一样长却拉了 {rate:.3f} 倍"
    assert abs(detail["ref_head_silence_s"] - 2.0) < 0.05, detail
    assert abs(detail["gen_voiced_s"] - 4.0) < 0.05, detail


def test_align_voiced_without_silence() -> None:
    """参考区间贴紧发声时，行为退化成「按内容长度对齐」。"""
    ref = tone(4.0)
    gen = concat(silence(0.2), tone(3.9, amp=0.3), silence(0.2))

    fitted, rate, detail = audio.align_voiced(gen, ref, max_stretch=0.1)

    assert len(fitted) == len(ref)
    assert abs(rate - 4.0 / 3.9) < 0.02, rate
    assert detail["ref_head_silence_s"] < 0.05, detail


def test_align_voiced_rejects_silent_generation() -> None:
    ref = tone(3.0)
    try:
        audio.align_voiced(silence(3.0), ref)
    except ValueError as exc:
        assert "静音" in str(exc)
    else:
        raise AssertionError("全静音的生成片段应该被拒绝")


def test_voiced_bounds() -> None:
    """首尾静音的边界判定：trim 和 GUI 的「去静音」共用同一份逻辑。"""
    quiet = silence(0.5)
    loud = tone(1.0, amp=0.3)
    clip = Clip(np.concatenate([quiet.samples, loud.samples, quiet.samples]), SR)

    bounds = audio.voiced_bounds(clip, margin_s=0.0)
    assert bounds is not None
    lo, hi = bounds
    # 20ms 一帧，允许半帧误差
    assert abs(lo - 0.5) <= 0.025, lo
    assert abs(hi - 1.5) <= 0.025, hi

    # 留余量时两端各往外推，但不会越界
    padded = audio.voiced_bounds(clip, margin_s=0.2)
    assert padded is not None and padded[0] <= 0.31 and padded[1] >= 1.69

    assert audio.voiced_bounds(silence(1.0)) is None


def test_mix_autodetects_accompaniment() -> None:
    """不传伴奏时应该自动找 vocals 同目录的 accompaniment.wav。

    这不是便利功能：delta 模式靠伴奏反推「分离时两轨乘过多少增益」，
    缺了它尺度会退化成 1.0，人声变化量就整体偏小。
    """
    from song_edit import mix as mix_mod

    tmp = TMP / "mixacc"
    tmp.mkdir(parents=True, exist_ok=True)

    vocals = tone(2.0, freq=220.0, amp=0.3)
    accomp = tone(2.0, freq=330.0, amp=0.2)
    edited = tone(2.0, freq=225.0, amp=0.3)
    # 模拟分离：两轨同步乘了 1.5 倍才得到原曲
    mixed = Clip((vocals.samples + accomp.samples) * 1.5, SR)

    audio.save(tmp / "vocals.wav", vocals)
    audio.save(tmp / "accompaniment.wav", accomp)
    audio.save(tmp / "edited.wav", edited)
    audio.save(tmp / "mix.wav", mixed)

    result = mix_mod.mix_back(
        tmp / "mix.wav", tmp / "vocals.wav", tmp / "edited.wav", tmp / "out.wav",
        mode="delta",
    )
    assert abs(result.scale - 1.5) < 0.05, f"尺度没估对：{result.scale}"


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
