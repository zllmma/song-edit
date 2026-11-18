"""纯信号处理：切片、去静音、时长适配、拼接、响度匹配。

这里**不碰模型、不碰 torch**，只依赖 numpy + soundfile；
librosa / pyloudnorm / rubberband 都按需懒加载，缺了会给明确降级或报错。

约定：
- 内部一律 float32、形状 (n_samples, n_channels)、采样率统一到 44.1kHz。
- 所有函数不修改入参，返回新的 Clip。
- 拼接后总样本数必须与输入完全相等，这是「只改区间」的前提。
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

try:
    import soundfile as sf
except ImportError as exc:  # pragma: no cover
    raise ImportError("需要 soundfile：uv pip install soundfile") from exc

DEFAULT_SR = 44100
# 人声拼接的默认交叉淡化长度。太短会有「啪」一下，太长会吃掉字头。
DEFAULT_CROSSFADE_S = 0.04


# --------------------------------------------------------------------------
# 数据结构
# --------------------------------------------------------------------------
@dataclass
class Clip:
    """一段音频。samples 形状恒为 (n_samples, n_channels)，float32。"""

    samples: np.ndarray
    sr: int

    def __post_init__(self) -> None:
        if self.samples.ndim != 2:
            raise ValueError(f"samples 必须是二维 (n, ch)，收到 shape={self.samples.shape}")
        if self.samples.dtype != np.float32:
            self.samples = self.samples.astype(np.float32)
        if self.sr <= 0:
            raise ValueError(f"采样率非法：{self.sr}")

    def __len__(self) -> int:
        return int(self.samples.shape[0])

    @property
    def channels(self) -> int:
        return int(self.samples.shape[1])

    @property
    def duration(self) -> float:
        return len(self) / self.sr


# --------------------------------------------------------------------------
# 读写
# --------------------------------------------------------------------------
def load(path: str | Path, *, sr: int | None = None, mono: bool = False) -> Clip:
    """读 wav，统一成 (n, ch) float32。sr 给了就顺便重采样。"""
    data, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    clip = Clip(data, int(file_sr))
    if sr is not None and sr != file_sr:
        clip = resample(clip, sr)
    if mono:
        clip = to_mono(clip)
    return clip


def save(path: str | Path, clip: Clip, *, subtype: str = "PCM_24") -> None:
    """写 wav。父目录不存在会自动建。

    整数 PCM 不能表示超过 0 dBFS 的样本，遇到会硬削波，这里先警告；
    需要修复时调用 prevent_clipping()（常见于 MP3 解码出来的 overs）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if subtype.upper().startswith("PCM"):
        peak = peak_linear(clip)
        if peak > 1.0:
            warnings.warn(
                f"{path.name}: 峰值 {20 * np.log10(peak):+.2f} dBFS 超过 0 dBFS，"
                f"写成 {subtype} 会被削波；可先调用 prevent_clipping()",
                RuntimeWarning,
            )
    sf.write(str(path), clip.samples, clip.sr, subtype=subtype)


def probe_duration(path: str | Path) -> float:
    """只读文件头拿时长，不加载整段。"""
    info = sf.info(str(path))
    return info.frames / info.samplerate


def envelope(
    clip: Clip,
    n_buckets: int = 1600,
    *,
    start: float | None = None,
    end: float | None = None,
) -> tuple[list[float], list[float]]:
    """把波形压成 n_buckets 个 (最小值, 最大值) 包络点，给界面画图用。

    用最小值/最大值而不是单一幅值，是因为不对称波形（加了失真或单极性偏移）
    用幅值画会失真，而 min/max 是 DAW 里的标准画法。

    start/end 是秒，只统计这一段——界面上「全曲概览」和「选区放大」是两个
    分辨率。返回的 (mins, maxs) 长度相同；样本不足时桶数会变少，调用方按
    len() 判断即可。
    """
    if n_buckets < 1:
        raise ValueError(f"n_buckets 必须为正，收到 {n_buckets}")

    sr = clip.sr
    n_total = len(clip)

    i0 = 0 if start is None else int(round(max(0.0, start) * sr))
    i1 = n_total if end is None else int(round(end * sr))
    i0 = min(max(i0, 0), n_total)
    i1 = min(max(i1, i0), n_total)

    # 先按索引切片再降声道：整首歌 86MB，选区可能只有十几秒，
    # 每次都全量 mean 一遍会让「拖选区」明显卡顿。
    seg = clip.samples[i0:i1]
    mono = seg.mean(axis=1) if seg.shape[1] > 1 else seg[:, 0]
    n = len(mono)
    if n == 0:
        return [], []

    # 每桶至少一个样本，否则会出现空桶
    buckets = min(n_buckets, n)
    edges = np.linspace(0, n, buckets + 1).astype(np.int64)
    mins = np.empty(buckets, dtype=np.float32)
    maxs = np.empty(buckets, dtype=np.float32)
    for k in range(buckets):
        a = int(edges[k])
        b = max(int(edges[k + 1]), a + 1)
        chunk = seg[a:b]
        mins[k] = chunk.min()
        maxs[k] = chunk.max()

    return np.round(mins, 4).tolist(), np.round(maxs, 4).tolist()


def peaks(
    path: str | Path,
    n_buckets: int = 1600,
    *,
    start: float | None = None,
    end: float | None = None,
) -> tuple[list[float], list[float]]:
    """envelope 的便捷版：自己读文件。界面请用 envelope 复用已读入的 Clip。"""
    if n_buckets < 1:  # 参数错了就别去读盘
        raise ValueError(f"n_buckets 必须为正，收到 {n_buckets}")
    return envelope(load(path), n_buckets, start=start, end=end)


def describe(clip: Clip) -> dict:
    """界面上方那行元信息：时长 / 采样率 / 声道 / 峰值。"""
    peak = peak_linear(clip)
    return {
        "duration_s": round(clip.duration, 6),
        "sample_rate": clip.sr,
        "channels": clip.channels,
        "peak_dbfs": round(20 * float(np.log10(max(peak, 1e-12))), 2),
    }


def probe(path: str | Path, n_buckets: int = 2000) -> dict:
    """一次读盘拿到界面需要的全部信息：元信息 + 波形包络。

    以前界面分两步问（元信息 + 包络），同一个文件要 open 三遍：sf.info 一遍、
    算峰值一遍、算包络一遍。MP3 每遍还要重新解析 ID3，既慢又重复刷解码器的
    警告，所以合并成一次读取。
    """
    clip = load(path)
    mins, maxs = envelope(clip, n_buckets)
    return {**describe(clip), "peaks": {"min": mins, "max": maxs}}


# --------------------------------------------------------------------------
# 声道 / 采样率
# --------------------------------------------------------------------------
def to_mono(clip: Clip) -> Clip:
    if clip.channels == 1:
        return clip
    return Clip(clip.samples.mean(axis=1, keepdims=True), clip.sr)


def to_channels(clip: Clip, channels: int) -> Clip:
    """单声道复制成多声道；多声道取均值降成单声道；其余情况截断/补零。"""
    if channels < 1:
        raise ValueError(f"channels 必须 >= 1，收到 {channels}")
    if clip.channels == channels:
        return clip
    if channels == 1:
        return to_mono(clip)
    if clip.channels == 1:
        return Clip(np.repeat(clip.samples, channels, axis=1), clip.sr)
    if clip.channels > channels:
        return Clip(clip.samples[:, :channels].copy(), clip.sr)
    pad = np.zeros((len(clip), channels - clip.channels), dtype=np.float32)
    return Clip(np.concatenate([clip.samples, pad], axis=1), clip.sr)


def resample(clip: Clip, sr: int) -> Clip:
    """重采样。优先 librosa，其次 scipy，都没有就抛错（不静默降质）。"""
    if sr == clip.sr:
        return clip
    ratio = sr / clip.sr
    try:
        import librosa

        y = np.ascontiguousarray(clip.samples.T)          # (ch, n)
        out = librosa.resample(y, orig_sr=clip.sr, target_sr=sr)
        return Clip(np.ascontiguousarray(out.T), sr)
    except ImportError:
        pass
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(sr, clip.sr)
        up, down = sr // g, clip.sr // g
        out = resample_poly(clip.samples, up, down, axis=0)
        return Clip(out.astype(np.float32), sr)
    except ImportError as exc:
        raise RuntimeError(
            "重采样需要 librosa 或 scipy，重采样比例 " f"{clip.sr}->{sr}"
        ) from exc


# --------------------------------------------------------------------------
# 切片与静音处理
# --------------------------------------------------------------------------
def _equal_power_ramp(n: int, rising: bool) -> np.ndarray:
    """等功率淡入/淡出曲线，形状 (n, 1)。n=0 时返回空数组。"""
    if n <= 0:
        return np.zeros((0, 1), dtype=np.float32)
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    curve = np.sin(t) if rising else np.cos(t)
    return curve.reshape(-1, 1)


def slice_clip(
    clip: Clip,
    start: float,
    end: float,
    *,
    fade_in_s: float = 0.01,
    fade_out_s: float = 0.01,
) -> Clip:
    """按秒切片，两端加余弦淡入淡出，避免切点爆音。"""
    if start < 0:
        raise ValueError(f"start 不能为负：{start}")
    i0 = int(round(start * clip.sr))
    i1 = int(round(end * clip.sr))
    i1 = min(i1, len(clip))
    if i1 <= i0:
        raise ValueError(f"切片为空：start={start}, end={end}")
    seg = clip.samples[i0:i1].copy()

    n_in = min(int(fade_in_s * clip.sr), len(seg) // 2)
    if n_in > 0:
        seg[:n_in] *= _equal_power_ramp(n_in, rising=True)
    n_out = min(int(fade_out_s * clip.sr), len(seg) // 2)
    if n_out > 0:
        seg[-n_out:] *= _equal_power_ramp(n_out, rising=False)
    return Clip(seg, clip.sr)


def voiced_bounds(
    clip: Clip,
    *,
    threshold_db: float = -40.0,
    frame_s: float = 0.02,
    margin_s: float = 0.01,
) -> tuple[float, float] | None:
    """首尾有声部分的边界（秒，相对 clip 开头）。全静音返回 None。

    按 frame_s 一帧看峰值，两头各留 margin_s 余量避免削掉气口。
    这是 trim_silence 和「选区贴边」功能共用的判定，别各写一套。
    """
    if len(clip) == 0:
        return None

    frame = max(1, int(frame_s * clip.sr))
    mono = np.abs(clip.samples).max(axis=1)
    n_frames = (len(mono) + frame - 1) // frame
    padded = np.zeros(n_frames * frame, dtype=np.float32)
    padded[: len(mono)] = mono
    frame_peak = padded.reshape(n_frames, frame).max(axis=1)

    thr = 10.0 ** (threshold_db / 20.0)
    loud = np.flatnonzero(frame_peak > thr)
    if loud.size == 0:
        return None

    margin = int(margin_s * clip.sr)
    i0 = max(0, int(loud[0]) * frame - margin)
    i1 = min(len(clip), (int(loud[-1]) + 1) * frame + margin)
    return i0 / clip.sr, i1 / clip.sr


def trim_silence(
    clip: Clip,
    *,
    threshold_db: float = -40.0,
    frame_s: float = 0.02,
    margin_s: float = 0.01,
) -> Clip:
    """裁掉首尾静音。按 20ms 帧看峰值，保留一点余量避免削掉气口。"""
    bounds = voiced_bounds(
        clip, threshold_db=threshold_db, frame_s=frame_s, margin_s=margin_s,
    )
    if bounds is None:
        # 全静音：保持等长（调用方通常按长度对齐），只把内容清零
        return Clip(np.zeros_like(clip.samples), clip.sr)

    i0 = int(round(bounds[0] * clip.sr))
    i1 = int(round(bounds[1] * clip.sr))
    return Clip(clip.samples[i0:i1].copy(), clip.sr)


def pad_or_trim_to(clip: Clip, n_samples: int) -> Clip:
    """补零或截断到精确样本数。"""
    if n_samples < 0:
        raise ValueError(f"目标样本数不能为负：{n_samples}")
    cur = len(clip)
    if cur == n_samples:
        return clip
    if cur > n_samples:
        return Clip(clip.samples[:n_samples].copy(), clip.sr)
    pad = np.zeros((n_samples - cur, clip.channels), dtype=np.float32)
    return Clip(np.concatenate([clip.samples, pad], axis=0), clip.sr)


# --------------------------------------------------------------------------
# 时长适配
# --------------------------------------------------------------------------
def _rubberband_cli() -> str | None:
    return shutil.which("rubberband")


def _stretch_rubberband(clip: Clip, rate: float) -> Clip:
    """调用 rubberband CLI，质量最好（保音高、瞬态干净）。"""
    exe = _rubberband_cli()
    if exe is None:
        raise RuntimeError("rubberband 未安装")
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.wav"
        dst = Path(td) / "out.wav"
        sf.write(str(src), clip.samples, clip.sr, subtype="FLOAT")
        subprocess.run(
            [exe, "--time", f"{rate}", str(src), str(dst)],
            check=True,
            capture_output=True,
        )
        out, out_sr = sf.read(str(dst), dtype="float32", always_2d=True)
    return Clip(out, int(out_sr))


def _stretch_librosa(clip: Clip, rate: float) -> Clip:
    import librosa

    y = np.ascontiguousarray(clip.samples.T)              # (ch, n)
    # librosa 的 rate 是「加速倍数」，输出长度 ≈ len/rate，所以取倒数
    out = librosa.effects.time_stretch(y, rate=1.0 / rate)
    return Clip(np.ascontiguousarray(out.T), clip.sr)


def stretch(clip: Clip, rate: float) -> Clip:
    """时间拉伸，rate = 输出长度 / 输入长度；音高不变。

    优先 rubberband（质量最好），退而用 librosa 相位声码器。
    两者都没有就报错——不做重采样这种会跑调的降级。
    """
    if rate <= 0:
        raise ValueError(f"rate 必须为正：{rate}")
    if abs(rate - 1.0) < 1e-4:
        return clip
    if _rubberband_cli():
        return _stretch_rubberband(clip, rate)
    try:
        return _stretch_librosa(clip, rate)
    except ImportError as exc:
        raise RuntimeError(
            "时间拉伸需要 rubberband CLI 或 librosa，两者都没有。"
            "安装其一时不要用重采样代替，否则音高会变。"
        ) from exc


def fit_to_length(
    clip: Clip,
    n_samples: int,
    *,
    tolerance_samples: int = 0,
) -> tuple[Clip, float]:
    """把 clip 调到恰好 n_samples 长度，返回 (新片段, 实际拉伸比)。

    拉伸比接近 1 时直接补零/截断，避免无谓的相位声码器处理。
    """
    if n_samples <= 0:
        raise ValueError(f"目标长度必须为正：{n_samples}")
    cur = len(clip)
    if cur == 0:
        raise ValueError("不能对空片段做时长适配")
    rate = n_samples / cur
    if abs(cur - n_samples) <= tolerance_samples:
        return pad_or_trim_to(clip, n_samples), 1.0
    stretched = stretch(clip, rate)
    return pad_or_trim_to(stretched, n_samples), rate


# --------------------------------------------------------------------------
# 拼接
# --------------------------------------------------------------------------
def splice(
    base: Clip,
    replacement: Clip,
    start: float,
    end: float,
    *,
    crossfade_s: float = DEFAULT_CROSSFADE_S,
) -> Clip:
    """把 [start, end) 换成 replacement，返回与 base **等长**的新片段。

    replacement 会被补齐/截断到区间长度（调用方通常已用 fit_to_length 处理过）。
    交叉淡化完全发生在区间内部：区间外的样本逐点不变，
    区间边界处的值仍等于原信号，所以接缝天然连续。
    """
    i0 = int(round(start * base.sr))
    i1 = int(round(end * base.sr))
    i0 = max(0, i0)
    i1 = min(len(base), i1)
    if i1 <= i0:
        raise ValueError(f"拼接区间为空：start={start}, end={end}")

    if replacement.sr != base.sr:
        replacement = resample(replacement, base.sr)
    if replacement.channels != base.channels:
        replacement = to_channels(replacement, base.channels)

    region_len = i1 - i0
    replacement = pad_or_trim_to(replacement, region_len)

    out = base.samples.copy()
    region = out[i0:i1].copy()
    new = replacement.samples
    xf = min(int(crossfade_s * base.sr), region_len // 4)

    if xf > 0:
        rise = _equal_power_ramp(xf, rising=True)    # sin，0 -> 1
        fall = _equal_power_ramp(xf, rising=False)   # cos，1 -> 0
        new = new.copy()
        # 开头：原信号 cos 淡出、新信号 sin 淡入（平方和为 1 = 等功率）
        new[:xf] = region[:xf] * fall + new[:xf] * rise
        # 结尾：新信号 cos 淡出、原信号 sin 淡入
        new[-xf:] = new[-xf:] * fall + region[-xf:] * rise

    out[i0:i1] = new
    return Clip(out, base.sr)


# --------------------------------------------------------------------------
# 响度与削波
# --------------------------------------------------------------------------
def peak_linear(clip: Clip) -> float:
    """线性峰值（0 dBFS = 1.0）。"""
    return float(np.abs(clip.samples).max()) if len(clip) else 0.0


def prevent_clipping(clip: Clip, *, ceiling_db: float = -0.1) -> Clip:
    """峰值超过 ceiling 时整体降增益，不做硬限幅（避免失真）。

    MP3/AAC 解码后常出现 >0 dBFS 的 overs，写 PCM 前建议过一遍。
    """
    ceiling = 10.0 ** (ceiling_db / 20.0)
    peak = peak_linear(clip)
    if peak <= ceiling or peak == 0.0:
        return clip
    warnings.warn(
        f"峰值 {20 * np.log10(peak):+.2f} dBFS 降至 {ceiling_db:+.1f} dBFS",
        RuntimeWarning,
    )
    return Clip((clip.samples * np.float32(ceiling / peak)).astype(np.float32), clip.sr)


def _lufs(clip: Clip) -> float | None:
    """integrated LUFS；片段太短或没装 pyloudnorm 时返回 None。"""
    try:
        import pyloudnorm as pyln
    except ImportError:
        return None
    if clip.duration < 0.4:            # BS.1770 的积分窗口约 400ms
        return None
    meter = pyln.Meter(clip.sr)
    data = clip.samples if clip.channels > 1 else clip.samples[:, 0]
    return float(meter.integrated_loudness(data))


def _rms_dbfs(clip: Clip) -> float:
    rms = float(np.sqrt(np.mean(np.square(clip.samples, dtype=np.float64))))
    return 20.0 * np.log10(max(rms, 1e-12))


def measure(clip: Clip) -> dict:
    """给 manifest 用的一组客观指标。"""
    peak = peak_linear(clip)
    return {
        "duration_s": round(clip.duration, 4),
        "sr": clip.sr,
        "channels": clip.channels,
        "peak_dbfs": round(20.0 * np.log10(max(peak, 1e-12)), 2),
        "rms_dbfs": round(_rms_dbfs(clip), 2),
        "lufs": None if (v := _lufs(clip)) is None else round(v, 2),
    }


def match_loudness(
    clip: Clip,
    reference: Clip,
    *,
    max_gain_db: float = 12.0,
) -> Clip:
    """把 clip 的整体响度对齐到 reference。

    优先 LUFS（符合听感），片段太短或没装 pyloudnorm 时退回 RMS。
    增益上限 max_gain_db，避免把噪声底噪一起拉起来。
    """
    src_lufs, ref_lufs = _lufs(clip), _lufs(reference)
    if src_lufs is not None and ref_lufs is not None and src_lufs > -70 and ref_lufs > -70:
        gain_db = ref_lufs - src_lufs
        basis = "LUFS"
    else:
        gain_db = _rms_dbfs(reference) - _rms_dbfs(clip)
        basis = "RMS"
        warnings.warn(f"片段过短或缺少 pyloudnorm，响度匹配退回 {basis}", RuntimeWarning)

    gain_db = float(np.clip(gain_db, -max_gain_db, max_gain_db))
    out = clip.samples * np.float32(10.0 ** (gain_db / 20.0))

    peak = float(np.abs(out).max()) if out.size else 0.0
    if peak > 0.999:
        warnings.warn("响度匹配后超过 0 dBFS，已限幅", RuntimeWarning)
        out = out * np.float32(0.999 / peak)
    return Clip(out.astype(np.float32), clip.sr)


# --------------------------------------------------------------------------
# 组装辅助
# --------------------------------------------------------------------------
def align_voiced(
    new_audio: Clip,
    reference: Clip,
    *,
    match_reference_loudness: bool = True,
    max_stretch: float = 0.0,
) -> tuple[Clip, float, dict]:
    """把生成片段按「发声段」对齐到参考区间，两端补静音。

    不能简单地 trim 完再拉伸到整段长度——那等于把静音的时间也分摊到歌声
    上。实测留 0.84 秒静音时，歌声被拉长 14.6%，明显走样。

    这里的做法是：只把「生成的发声段」缩放到「参考的发声段」，静音部分按
    参考区间的位置补零。这样拉伸比反映的是真实的内容长度差。

    返回 (对齐后的片段, 拉伸比, 细节)。
    """
    ref_bounds = voiced_bounds(reference)
    if ref_bounds is None:
        raise ValueError("参考区间整段是静音，没法对齐")
    gen_bounds = voiced_bounds(new_audio)
    if gen_bounds is None:
        raise ValueError("生成的片段是静音，无法拼接")

    r0 = int(round(ref_bounds[0] * reference.sr))
    r1 = int(round(ref_bounds[1] * reference.sr))
    r0 = min(max(r0, 0), len(reference))
    r1 = min(max(r1, r0), len(reference))
    target_len = r1 - r0
    if target_len <= 0:
        raise ValueError("参考区间的发声段为空")

    g0 = int(round(gen_bounds[0] * new_audio.sr))
    g1 = int(round(gen_bounds[1] * new_audio.sr))
    voiced = Clip(new_audio.samples[g0:g1].copy(), new_audio.sr)
    if len(voiced) == 0:
        raise ValueError("生成的片段是静音，无法拼接")

    fitted, rate = fit_to_length(
        voiced, target_len, tolerance_samples=int(0.005 * reference.sr),
    )
    if max_stretch > 0 and abs(rate - 1.0) > max_stretch:
        raise ValueError(
            f"生成片段发声段 {len(voiced) / reference.sr:.2f}s，"
            f"参考发声段 {target_len / reference.sr:.2f}s，"
            f"偏差 {rate - 1:+.1%} 超过允许的 ±{max_stretch:.0%}，"
            "建议调整新词字数或重选区间"
        )

    if match_reference_loudness:
        ref_voiced = Clip(reference.samples[r0:r1].copy(), reference.sr)
        fitted = match_loudness(fitted, ref_voiced)

    out = np.zeros((len(reference), reference.channels), dtype=np.float32)
    out[r0:r0 + len(fitted)] = fitted.samples

    detail = {
        "ref_voiced_s": round(target_len / reference.sr, 4),
        "gen_voiced_s": round(len(voiced) / reference.sr, 4),
        "ref_head_silence_s": round(ref_bounds[0], 4),
        "ref_tail_silence_s": round(reference.duration - ref_bounds[1], 4),
        "stretch_ratio": round(rate, 5),
    }
    return Clip(out, reference.sr), rate, detail


def replace_region(
    base: Clip,
    start: float,
    end: float,
    new_audio: Clip,
    *,
    crossfade_s: float = DEFAULT_CROSSFADE_S,
    match_reference_loudness: bool = True,
    max_stretch: float = 0.0,
) -> tuple[Clip, dict]:
    """完整走一遍「对齐 + 拼接」，返回 (结果, 报告)。

    对齐是按「发声段」做的（见 align_voiced）：只缩放真正唱歌的部分，
    两端静音按参考区间的位置补零。所以 stretch_ratio 现在反映的是内容
    长度的真实差异，不再被静音时长污染。

    Args:
        max_stretch: >0 时，拉伸比超出该范围就拒绝，避免把词拉变形。
                     0 表示不限制。
    """
    i0 = int(round(start * base.sr))
    i1 = min(len(base), int(round(end * base.sr)))
    region_len = i1 - i0
    if region_len <= 0:
        raise ValueError(f"区间为空：start={start}, end={end}")

    # 必须先统一采样率再算长度：24kHz 的片段直接比 44.1kHz 的槽位会差 1.8375 倍，
    # 进而被误判成「时长偏差过大」。
    if new_audio.sr != base.sr:
        new_audio = resample(new_audio, base.sr)
    if new_audio.channels != base.channels:
        new_audio = to_channels(new_audio, base.channels)

    reference = Clip(base.samples[i0:i1].copy(), base.sr)
    fitted, rate, detail = align_voiced(
        new_audio,
        reference,
        match_reference_loudness=match_reference_loudness,
        max_stretch=max_stretch,
    )

    mixed = splice(base, fitted, start, end, crossfade_s=crossfade_s)
    report = {
        "region": [round(start, 4), round(end, 4)],
        "region_len_samples": region_len,
        "region_len_s": round(region_len / base.sr, 4),
        "generated_len_s": round(new_audio.duration, 4),
        "stretch_ratio": round(rate, 5),
        "crossfade_s": crossfade_s,
        "loudness_matched": match_reference_loudness,
        "output_len_samples": len(mixed),
        **detail,
    }
    return mixed, report


def assert_outside_unchanged(
    original: Clip,
    edited: Clip,
    start: float,
    end: float,
    *,
    tolerance_db: float = -60.0,
) -> bool:
    """校验区间外未被改动（峰值差 < tolerance_db）。返回 True 表示通过。"""
    if len(original) != len(edited):
        return False
    i0 = int(round(start * original.sr))
    i1 = int(round(end * original.sr))
    diff = np.abs(edited.samples - original.samples)
    mask = np.ones(len(original), dtype=bool)
    mask[i0:i1] = False
    if not mask.any():
        return True
    peak = float(diff[mask].max())
    return peak <= 10.0 ** (tolerance_db / 20.0)
