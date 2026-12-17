"""端到端伴奏编辑调度层（主包 torch-free）。

核心路线：
  - 拍点/强拍：Beat This! (DBN) via envs/beat -> beat_grid.json
  - 和弦轨：支持从原曲 profile 初始化、AccoMontage2 一键重配、或前端/AI 逐小节手改 -> chords.json
  - 伴奏生成/重编：MIDI-SAG (MuseControlLite on Stable Audio Open 1.0) via envs/arrange
  - 伴奏音色润色：Stable Audio 3 (Small-Music / Medium) via envs/sa3
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
BEAT_ENV_PYTHON = REPO / "envs" / "beat" / ".venv" / "bin" / "python"
ARRANGE_ENV_PYTHON = REPO / "envs" / "arrange" / ".venv" / "bin" / "python"
SA3_ENV_PYTHON = REPO / "envs" / "sa3" / ".venv" / "bin" / "python"

BEAT_WORKER = REPO / "workers" / "arrange_beats.py"
SAG_WORKER = REPO / "workers" / "arrange_sag.py"
SA3_WORKER = REPO / "workers" / "arrange_sa3.py"
BEAT_CKPT = REPO / "pretrained" / "beat_this" / "beat_this-final0.ckpt"

SR = 44100
DEFAULT_TIMEOUT_S = 900

ARRANGE_STYLE_PRESETS: List[Dict[str, str]] = [
    {
        "id": "pop_ballad",
        "label": "流行抒情",
        "desc": "钢琴和弦 + 木吉他 + 温暖弦乐 + 轻鼓",
        "prompt": "Warm emotional Mandopop ballad accompaniment with acoustic piano chords, soft acoustic guitar, warm strings pad, bass guitar, and steady light pop drums, instrumental only, no vocals",
    },
    {
        "id": "jazz_lounge",
        "label": "爵士抒情",
        "desc": "Rhodes 电钢 + 贝斯 + 刷鼓 + 爵士吉他",
        "prompt": "Warm lounge jazz ballad accompaniment with Rhodes electric piano chords, upright bass, soft brushed snare drums, and mellow jazz guitar, instrumental only, no vocals",
    },
    {
        "id": "pop_rock",
        "label": "流行摇滚",
        "desc": "电吉他 + 钢琴 + 饱满实鼓与贝斯",
        "prompt": "Energetic uplifting pop rock accompaniment with electric guitar riffs, grand piano chords, warm bass guitar, and driving pop rock drums, instrumental only, no vocals",
    },
    {
        "id": "cinematic_strings",
        "label": "电影管弦",
        "desc": "史诗感弦乐群 + 大钢琴 + 温暖低音",
        "prompt": "Cinematic orchestral pop ballad accompaniment with lush expressive strings ensemble, grand piano chords, warm deep bass, emotional swell, instrumental only, no vocals",
    },
    {
        "id": "acoustic_folk",
        "label": "清新民谣",
        "desc": "原声木吉他分解 + 轻柔钢琴 + 温暖贝斯",
        "prompt": "Intimate acoustic folk pop accompaniment with fingerpicked acoustic guitar, gentle warm piano, subtle acoustic bass, and soft shaker percussion, instrumental only, no vocals",
    },
    {
        "id": "synth_pop",
        "label": "梦幻电子",
        "desc": "模拟合成器铺底 + 琶音键盘 + 流行电子鼓",
        "prompt": "Dreamy modern synthpop ballad accompaniment with lush analog synth pads, arpeggiated warm synth keys, deep sub bass, and crisp electronic pop drums, instrumental only, no vocals",
    },
]

CHORD_STYLE_PRESETS: List[Dict[str, str]] = [
    {"id": "POP_STANDARD", "label": "标准流行", "desc": "自然顺耳的经典流行和声走向"},
    {"id": "POP_COMPLEX", "label": "丰富流行", "desc": "增加七和弦、离调与色彩变化"},
    {"id": "DARK", "label": "深沉忧伤", "desc": "偏向小调与暗色情感走向"},
    {"id": "RANDB", "label": "R&B 律动", "desc": "爵士/R&B 延展和弦色彩"},
]

_FLAT_TO_SHARP = {
    "Db": "C#",
    "Eb": "D#",
    "Gb": "F#",
    "Ab": "G#",
    "Bb": "A#",
}

_CHORD_RE = re.compile(r"^([A-Ga-g])([#b♯♭]?)(?::?)(.*)$")


class ArrangeError(RuntimeError):
    """伴奏分析、配和弦或音频生成失败。"""


@dataclass
class ArrangeResult:
    output_wav: Path
    engine: str
    duration_s: float
    start_s: float
    end_s: float
    elapsed_s: float
    receipt: Dict[str, Any] = field(default_factory=dict)


def normalize_chord_label(raw: str) -> str:
    """将用户输入或 profile 里的和弦名规范化为 MuseControlLite 兼容的 BTC 标签。

    例：'Bbm' -> 'A#:min', 'A#m7' -> 'A#:min7', 'C#maj7' -> 'C#:maj7', 'F#' -> 'F#'
    """
    s = (raw or "").strip()
    if not s or s.upper() in ("N", "NC", "NONE"):
        return "N"
    m = _CHORD_RE.match(s)
    if not m:
        return s
    root = m.group(1).upper()
    acc = m.group(2).replace("♯", "#").replace("♭", "b")
    root_full = _FLAT_TO_SHARP.get(root + acc, root + acc)
    qual = (m.group(3) or "").strip()
    if not qual or qual.lower() in ("maj", "major"):
        return root_full
    q_low = qual.lower()
    if q_low in ("m", "min", "minor"):
        return f"{root_full}:min"
    if q_low in ("m7", "min7"):
        return f"{root_full}:min7"
    if q_low in ("maj7", "m7+", "major7"):
        return f"{root_full}:maj7"
    if q_low in ("7", "dom7"):
        return f"{root_full}:7"
    if q_low in ("dim", "dim7", "aug", "sus2", "sus4", "add9", "5", "1"):
        return f"{root_full}:{q_low}"
    return f"{root_full}:{qual}"


def display_chord_label(btc: str) -> str:
    """将 BTC 标签转成前端友好展示名（'A#:min7' -> 'A#m7', 'C#:maj7' -> 'C#maj7'）。"""
    if not btc or btc == "N":
        return "N"
    if ":" not in btc:
        return btc
    root, qual = btc.split(":", 1)
    if qual == "min":
        return f"{root}m"
    if qual == "min7":
        return f"{root}m7"
    if qual in ("1", "5"):
        return root
    return f"{root}{qual}"


def resolve_style_prompt(style_or_prompt: str) -> str:
    """如果传入预设 ID 则展开为完整英文提示词，否则原样返回自定义 prompt。"""
    key = (style_or_prompt or "").strip()
    for p in ARRANGE_STYLE_PRESETS:
        if p["id"] == key:
            return p["prompt"]
    return key or ARRANGE_STYLE_PRESETS[0]["prompt"]


def pick_best_gpu(explicit_gpu: Optional[int] = None) -> int:
    """优先使用显式指定 GPU 或环境变量，否则通过 nvidia-smi 自动选择剩余显存最多的卡。"""
    if explicit_gpu is not None:
        return int(explicit_gpu)
    env_gpu = os.environ.get("SONG_EDIT_ARRANGE_GPU") or os.environ.get("SONG_EDIT_GPU")
    if env_gpu is not None and env_gpu.strip().isdigit():
        return int(env_gpu.strip())
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        cands: List[Tuple[int, int]] = []
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                cands.append((int(parts[1]), int(parts[0])))
        if cands:
            cands.sort(reverse=True)
            return cands[0][1]
    except Exception:
        pass
    return 0


def _run_worker(
    python_bin: Path,
    cmd: List[str],
    gpu: Optional[int],
    timeout_s: int = DEFAULT_TIMEOUT_S,
) -> Dict[str, Any]:
    if not python_bin.is_file():
        raise ArrangeError(f"推理环境不存在：{python_bin}")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(pick_best_gpu(gpu))
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"

    full_cmd = [str(python_bin), *cmd]
    log.info("Running arrange worker (GPU %s): %s", env["CUDA_VISIBLE_DEVICES"], " ".join(full_cmd))
    proc = subprocess.run(
        full_cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout_s,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout).splitlines()[-25:])
        raise ArrangeError(f"Worker 执行失败 (exit={proc.returncode}):\n{tail}")

    # Parse last JSON line from stdout if present
    for line in reversed((proc.stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
    return {"ok": True}


def snap_range_to_downbeats(
    start_s: float,
    end_s: float,
    downbeats: Sequence[float],
    duration_s: float,
) -> Tuple[float, float]:
    """将选区起止点吸附到最近的强拍小节线；保证结束点严格大于起点。"""
    s0 = max(0.0, min(float(start_s), duration_s))
    s1 = max(0.0, min(float(end_s), duration_s))
    if s1 <= s0:
        return 0.0, duration_s
    if not downbeats:
        return round(s0, 4), round(s1, 4)

    grid = sorted({0.0, *[float(x) for x in downbeats if 0.0 < float(x) < duration_s], float(duration_s)})
    snapped_start = min(grid, key=lambda t: abs(t - s0))
    snapped_end = min(grid, key=lambda t: abs(t - s1))
    if snapped_end <= snapped_start + 0.5:
        # Take the next downbeat after snapped_start
        higher = [t for t in grid if t > snapped_start + 0.5]
        snapped_end = higher[0] if higher else duration_s
    return round(snapped_start, 4), round(snapped_end, 4)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def _match_rms(src: np.ndarray, ref_rms: float) -> np.ndarray:
    cur = _rms(src)
    if cur < 1e-8 or ref_rms < 1e-8:
        return src
    return src * min(ref_rms / cur, 0.92 / max(float(np.max(np.abs(src))), 1e-8))


def _file_rms(path: Path, start: float = 0, end: Optional[float] = None) -> float:
    energy = 0.0
    count = 0
    with sf.SoundFile(path) as audio:
        audio.seek(min(len(audio), round(start * audio.samplerate)))
        stop = len(audio) if end is None else min(len(audio), round(end * audio.samplerate))
        while audio.tell() < stop:
            block = audio.read(min(65536, stop - audio.tell()), dtype="float64")
            if not block.size:
                break
            energy += float(np.sum(block * block))
            count += block.size
    return (energy / max(count, 1)) ** 0.5


def _weak_backing(base_rms: float, vocal_rms: float) -> bool:
    # 分离清唱也常产生非零残音。无歌声的纯器乐段只检查静音底限。
    return base_rms < max(1e-5, vocal_rms * 10 ** (-24 / 20))


def has_usable_backing(
    backing: Optional[Path], vocals: Path, *, start: Optional[float] = None,
    end: Optional[float] = None, downbeats: Sequence[float] = (),
) -> bool:
    if backing is None:
        return False
    _, left, right = _edit_range(start, end, sf.info(backing).duration, downbeats)
    base = _file_rms(backing, left, right)
    voice = _file_rms(vocals, left, right) if vocals.is_file() else 0.0
    return not _weak_backing(base, voice)


def _vocal_reference(vocal_path: Path, base_rms: float) -> Optional[float]:
    """清唱按人声下方 4 dB 生成伴奏。"""
    vocal_rms = _file_rms(vocal_path)
    if _weak_backing(base_rms, vocal_rms):
        return vocal_rms * 10 ** (-4 / 20)
    return None


def _edit_range(
    start: Optional[float], end: Optional[float], duration: float, downbeats: Sequence[float],
) -> Tuple[bool, float, float]:
    """显式选区无效时不能退回整曲重编。"""
    if start is None and end is None:
        return False, 0.0, duration
    if start is None or end is None or not np.isfinite([start, end]).all():
        raise ArrangeError("局部伴奏编辑需要有效的起止时间")
    left, right = max(float(start), 0.0), min(float(end), duration)
    if right <= left:
        raise ArrangeError("伴奏选区不在歌曲范围内或结束时间早于起点")
    if downbeats:
        left, right = snap_range_to_downbeats(left, right, downbeats, duration)
    if right - left <= 0.5:
        raise ArrangeError("局部伴奏编辑需要超过 0.5 秒的选区")
    return True, left, right


def _read_backing(path: Path) -> Tuple[np.ndarray, int, str]:
    """局部写回时保留浮点或高位深原轨，避免对未编辑样本再次量化。"""
    with sf.SoundFile(path) as source:
        subtype = source.subtype if source.subtype in {"FLOAT", "DOUBLE", "PCM_32"} else "PCM_24"
        dtype = "float64" if subtype in {"DOUBLE", "PCM_32"} else "float32"
        samples = source.read(always_2d=True, dtype=dtype)
        if samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)
        return samples[:, :2], source.samplerate, subtype


def _blend_edge(old: np.ndarray, new: np.ndarray, fade: int, sr: int, *, match: bool) -> None:
    """两段均从接缝向内排列。只在边缘借用原伴奏的电平，随后平滑恢复生成增益。"""
    window = min(len(new), round(0.30 * sr))
    if match and window:
        ref, cur = _rms(old[:window]), _rms(new[:window])
        if min(ref, cur) > 1e-4:
            gain = np.clip(ref / cur, 0.5, 2.0)
            # 每侧最多半秒，短选区也留出未调增益的中段。
            n = min(len(new), max(fade, round(0.50 * sr)))
            envelope = np.ones(n, dtype=np.float32)
            if n > fade:
                envelope[fade:] = np.cos(np.linspace(0, np.pi / 2, n - fade)) ** 2
            new[:n] *= (1 + (gain - 1) * envelope[:, None])

    # 对相位相近的旧/新音频补偿叠加增益，避免相同波形在中点抬高 3 dB。
    a, b = old[:fade], new[:fade]
    denom = _rms(a) * _rms(b)
    corr = np.clip(np.mean(a * b) / denom, 0, 1) if denom > 1e-12 else 0.0
    angle = np.linspace(0, np.pi / 2, fade)[:, None]
    left, right = np.cos(angle), np.sin(angle)
    b[:] = (a * left + b * right) / np.sqrt(1 + 2 * corr * left * right)
    b[0] = a[0]


def _limit_region(seg: np.ndarray, sr: int) -> None:
    """双声道联动的局部峰值保护。每个区块两端的增益都不超过该区块允许值。"""
    if np.max(np.abs(seg)) <= 0.96:
        return
    block = max(1, round(0.01 * sr))
    starts = np.arange(0, len(seg), block)
    peaks = np.maximum.reduceat(np.max(np.abs(seg), axis=1), starts)
    gains = 0.96 / np.maximum(peaks, 0.96)
    knots = np.minimum(np.r_[1.0, gains], np.r_[gains, 1.0])
    envelope = np.interp(np.arange(len(seg)), np.r_[starts, len(seg)], knots)
    seg *= envelope[:, None]


def equal_power_splice(
    orig: np.ndarray,
    new_seg: np.ndarray,
    start_s: float,
    end_s: float,
    sr: int = SR,
    fade_ms: float = 120.0,
    *,
    target_rms: Optional[float] = None,
) -> np.ndarray:
    """只在选区内拼接。已有伴奏仅匹配边缘，清唱可显式指定人声参照电平。"""
    out = orig.copy()
    n_total = len(out)
    s0 = max(0, min(round(start_s * sr), n_total))
    s1 = max(s0, min(round(end_s * sr), n_total))
    seg_len = s1 - s0
    if not seg_len:
        return out

    # 内部按帧 × 声道处理，避免改动调用方的输入或降低选区外的精度。
    view = out[:, None] if out.ndim == 1 else out
    old = view[s0:s1]
    seg = new_seg[:seg_len].astype(np.float32)
    if seg.ndim == 1:
        seg = seg[:, None]
    if seg.shape[1] == 1 and view.shape[1] > 1:
        seg = np.repeat(seg, view.shape[1], axis=1)
    seg = seg[:, :view.shape[1]]
    if len(seg) < seg_len:
        seg = np.pad(seg, ((0, seg_len - len(seg)), (0, 0)))

    if target_rms is not None:
        seg = _match_rms(seg, target_rms)

    edge = seg_len // 3
    fade = min(round(fade_ms * sr / 1000), edge)
    if fade >= 2:
        if s0:
            _blend_edge(old[:edge], seg[:edge], fade, sr, match=target_rms is None)
        if s1 < n_total:
            _blend_edge(old[::-1][:edge], seg[::-1][:edge], fade, sr, match=target_rms is None)

    _limit_region(seg, sr)
    old[:] = seg
    return out


def init_chords_from_profile(
    profile: Optional[Mapping[str, Any]],
    beat_grid: Optional[Mapping[str, Any]],
    duration_s: float,
) -> Dict[str, Any]:
    """基于现有 music_profile.json 与 beat_grid.json 初始化可编辑和弦轨（零推理耗时）。"""
    key_info = (profile or {}).get("key") or {}
    key_tonic = str(key_info.get("tonic") or "C")
    key_mode = str(key_info.get("mode") or "major")
    raw_chords = (profile or {}).get("chords") or []
    downbeats = [float(x) for x in ((beat_grid or {}).get("downbeats") or []) if 0.0 <= float(x) <= duration_s]

    # Build bar boundaries from downbeats
    bars: List[Tuple[int, float, float]] = []
    if downbeats:
        if downbeats[0] > 0.25:
            bars.append((0, 0.0, downbeats[0]))
        for i, db in enumerate(downbeats):
            nxt = downbeats[i + 1] if i + 1 < len(downbeats) else duration_s
            if nxt > db + 0.1:
                bars.append((i + 1, db, nxt))
    else:
        step = 3.0
        t = 0.0
        idx = 1
        while t < duration_s - 0.1:
            bars.append((idx, t, min(duration_s, t + step)))
            t += step
            idx += 1

    # Assign each bar the chord with largest temporal overlap in raw_chords
    default_chord = normalize_chord_label(f"{key_tonic}{'m' if key_mode == 'minor' else ''}")
    segments: List[Dict[str, Any]] = []
    for bar_idx, a, b in bars:
        best_chord = default_chord
        best_ov = 0.0
        for rc in raw_chords:
            rs = float(rc.get("start", rc.get("start_s", 0.0)))
            re_ = float(rc.get("end", rc.get("end_s", 0.0)))
            ov = max(0.0, min(b, re_) - max(a, rs))
            if ov > best_ov:
                best_ov = ov
                best_chord = normalize_chord_label(str(rc.get("chord") or rc.get("label") or default_chord))
        segments.append({"bar": int(bar_idx), "start": round(a, 4), "end": round(b, 4), "chord": best_chord})

    return {
        "key": key_tonic,
        "mode": key_mode,
        "source": "orig_profile" if raw_chords else "default_tonic",
        "segments": segments,
    }


def detect_beats(
    audio_path: Path,
    out_json: Path,
    *,
    input_kind: str = "mix",
    gpu: Optional[int] = None,
) -> Dict[str, Any]:
    """运行 Beat This! (DBN) 提取拍点与强拍网格，落盘 beat_grid.json。"""
    _run_worker(
        BEAT_ENV_PYTHON,
        [
            str(BEAT_WORKER),
            "--audio",
            str(audio_path),
            "--out",
            str(out_json),
            "--ckpt",
            str(BEAT_CKPT),
            "--input-kind",
            input_kind,
        ],
        gpu=gpu,
        timeout_s=300,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def harmonize_chords(
    vocal_path: Path,
    beat_grid_path: Path,
    out_json: Path,
    *,
    key: str = "auto",
    mode: str = "major",
    chord_style: str = "POP_STANDARD",
    chords_per_bar: int = 1,
    gpu: Optional[int] = None,
) -> Dict[str, Any]:
    """运行 GAME + AccoMontage2 根据人声旋律自动生成和弦轨，落盘 chords.json。"""
    _run_worker(
        ARRANGE_ENV_PYTHON,
        [
            str(SAG_WORKER),
            "harmonize",
            "--vocal",
            str(vocal_path),
            "--beat-grid",
            str(beat_grid_path),
            "--out",
            str(out_json),
            "--key",
            key,
            "--mode",
            mode,
            "--chord-style",
            chord_style,
            "--chords-per-bar",
            str(chords_per_bar),
        ],
        gpu=gpu,
        timeout_s=300,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def generate_accompaniment_sag(
    vocal_path: Path,
    beat_grid_path: Path,
    chords_path: Path,
    out_wav: Path,
    *,
    prompt: str = "pop_ballad",
    base_accomp_path: Optional[Path] = None,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    use_prefix_context: bool = True,
    snap_to_bars: bool = True,
    steps: int = 50,
    guidance_text: float = 7.0,
    guidance_con: float = 1.5,
    seed: int = 42,
    gpu: Optional[int] = None,
) -> ArrangeResult:
    """运行 MIDI-SAG 生成整曲或局部选区伴奏。

    - 若指定了 [start_s, end_s] 且存在 base_accomp_path：
      1) 可选吸附到强拍小节线；
      2) 若 use_prefix_context=True 且 start_s >= 1.0s，提取选区前最多 7.5s 原伴奏作为单边 audio_condition；
      3) 仅在选区边缘匹配电平并做 120ms 交叉淡化，峰值保护限于选区。
    - 若未指定选区（整曲重编）：自动利用 worker 内置的滑窗续写完整覆盖整首时长。
    """
    t0 = time.perf_counter()
    info = sf.info(str(vocal_path))
    total_dur = float(info.duration)
    bg = json.loads(beat_grid_path.read_text(encoding="utf-8"))
    downbeats = [float(x) for x in bg.get("downbeats", [])]

    is_region, s0, s1 = _edit_range(start_s, end_s, total_dur, downbeats if snap_to_bars else ())

    resolved_prompt = resolve_style_prompt(prompt)

    with tempfile.TemporaryDirectory(prefix="song_edit_sag_") as td:
        td_p = Path(td)
        seg_wav = td_p / "sag_seg.wav"
        receipt_p = td_p / "receipt.json"
        prefix_p = td_p / "prefix.wav"

        # Normalize chord labels before passing to worker
        chords_obj = json.loads(chords_path.read_text(encoding="utf-8"))
        for seg in chords_obj.get("segments", []):
            seg["chord"] = normalize_chord_label(seg.get("chord", "N"))
        norm_chords_p = td_p / "chords_norm.json"
        norm_chords_p.write_text(json.dumps(chords_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        prefix_arg = ""
        base_wav = None
        subtype = "PCM_24"
        if base_accomp_path is not None and Path(base_accomp_path).is_file():
            base_wav, sr_b, subtype = _read_backing(base_accomp_path)
            if sr_b != SR:
                raise ArrangeError(f"原伴奏采样率需为 {SR} Hz，当前为 {sr_b} Hz")

        base_rms = _rms(base_wav) if base_wav is not None else 0.0
        if is_region and base_wav is not None:
            # 已有局部伴奏时，其他空白选区仍要按人声电平配器。
            local = base_wav[round(s0 * SR):round(s1 * SR)]
            if not local.size or _weak_backing(_rms(local), _file_rms(vocal_path, s0, s1)):
                base_rms = 0.0
        vocal_ref = _vocal_reference(vocal_path, base_rms)
        if is_region and base_wav is not None and vocal_ref is None and use_prefix_context and s0 >= 1.5:
            pre_len_s = min(7.5, s0)
            pre_start_f = round((s0 - pre_len_s) * SR)
            pre_end_f = round(s0 * SR)
            sf.write(prefix_p, base_wav[pre_start_f:pre_end_f], SR, subtype="PCM_24")
            prefix_arg = str(prefix_p)

        cmd = [
            str(SAG_WORKER),
            "generate",
            "--vocal",
            str(vocal_path),
            "--beat-grid",
            str(beat_grid_path),
            "--chords",
            str(norm_chords_p),
            "--prompt",
            resolved_prompt,
            "--start",
            f"{s0:.4f}",
            "--end",
            f"{s1:.4f}",
            "--out-wav",
            str(seg_wav),
            "--receipt",
            str(receipt_p),
            "--steps",
            str(steps),
            "--guidance-text",
            str(guidance_text),
            "--guidance-con",
            str(guidance_con),
            "--seed",
            str(seed),
        ]
        if prefix_arg:
            cmd.extend(["--prefix-audio", prefix_arg])

        receipt = _run_worker(ARRANGE_ENV_PYTHON, cmd, gpu=gpu, timeout_s=DEFAULT_TIMEOUT_S)
        gen_seg, sr_g = sf.read(str(seg_wav), always_2d=True, dtype="float32")
        if sr_g != SR or not gen_seg.size or not np.isfinite(gen_seg).all() or _rms(gen_seg) < 1e-8:
            raise ArrangeError("MIDI-SAG 返回空白或无效音频，请重试或更换风格")

        out_wav.parent.mkdir(parents=True, exist_ok=True)
        target_n = round(total_dur * SR)
        if is_region:
            if base_wav is None:
                base_wav = np.zeros((target_n, 2), dtype=np.float32)
            final_wav = equal_power_splice(base_wav, gen_seg, s0, s1, sr=SR, target_rms=vocal_ref)
        else:
            gen_seg = _match_rms(gen_seg, vocal_ref if vocal_ref is not None else base_rms)
            if len(gen_seg) > target_n:
                final_wav = gen_seg[:target_n]
            elif len(gen_seg) < target_n:
                final_wav = np.pad(gen_seg, ((0, target_n - len(gen_seg)), (0, 0)))
            else:
                final_wav = gen_seg

        sf.write(out_wav, final_wav, SR, subtype=subtype if is_region else "PCM_24")

    return ArrangeResult(
        output_wav=out_wav,
        engine="midi_sag",
        duration_s=round(total_dur, 4),
        start_s=round(s0, 4),
        end_s=round(s1, 4),
        elapsed_s=round(time.perf_counter() - t0, 3),
        receipt=receipt,
    )


def restyle_accompaniment_sa3(
    accomp_path: Path,
    out_wav: Path,
    *,
    prompt: str = "cinematic_strings",
    model: str = "medium",
    noise_level: float = 0.45,
    start_s: Optional[float] = None,
    end_s: Optional[float] = None,
    beat_grid_path: Optional[Path] = None,
    snap_to_bars: bool = True,
    steps: int = 8,
    seed: int = 42,
    gpu: Optional[int] = None,
) -> ArrangeResult:
    """运行 Stable Audio 3 Audio-to-Audio 对已有伴奏做音色/风格润色。

    推荐 noise_level 区间为 [0.30, 0.50]（实测 Medium 全程拍点与强拍 F1 = 1.000）。
    """
    t0 = time.perf_counter()
    base_wav, sr, subtype = _read_backing(accomp_path)
    total_dur = len(base_wav) / float(sr)

    downbeats: List[float] = []
    if beat_grid_path is not None and Path(beat_grid_path).is_file():
        bg = json.loads(Path(beat_grid_path).read_text(encoding="utf-8"))
        downbeats = [float(x) for x in bg.get("downbeats", [])]

    is_region, s0, s1 = _edit_range(start_s, end_s, total_dur, downbeats if snap_to_bars else ())

    source = base_wav[round(s0 * sr):round(s1 * sr)]
    if sr != SR or not source.size or not np.isfinite(source).all() or _rms(source) < 1e-5:
        raise ArrangeError("请提供 44.1 kHz 的有效伴奏，静音选区请先生成伴奏")
    resolved_prompt = resolve_style_prompt(prompt)
    clamped_noise = max(0.10, min(0.85, float(noise_level)))

    with tempfile.TemporaryDirectory(prefix="song_edit_sa3_") as td:
        td_p = Path(td)
        in_slice = td_p / "in.wav"
        out_slice = td_p / "out.wav"
        receipt_p = td_p / "receipt.json"

        if is_region:
            i0, i1 = round(s0 * sr), round(s1 * sr)
            sf.write(in_slice, base_wav[i0:i1], sr, subtype="PCM_24")
            src_arg = in_slice
        else:
            src_arg = accomp_path

        receipt = _run_worker(
            SA3_ENV_PYTHON,
            [
                str(SA3_WORKER),
                "--input-wav",
                str(src_arg),
                "--out-wav",
                str(out_slice),
                "--prompt",
                resolved_prompt,
                "--model",
                model,
                "--mode",
                "restyle",
                "--noise-level",
                f"{clamped_noise:.3f}",
                "--steps",
                str(steps),
                "--seed",
                str(seed),
                "--receipt",
                str(receipt_p),
            ],
            gpu=gpu,
            timeout_s=DEFAULT_TIMEOUT_S,
        )

        gen_wav, sr_g = sf.read(str(out_slice), always_2d=True, dtype="float32")
        if (sr_g != sr or len(gen_wav) != len(source) or not np.isfinite(gen_wav).all()
                or _weak_backing(_rms(gen_wav), _rms(source))):
            raise ArrangeError("Stable Audio 3 返回静音、长度不符或无效音频，未保存版本")
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        if is_region:
            final_wav = equal_power_splice(base_wav, gen_wav, s0, s1, sr=sr, fade_ms=120.0)
        else:
            final_wav = gen_wav
        sf.write(out_wav, final_wav, sr, subtype=subtype if is_region else "PCM_24")

    return ArrangeResult(
        output_wav=out_wav,
        engine=f"sa3_{model}",
        duration_s=round(total_dur, 4),
        start_s=round(s0, 4),
        end_s=round(s1, 4),
        elapsed_s=round(time.perf_counter() - t0, 3),
        receipt=receipt,
    )
