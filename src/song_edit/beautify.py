"""歌声美化适配层：连接 libs/huawei_beautify_project 与主进程（保持 torch-free）。

主进程（.venv）只做纯 CPU 的音频规范化、波形包络与展示用 Mel 计算；
RMVPE F0、音符检测、五类技巧推理与 NSF-HiFiGAN 修复全部通过
`workers/beautify_worker.py` 在对应推理环境中子进程执行。
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "workers" / "beautify_worker.py"

SAMPLE_RATE = 44100
HOP_SIZE = 512
HOP_SEC = HOP_SIZE / float(SAMPLE_RATE)
N_MELS = 96
MEL_FMIN = 40.0
MEL_FMAX = 8000.0
DEFAULT_TIMEOUT_S = 1800


class BeautifyError(RuntimeError):
    """歌声美化子进程或环境异常。"""


def beautify_root() -> Path:
    configured = os.environ.get("HUAWEI_BEAUTIFY_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return (REPO / "libs" / "huawei_beautify_project").resolve()


def models_root() -> Path:
    configured = os.environ.get("VOCALSTUDIO_MODELS_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    return (beautify_root() / "models").resolve()


def _abs_no_deref(path: Path) -> Path:
    return Path(os.path.abspath(str(path.expanduser())))


def resolve_env_python(name: str) -> Optional[Path]:
    """按优先级解析美化子环境解释器（不解引用 venv symlink）。

    1. 显式环境变量（MUSIC_PIPELINE_<NAME>_PYTHON / TECHNIQUE_<NAME>_PYTHON）
    2. song-edit/envs/<name>/.venv/bin/python 或 song-edit/envs/<name>/bin/python
    3. MUSIC_PIPELINE_ENVS_DIR/<name>/bin/python
    4. 同级 ../song-beautify-demo/.envs/<name>/bin/python
    5. beautify_root/.envs/<name>/bin/python
    6. Conda（CONDA_EXE / ~/miniconda3 / ~/anaconda3）
    """
    upper = name.upper()
    for env_key in (f"MUSIC_PIPELINE_{upper}_PYTHON", f"TECHNIQUE_{upper}_PYTHON"):
        raw = os.environ.get(env_key)
        if raw:
            p = _abs_no_deref(Path(raw))
            if p.is_file():
                return p

    candidates: List[Path] = [
        REPO / "envs" / name / ".venv" / "bin" / "python",
        REPO / "envs" / name / "bin" / "python",
    ]
    if name == "fireredvad":
        # FireRedVAD 推理（amateur/fireredvad_segment.py）仅依赖 torch + kaldi-native-fbank，
        # 优先复用仓库内的 stars 或 asr 环境，避免单独维护 4.4G 的 fireredvad 虚拟环境。
        for fallback in ("stars", "asr"):
            candidates.extend([
                REPO / "envs" / fallback / ".venv" / "bin" / "python",
                REPO / "envs" / fallback / "bin" / "python",
            ])
    envs_dir = os.environ.get("MUSIC_PIPELINE_ENVS_DIR")
    if envs_dir:
        candidates.append(Path(envs_dir).expanduser() / name / "bin" / "python")
    candidates.extend([
        REPO.parent / "song-beautify-demo" / ".envs" / name / "bin" / "python",
        beautify_root().parent / ".envs" / name / "bin" / "python",
        beautify_root() / ".envs" / name / "bin" / "python",
    ])
    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        conda_base = Path(conda_exe).expanduser().resolve().parent.parent
        candidates.append(conda_base / "envs" / name / "bin" / "python")
    candidates.extend([
        Path.home() / "miniconda3" / "envs" / name / "bin" / "python",
        Path.home() / "anaconda3" / "envs" / name / "bin" / "python",
    ])
    for cand in candidates:
        if cand.is_file():
            return _abs_no_deref(cand)
    return None


def check_ready() -> List[str]:
    problems: List[str] = []
    root = beautify_root()
    if not root.is_dir():
        problems.append(f"缺少歌声美化代码目录：{root}")
    if not WORKER.is_file():
        problems.append(f"缺少美化 worker：{WORKER}")
    if resolve_env_python("stars") is None:
        problems.append("未找到 stars Python 环境（可在 song-edit/envs/stars 或 MUSIC_PIPELINE_STARS_PYTHON 配置）")
    rmvpe_ckpt = models_root() / "rmvpe.pt"
    if not rmvpe_ckpt.is_file() and not (root / "rmvpe.pt").is_file():
        problems.append(f"缺少 RMVPE 权重：{rmvpe_ckpt}")
    return problems


def _build_worker_env(gpu: Optional[int] = None) -> Dict[str, str]:
    env = dict(os.environ)
    root = beautify_root()
    env["HUAWEI_BEAUTIFY_ROOT"] = str(root)
    env["VOCALSTUDIO_MODELS_ROOT"] = str(models_root())
    py_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root}:{py_path}" if py_path else str(root)

    stars_py = resolve_env_python("stars")
    vad_py = resolve_env_python("fireredvad") or stars_py or resolve_env_python("asr")
    muzic_py = resolve_env_python("muzic")
    if stars_py:
        env["TECHNIQUE_STARS_PYTHON"] = str(stars_py)
        env["MUSIC_PIPELINE_STARS_PYTHON"] = str(stars_py)
    if vad_py:
        env["TECHNIQUE_FIREREDVAD_PYTHON"] = str(vad_py)
        env["MUSIC_PIPELINE_FIREREDVAD_PYTHON"] = str(vad_py)
    if muzic_py:
        env["MUSIC_PIPELINE_MUZIC_PYTHON"] = str(muzic_py)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def _run_worker(argv: Sequence[str], *, gpu: Optional[int] = None, timeout_s: int = DEFAULT_TIMEOUT_S) -> None:
    py = resolve_env_python("stars")
    if py is None:
        raise BeautifyError(
            "未找到 stars 推理环境。请在 song-edit/envs/stars 安装，或通过 MUSIC_PIPELINE_STARS_PYTHON 指定。"
        )
    cmd = [str(py), "-B", str(WORKER), *argv]
    try:
        proc = subprocess.run(
            cmd,
            env=_build_worker_env(gpu=gpu),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise BeautifyError(f"歌声美化子进程超时（>{timeout_s}s）") from exc
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or proc.stdout or "").splitlines()[-16:])
        raise BeautifyError(f"歌声美化子进程退出码 {proc.returncode}：\n{tail}")


# --------------------------------------------------------------------------
# 主进程 DSP：音频规范化、波形包络与前端展示 Mel（与 client.ts::decodeMel 对齐）
# --------------------------------------------------------------------------
def normalize_wav_44k(src: Path, dst: Path) -> Tuple[np.ndarray, int, float]:
    """把任意音频转码为 44.1kHz PCM WAV，返回 (mono_float32, 44100, duration_s)。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        data, sr = sf.read(str(src), dtype="float32", always_2d=False)
        if data.ndim == 2:
            mono = np.mean(data, axis=1, dtype=np.float32)
        else:
            mono = np.asarray(data, dtype=np.float32)
        if sr != SAMPLE_RATE:
            import librosa

            mono = librosa.resample(mono, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
            sr = SAMPLE_RATE
    except Exception:
        import librosa

        mono, sr = librosa.load(str(src), sr=SAMPLE_RATE, mono=True, dtype=np.float32)

    mono = np.ascontiguousarray(mono, dtype=np.float32)
    sf.write(str(dst), mono, SAMPLE_RATE, subtype="PCM_16")
    duration = float(mono.size) / float(SAMPLE_RATE)
    return mono, SAMPLE_RATE, duration


def encode_mel_u8(
    mel_db: np.ndarray,
    *,
    bin_hz: Optional[Sequence[float]] = None,
    fmin_hz: float = MEL_FMIN,
    fmax_hz: float = MEL_FMAX,
    db_min: float = -80.0,
    db_max: float = 0.0,
    regions: Optional[Sequence[Sequence[float]]] = None,
) -> Dict[str, Any]:
    """按前端 client.ts::decodeMel 契约编码行优先 [nMels, cols] uint8 base64。"""
    clipped = np.clip(np.asarray(mel_db, dtype=np.float32), db_min, db_max)
    u8 = np.round((clipped - db_min) / max(1e-6, db_max - db_min) * 255.0).astype(np.uint8)
    payload: Dict[str, Any] = {
        "hopSec": HOP_SEC,
        "nMels": int(u8.shape[0]),
        "cols": int(u8.shape[1]),
        "fminHz": float(fmin_hz),
        "fmaxHz": float(fmax_hz),
        "binHz": [float(x) for x in bin_hz] if bin_hz is not None else [],
        "dbMin": float(db_min),
        "dbMax": float(db_max),
        "encoding": "u8",
        "data": base64.b64encode(u8.tobytes()).decode("ascii"),
    }
    if regions is not None:
        payload["regions"] = [[float(a), float(b)] for a, b in regions]
    return payload


def compute_waveform_and_mel(
    audio: np.ndarray,
    sr: int,
    work_dir: Path,
) -> Tuple[List[float], Dict[str, Any]]:
    """计算全曲波形包络（0..1）与 96-bin dB Mel 频谱并落盘。"""
    import librosa

    work_dir.mkdir(parents=True, exist_ok=True)
    y = np.asarray(audio, dtype=np.float32).reshape(-1)
    if sr != SAMPLE_RATE and y.size > 0:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        sr = SAMPLE_RATE

    if y.size == 0:
        mel_db = np.full((N_MELS, 1), -80.0, dtype=np.float32)
        env = np.zeros(1, dtype=np.float32)
    else:
        spec = librosa.feature.melspectrogram(
            y=y,
            sr=sr,
            n_fft=2048,
            hop_length=HOP_SIZE,
            n_mels=N_MELS,
            fmin=MEL_FMIN,
            fmax=MEL_FMAX,
            power=2.0,
        )
        ref = float(np.max(spec)) if spec.size else 1.0
        mel_db = librosa.power_to_db(spec, ref=max(ref, 1e-12), top_db=80.0).astype(np.float32)
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP_SIZE, center=True)[0]
        peak = float(np.max(rms)) if rms.size else 1.0
        env = np.clip(rms / max(peak, 1e-8), 0.0, 1.0).astype(np.float32)

    bin_hz = librosa.mel_frequencies(n_mels=N_MELS, fmin=MEL_FMIN, fmax=MEL_FMAX)
    mel_payload = encode_mel_u8(mel_db, bin_hz=bin_hz, fmin_hz=MEL_FMIN, fmax_hz=MEL_FMAX)

    np.save(work_dir / "mel.npy", mel_db.astype(np.float16))
    np.save(work_dir / "waveform.npy", env.astype(np.float32))
    (work_dir / "mel_u8.json").write_text(json.dumps(mel_payload), encoding="utf-8")
    return [float(x) for x in env], mel_payload


def write_fixed_mel(
    work_dir: Path,
    fixed_wav: Path,
    regions: Sequence[Sequence[float]],
) -> Optional[Dict[str, Any]]:
    """基于修改后音频重算展示 Mel，写出 mel_fixed_u8.json（携带改动 regions）。"""
    import librosa

    if not fixed_wav.is_file():
        return None
    y, sr = sf.read(str(fixed_wav), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = np.mean(y, axis=1, dtype=np.float32)
    if sr != SAMPLE_RATE and y.size > 0:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        sr = SAMPLE_RATE
    if y.size == 0:
        return None
    spec = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_fft=2048,
        hop_length=HOP_SIZE,
        n_mels=N_MELS,
        fmin=MEL_FMIN,
        fmax=MEL_FMAX,
        power=2.0,
    )
    ref = float(np.max(spec)) if spec.size else 1.0
    mel_db = librosa.power_to_db(spec, ref=max(ref, 1e-12), top_db=80.0).astype(np.float32)
    bin_hz = librosa.mel_frequencies(n_mels=N_MELS, fmin=MEL_FMIN, fmax=MEL_FMAX)
    payload = encode_mel_u8(
        mel_db,
        bin_hz=bin_hz,
        fmin_hz=MEL_FMIN,
        fmax_hz=MEL_FMAX,
        regions=regions,
    )
    np.save(work_dir / "mel_fixed.npy", mel_db.astype(np.float16))
    (work_dir / "mel_fixed_u8.json").write_text(json.dumps(payload), encoding="utf-8")
    return payload


def notes_from_f0(f0: Sequence[float], hop_sec: float = HOP_SEC) -> List[Dict[str, Any]]:
    """纯 CPU 兜底：从 F0 序列按半音稳定性切出音符块。"""
    arr = np.asarray(f0, dtype=np.float64)
    midi = np.full(arr.shape, np.nan, dtype=np.float64)
    mask = np.isfinite(arr) & (arr > 0)
    midi[mask] = 69.0 + 12.0 * np.log2(arr[mask] / 440.0)
    notes: List[Dict[str, Any]] = []
    n = len(arr)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i + 1
        vals = [float(midi[i])]
        med = float(midi[i])
        while j < n:
            if not mask[j]:
                gap = 0
                while j + gap < n and not mask[j + gap] and gap < 4:
                    gap += 1
                if j + gap < n and mask[j + gap] and abs(float(midi[j + gap]) - med) <= 0.65:
                    j += gap
                    continue
                break
            if abs(float(midi[j]) - med) > 0.75:
                break
            vals.append(float(midi[j]))
            med = float(np.median(vals))
            j += 1
        a, b = i * hop_sec, j * hop_sec
        if b - a >= 0.08:
            notes.append({"start": round(a, 4), "end": round(b, 4), "midi": int(round(float(np.median(vals))))})
        i = j
    return notes


# --------------------------------------------------------------------------
# 子进程推理调用
# --------------------------------------------------------------------------
def extract_f0_and_notes(
    vocals_wav: Path,
    work_dir: Path,
    *,
    gpu: Optional[int] = None,
) -> Dict[str, Any]:
    """提取 F0 与音符块，返回 {f0: list[float], hop_sec: float, notes: list[dict]}。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as tf:
        out_json = Path(tf.name)
    try:
        _run_worker(
            ["extract", "--wav", str(vocals_wav), "--work-dir", str(work_dir), "--out-json", str(out_json)],
            gpu=gpu,
        )
        res = json.loads(out_json.read_text(encoding="utf-8"))
        f0 = np.load(Path(res["f0_path"]), allow_pickle=False).astype(float).tolist()
        return {
            "f0": f0,
            "hop_sec": float(res.get("hop_sec", HOP_SEC)),
            "notes": res.get("notes") or [],
            "duration": float(res.get("duration") or 0.0),
        }
    finally:
        out_json.unlink(missing_ok=True)


def detect_issues(
    vocals_wav: Path,
    work_dir: Path,
    sentences: Sequence[Dict[str, Any]],
    *,
    bpm: Optional[float] = None,
    detect_mode: str = "algorithm",
    gpu: Optional[int] = None,
) -> Tuple[List[Dict[str, Any]], float]:
    """检测四类歌声问题，返回 (issues, bpm_used)。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as sf_tmp:
        sent_json = Path(sf_tmp.name)
    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as of_tmp:
        out_json = Path(of_tmp.name)
    try:
        sent_json.write_text(json.dumps(list(sentences), ensure_ascii=False), encoding="utf-8")
        argv = [
            "detect",
            "--wav", str(vocals_wav),
            "--work-dir", str(work_dir),
            "--sentences-json", str(sent_json),
            "--out-json", str(out_json),
            "--detect-mode", str(detect_mode or "algorithm"),
        ]
        if bpm is not None:
            argv += ["--bpm", str(float(bpm))]
        _run_worker(argv, gpu=gpu)
        res = json.loads(out_json.read_text(encoding="utf-8"))
        return list(res.get("issues") or []), float(res.get("bpm") or bpm or 120.0)
    finally:
        sent_json.unlink(missing_ok=True)
        out_json.unlink(missing_ok=True)


def apply_beautify_fix(
    vocals_wav: Path,
    work_dir: Path,
    issues: Sequence[Dict[str, Any]],
    sentences: Sequence[Dict[str, Any]],
    *,
    gpu: Optional[int] = None,
) -> Dict[str, Any]:
    """执行选中问题的歌声美化修复，返回 {audio_fixed: Path, f0_fixed: Path, regions, sentences_fixed}。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as if_tmp:
        iss_json = Path(if_tmp.name)
    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as sf_tmp:
        sent_json = Path(sf_tmp.name)
    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as of_tmp:
        out_json = Path(of_tmp.name)
    try:
        iss_json.write_text(json.dumps(list(issues), ensure_ascii=False), encoding="utf-8")
        sent_json.write_text(json.dumps(list(sentences), ensure_ascii=False), encoding="utf-8")
        _run_worker(
            [
                "fix",
                "--wav", str(vocals_wav),
                "--work-dir", str(work_dir),
                "--issues-json", str(iss_json),
                "--sentences-json", str(sent_json),
                "--out-json", str(out_json),
            ],
            gpu=gpu,
        )
        res = json.loads(out_json.read_text(encoding="utf-8"))
        return {
            "audio_fixed": Path(res["audio_fixed"]),
            "f0_fixed": Path(res["f0_fixed"]),
            "regions": res.get("regions") or [],
            "sentences_fixed": res.get("sentences_fixed"),
        }
    finally:
        iss_json.unlink(missing_ok=True)
        sent_json.unlink(missing_ok=True)
        out_json.unlink(missing_ok=True)


TECHNIQUE_LABELS: Dict[Tuple[str, str], str] = {
    ("vibrato", "add"): "添加颤音",
    ("vibrato", "reduce"): "减弱颤音",
    ("glissando", "up"): "上滑起音",
    ("glissando", "down"): "下滑收尾",
    ("glissando", "smooth"): "柔化滑音",
    ("pitch_stabilize", "stabilize"): "音准稳定",
    ("onset", "soft"): "柔和起音",
    ("onset", "punch"): "强化起音",
    ("breath", "reduce"): "压低气口",
    ("breath", "boost"): "增强气声",
    ("sibilance", "deess"): "齿音柔化",
}

TECHNIQUE_DEFAULT_MODES: Dict[str, str] = {
    "vibrato": "add",
    "glissando": "up",
    "pitch_stabilize": "stabilize",
    "onset": "soft",
    "breath": "reduce",
    "sibilance": "deess",
}


def technique_label(technique: str, mode: Optional[str] = None) -> str:
    t = str(technique or "").strip().lower()
    m = str(mode or TECHNIQUE_DEFAULT_MODES.get(t, "")).strip().lower()
    return TECHNIQUE_LABELS.get((t, m), f"{t}/{m}" if m else t)


def apply_region_technique(
    vocals_wav: Path,
    work_dir: Path,
    *,
    start: float,
    end: float,
    technique: str,
    mode: Optional[str] = None,
    strength: float = 0.65,
    rate_hz: float = 5.4,
    semitones: float = 1.8,
    f0_path: Optional[Path] = None,
    gpu: Optional[int] = None,
) -> Dict[str, Any]:
    """对人声指定区间 [start, end] 施加歌唱技巧处理，返回 {audio_fixed, f0_fixed, regions, ...}。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    tech = str(technique or "").strip().lower()
    if tech not in TECHNIQUE_DEFAULT_MODES:
        raise BeautifyError(f"不支持的歌唱技巧：{technique!r}")
    resolved_mode = str(mode or TECHNIQUE_DEFAULT_MODES[tech]).strip().lower()
    if (tech, resolved_mode) not in TECHNIQUE_LABELS:
        raise BeautifyError(f"技巧 {tech} 不支持模式 {resolved_mode!r}")

    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as of_tmp:
        out_json = Path(of_tmp.name)
    try:
        argv = [
            "technique",
            "--wav", str(vocals_wav),
            "--work-dir", str(work_dir),
            "--start", str(float(start)),
            "--end", str(float(end)),
            "--technique", tech,
            "--mode", resolved_mode,
            "--strength", str(float(strength)),
            "--rate-hz", str(float(rate_hz)),
            "--semitones", str(float(semitones)),
            "--out-json", str(out_json),
        ]
        if f0_path is not None and f0_path.is_file():
            argv += ["--f0-path", str(f0_path)]
        _run_worker(argv, gpu=gpu)
        res = json.loads(out_json.read_text(encoding="utf-8"))
        return {
            "audio_fixed": Path(res["audio_fixed"]),
            "f0_fixed": Path(res["f0_fixed"]),
            "regions": res.get("regions") or [[round(float(start), 4), round(float(end), 4)]],
            "technique": tech,
            "mode": resolved_mode,
            "strength": float(res.get("strength", strength)),
        }
    finally:
        out_json.unlink(missing_ok=True)


HIFIGAN_RECOMMENDED_MAX_SHIFT = 4.0


def apply_region_melody(
    vocals_wav: Path,
    work_dir: Path,
    *,
    start: float,
    end: float,
    mode: str,
    transpose: float = 0.0,
    note_targets: Optional[Sequence[Any]] = None,
    f0_path: Optional[Path] = None,
    out_wav: Optional[Path] = None,
    dry_run: bool = False,
    gpu: Optional[int] = None,
) -> Dict[str, Any]:
    """用美化项目的 NSF-HiFiGAN 对 [start, end] 快速改旋律（±4 半音内优先推荐）。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    m = str(mode or "").strip().lower()
    if m not in ("transpose", "invert", "retrograde", "notes"):
        raise BeautifyError(f"不支持的改旋律模式：{mode!r}")

    with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as of_tmp:
        out_json = Path(of_tmp.name)
    notes_json: Optional[Path] = None
    try:
        argv = [
            "melody",
            "--wav", str(vocals_wav),
            "--work-dir", str(work_dir),
            "--start", str(float(start)),
            "--end", str(float(end)),
            "--mode", m,
            "--transpose", str(float(transpose)),
            "--out-json", str(out_json),
        ]
        if note_targets is not None:
            with tempfile.NamedTemporaryFile(suffix=".json", dir=work_dir, delete=False) as nf_tmp:
                notes_json = Path(nf_tmp.name)
            notes_json.write_text(json.dumps(list(note_targets), ensure_ascii=False), encoding="utf-8")
            argv += ["--notes-json", str(notes_json)]
        if f0_path is not None and f0_path.is_file():
            argv += ["--f0-path", str(f0_path)]
        if out_wav is not None:
            argv += ["--out-wav", str(out_wav)]
        if dry_run:
            argv.append("--dry-run")
        _run_worker(argv, gpu=gpu)
        res = json.loads(out_json.read_text(encoding="utf-8"))
        out: Dict[str, Any] = {
            "mode": m,
            "regions": res.get("regions") or [[round(float(start), 4), round(float(end), 4)]],
            "stats": res.get("stats") or {},
            "dry_run": bool(res.get("dry_run", dry_run)),
        }
        if not dry_run:
            out["audio_fixed"] = Path(res["audio_fixed"])
            out["f0_fixed"] = Path(res["f0_fixed"])
        return out
    finally:
        out_json.unlink(missing_ok=True)
        if notes_json is not None:
            notes_json.unlink(missing_ok=True)


_WSOLA_MOD: Any = None


def _load_wsola_core() -> Any:
    global _WSOLA_MOD
    if _WSOLA_MOD is not None:
        return _WSOLA_MOD
    import importlib.util

    core_path = beautify_root() / "rhythm_wsola_core.py"
    if not core_path.is_file():
        raise BeautifyError(f"缺少 WSOLA 核心模块：{core_path}")
    spec = importlib.util.spec_from_file_location("_song_edit_wsola_core", core_path)
    if spec is None or spec.loader is None:
        raise BeautifyError(f"无法加载 WSOLA 核心模块：{core_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _WSOLA_MOD = mod
    return mod


def _dedup_bounds(src: Sequence[float], dst: Sequence[float]) -> Tuple[List[float], List[float]]:
    out_s: List[float] = []
    out_d: List[float] = []
    for s, d in zip(src, dst):
        sf_v, df_v = float(s), float(d)
        if out_s and (sf_v <= out_s[-1] + 1e-5 or df_v <= out_d[-1] + 1e-5):
            continue
        out_s.append(sf_v)
        out_d.append(df_v)
    return out_s, out_d


def _wsola_warp_slice(
    audio: np.ndarray,
    sr: int,
    *,
    w0: float,
    w1: float,
    src_local: Sequence[float],
    dst_local: Sequence[float],
    wsola_mod: Any,
) -> np.ndarray:
    """仅对 [w0, w1] 局部切片跑相位同步 WSOLA，区外逐样本原样保留，接缝平滑交叉淡入淡出。"""
    was_mono = audio.ndim == 1
    work = audio[:, None] if was_mono else audio
    n_total = work.shape[0]
    i0 = max(0, min(n_total, int(round(w0 * sr))))
    i1 = max(i0, min(n_total, int(round(w1 * sr))))
    mid = work[i0:i1]
    if mid.shape[0] < 64:
        return audio.copy()

    src_b, dst_b = _dedup_bounds(src_local, dst_local)
    if len(src_b) < 2:
        return audio.copy()

    warped = wsola_mod.render_rhythm_quantized_audio_array_whole_utterance(
        mid,
        sr,
        src_b,
        dst_b,
        wsola_frame_length=int(0.04 * sr),
        wsola_hop=int(0.02 * sr),
        wsola_search_radius=int(0.005 * sr),
    )
    if warped.ndim == 1:
        warped = warped[:, None]

    # 在切片首尾做极短（6ms）线性贴合，消除接缝处微弱直流/相位台阶
    fade = min(int(0.006 * sr), mid.shape[0] // 4, warped.shape[0] // 4)
    if fade >= 8:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        warped[:fade] = mid[:fade] * (1.0 - ramp) + warped[:fade] * ramp
        warped[-fade:] = warped[-fade:] * (1.0 - ramp) + mid[-fade:] * ramp

    out = np.concatenate([work[:i0], warped, work[i1:]], axis=0).astype(np.float32)
    out = np.clip(out, -1.0, 1.0)
    return out[:, 0] if was_mono else out


def _align_length(arr: np.ndarray, target_len: int) -> np.ndarray:
    cur = arr.shape[0]
    if cur == target_len:
        return arr
    if cur > target_len:
        return arr[:target_len]
    pad_n = target_len - cur
    if arr.ndim == 1:
        return np.pad(arr, (0, pad_n), mode="constant")
    return np.pad(arr, ((0, pad_n), (0, 0)), mode="constant")


def apply_wsola_stretch(
    vocals_wav: Path,
    work_dir: Path,
    *,
    start: float,
    end: float,
    delta_sec: float,
    accompaniment_wav: Optional[Path] = None,
    sync_accompaniment: bool = True,
    protect_consonant: bool = True,
    f0_path: Optional[Path] = None,
    sentences: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """使用纯 CPU 相位同步 WSOLA 对选定字/片段进行无变调时间伸缩，并可选同步伸缩伴奏。

    返回 {audio_fixed, accompaniment_fixed, f0_fixed, regions, sentences_fixed, duration, delta_sec}。
    """
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    wsola = _load_wsola_core()

    voc_data, sr = sf.read(str(vocals_wav), dtype="float32", always_2d=False)
    sr = int(sr)
    if voc_data.size == 0:
        raise BeautifyError("人声音频为空，无法执行 WSOLA 伸缩")
    duration = float(voc_data.shape[0]) / float(sr)

    a = max(0.0, float(start))
    b = min(duration, float(end))
    orig_dur = b - a
    if orig_dur < 0.05:
        raise BeautifyError(f"选区过短（{orig_dur:.3f}s），至少需要 0.05 秒")

    delta = float(delta_sec)
    if abs(delta) < 0.02:
        raise BeautifyError("伸缩时长变化量过小（至少 ±0.02 秒）")
    new_dur = orig_dur + delta
    min_dur = max(0.05, orig_dur * 0.25)
    max_dur = orig_dur * 5.0
    if new_dur < min_dur or new_dur > max_dur:
        raise BeautifyError(
            f"目标时长 {new_dur:.2f}s 超出允许范围 [{min_dur:.2f}s, {max_dur:.2f}s]（0.25x–5.0x）"
        )

    pad = 0.08
    w0 = max(0.0, a - pad)
    w1 = min(duration, b + pad)
    a_loc = a - w0
    b_loc = b - w0
    end_loc = w1 - w0

    # 人声伸缩：对单字拉长时保护字头 ~35ms 辅音原速，把延音分配给后面的元音稳定段
    if protect_consonant and orig_dur <= 1.2 and delta > 0.0:
        head = min(0.035, orig_dur * 0.22)
        voc_src = [0.0, a_loc, a_loc + head, b_loc, end_loc]
        voc_dst = [0.0, a_loc, a_loc + head, b_loc + delta, end_loc + delta]
    else:
        voc_src = [0.0, a_loc, b_loc, end_loc]
        voc_dst = [0.0, a_loc, b_loc + delta, end_loc + delta]

    stretched_voc = _wsola_warp_slice(
        voc_data, sr, w0=w0, w1=w1, src_local=voc_src, dst_local=voc_dst, wsola_mod=wsola
    )
    target_samples = stretched_voc.shape[0]
    new_total_dur = float(target_samples) / float(sr)

    out_voc = work_dir / ".vocals_stretch_tmp.wav"
    sf.write(str(out_voc), stretched_voc, sr, subtype="PCM_16")

    # 伴奏同步立体声相位一致 WSOLA
    out_acc: Optional[Path] = None
    if sync_accompaniment and accompaniment_wav is not None and Path(accompaniment_wav).is_file():
        acc_data, acc_sr = sf.read(str(accompaniment_wav), dtype="float32", always_2d=True)
        if int(acc_sr) != sr:
            import librosa

            resampled = [
                librosa.resample(acc_data[:, ch], orig_sr=int(acc_sr), target_sr=sr).astype(np.float32)
                for ch in range(acc_data.shape[1])
            ]
            acc_data = np.stack(resampled, axis=1)
        acc_data = _align_length(acc_data, voc_data.shape[0])
        acc_src = [0.0, a_loc, b_loc, end_loc]
        acc_dst = [0.0, a_loc, b_loc + delta, end_loc + delta]
        stretched_acc = _wsola_warp_slice(
            acc_data, sr, w0=w0, w1=w1, src_local=acc_src, dst_local=acc_dst, wsola_mod=wsola
        )
        stretched_acc = _align_length(stretched_acc, target_samples)
        out_acc = work_dir / ".accompaniment_stretch_tmp.wav"
        sf.write(str(out_acc), stretched_acc, sr, subtype="PCM_16")

    # 全局分段线性时间映射：同步平移后续歌词与 F0
    g_src, g_dst = _dedup_bounds([0.0, a, b, duration], [0.0, a, b + delta, duration + delta])

    sentences_fixed: Optional[List[Dict[str, Any]]] = None
    if sentences:
        sentences_fixed = []
        for s in sentences:
            ns = dict(s)
            ns["start"] = round(float(wsola.map_time_between_bounds(float(s.get("start", 0.0)), g_src, g_dst)), 4)
            ns["end"] = round(float(wsola.map_time_between_bounds(float(s.get("end", 0.0)), g_src, g_dst)), 4)
            new_words = []
            for w in s.get("words") or []:
                nw = dict(w)
                nw["start"] = round(float(wsola.map_time_between_bounds(float(w.get("start", 0.0)), g_src, g_dst)), 4)
                nw["end"] = round(float(wsola.map_time_between_bounds(float(w.get("end", 0.0)), g_src, g_dst)), 4)
                new_words.append(nw)
            ns["words"] = new_words
            sentences_fixed.append(ns)

    out_f0 = work_dir / "f0_fixed.npy"
    f0_src_path: Optional[Path] = None
    for cand in (f0_path, work_dir / "f0_fixed.npy", work_dir / "f0_orig.npy"):
        if cand is not None and Path(cand).is_file():
            f0_src_path = Path(cand)
            break
    if f0_src_path is not None:
        f0_orig = np.load(f0_src_path, allow_pickle=False).astype(np.float32).reshape(-1)
        if f0_orig.size > 0:
            new_n_frames = max(1, int(round(new_total_dur / HOP_SEC)))
            t_grid = np.arange(new_n_frames, dtype=np.float64) * HOP_SEC
            t_src = np.interp(t_grid, g_dst, g_src)
            idx_src = np.clip(np.round(t_src / HOP_SEC).astype(int), 0, f0_orig.size - 1)
            np.save(out_f0, f0_orig[idx_src].astype(np.float32))

    return {
        "audio_fixed": out_voc,
        "accompaniment_fixed": out_acc,
        "f0_fixed": out_f0 if out_f0.is_file() else None,
        "regions": [[round(a, 4), round(b + delta, 4)]],
        "sentences_fixed": sentences_fixed,
        "duration": round(new_total_dur, 4),
        "delta_sec": round(delta, 4),
    }
