"""SoulX-Singer 的后端封装：跑 preprocess 和 SVS 推理。

和 yingmusic.py 同一套模式——上游代码通过子进程调用，不 import torch。
上游入口：
    preprocess: python -m preprocess.pipeline
    SVS:        python -m cli.inference
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from ..audio import DEFAULT_SR, Clip, load

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[3]
LIB_DIR = REPO / "libs" / "SoulX-Singer"
ENV_PYTHON = REPO / "envs" / "soulx" / ".venv" / "bin" / "python"

MODEL_PATH = LIB_DIR / "pretrained_models" / "SoulX-Singer" / "model.pt"
CONFIG_PATH = LIB_DIR / "soulxsinger" / "config" / "soulxsinger.yaml"
PHONESET_PATH = LIB_DIR / "soulxsinger" / "utils" / "phoneme" / "phone_set.json"

DEFAULT_TIMEOUT_S = 900


class SvsError(RuntimeError):
    """SVS 调用失败。message 带上游的 stderr 尾巴。"""


@dataclass
class PreprocessResult:
    metadata: Path
    vocals: Path
    elapsed_s: float


@dataclass
class SvsResult:
    audio: Clip
    path: Path
    elapsed_s: float


# --------------------------------------------------------------------------
def check_ready() -> list[str]:
    problems = []
    if not ENV_PYTHON.exists():
        problems.append(f"缺少环境：{ENV_PYTHON}（运行 envs/install.sh soulx）")
    if not LIB_DIR.is_dir():
        problems.append(f"缺少上游代码：{LIB_DIR}")
    if not MODEL_PATH.is_file():
        problems.append(f"缺少权重：{MODEL_PATH}（运行 scripts/models.py status）")
    for p in (CONFIG_PATH, PHONESET_PATH):
        if not p.is_file():
            problems.append(f"缺少配置文件：{p}")
    return problems


def _env(gpu: int | None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(LIB_DIR)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def _run(cmd: list[str], gpu: int | None, timeout_s: float, what: str) -> subprocess.CompletedProcess:
    log.debug("%s: %s", what, " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd, cwd=str(LIB_DIR), env=_env(gpu),
            capture_output=True, text=True, timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise SvsError(f"{what} 超时（>{timeout_s}s）。stderr 尾部：\n{(exc.stderr or '')[-1500:]}") from exc
    if proc.returncode != 0:
        raise SvsError(
            f"{what} 失败，退出码 {proc.returncode}\n--- stderr ---\n"
            f"{(proc.stderr or proc.stdout or '')[-2500:]}"
        )
    return proc


# --------------------------------------------------------------------------
def preprocess(
    audio_path: str | Path,
    save_dir: str | Path,
    *,
    gpu: int | None = None,
    language: str = "Mandarin",
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> PreprocessResult:
    """音频 → metadata.json（ASR + 音符 + f0 + 音素）。"""
    problems = check_ready()
    if problems:
        raise SvsError("SVS 环境未就绪：\n  " + "\n  ".join(problems))

    audio_path, save_dir = Path(audio_path), Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [
        str(ENV_PYTHON), "-m", "preprocess.pipeline",
        "--audio_path", str(audio_path.resolve()),
        "--save_dir", str(save_dir.resolve()),
        "--language", language,
        "--device", "cuda:0",
        "--vocal_sep", "False",          # 输入已经是纯人声
        "--max_merge_duration", "65000",
        "--midi_transcribe", "True",
    ]
    _run(cmd, gpu, timeout_s, "preprocess")
    meta = save_dir / "metadata.json"
    if not meta.is_file():
        raise SvsError(f"preprocess 没有产出 {meta}")
    return PreprocessResult(
        metadata=meta,
        vocals=save_dir / "vocal.wav",
        elapsed_s=round(time.time() - t0, 2),
    )


def synthesize(
    target_metadata: str | Path,
    prompt_wav: str | Path,
    prompt_metadata: str | Path,
    save_dir: str | Path,
    *,
    gpu: int | None = None,
    control: str = "score",
    fp16: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> SvsResult:
    """按谱合成。`control=score` 用 MIDI 音符，`melody` 用 F0 轮廓。"""
    problems = check_ready()
    if problems:
        raise SvsError("SVS 环境未就绪：\n  " + "\n  ".join(problems))

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    cmd = [
        str(ENV_PYTHON), "-m", "cli.inference",
        "--device", "cuda:0",
        "--model_path", str(MODEL_PATH.relative_to(LIB_DIR)),
        "--config", str(CONFIG_PATH.relative_to(LIB_DIR)),
        "--prompt_wav_path", str(Path(prompt_wav).resolve()),
        "--prompt_metadata_path", str(Path(prompt_metadata).resolve()),
        "--target_metadata_path", str(Path(target_metadata).resolve()),
        "--phoneset_path", str(PHONESET_PATH.relative_to(LIB_DIR)),
        "--save_dir", str(save_dir.resolve()),
        "--pitch_shift", "0",             # 不用 auto_shift：会抵消我们写进去的音高
        "--control", control,
    ]
    if fp16:
        cmd.append("--fp16")
    _run(cmd, gpu, timeout_s, "SVS inference")

    out = save_dir / "generated.wav"
    if not out.is_file():
        raise SvsError(f"SVS 没有产出 {out}")
    audio = load(out)
    if audio.sr != DEFAULT_SR:
        log.debug("SVS 输出 %dHz，拼接时再重采样", audio.sr)
    return SvsResult(audio=audio, path=out, elapsed_s=round(time.time() - t0, 2))
