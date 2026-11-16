"""音轨分离的调用层：把一首混音拆成人声 + 伴奏。

和 yingmusic.py 同一套思路——上游代码不进主进程，用 envs/<env> 的子进程跑。
上游 `infer_api.py` 没有独立的分离入口，所以真正干活的是 `workers/separate.py`。

后端：
    目前只接 YingMusic 自带的 MelBandRoformer（权重在
    pretrained/YingMusic-Singer-Plus/ckpts/）。SoulX 的
    mel-band-roformer-karaoke 是备选，质量可能更适合卡拉 OK 场景，但还没接。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
LIB_DIR = REPO / "libs" / "YingMusic-Singer-Plus"
ENV_PYTHON = REPO / "envs" / "yingmusic" / ".venv" / "bin" / "python"
WORKER = REPO / "workers" / "separate.py"

CKPT_ROOT = REPO / "pretrained" / "YingMusic-Singer-Plus" / "ckpts"
ROFORMER_CONFIG = CKPT_ROOT / "config_vocals_mel_band_roformer_kj.yaml"
ROFORMER_CKPT = CKPT_ROOT / "MelBandRoformer.ckpt"

DEFAULT_TIMEOUT_S = 1800


class SeparateError(RuntimeError):
    """分离失败。message 带上 worker 的 stderr 尾巴。"""


@dataclass
class SeparateResult:
    vocals: Path
    accompaniment: Path
    sr: int
    channels: int
    duration_s: float
    gain_applied: float
    elapsed_s: float
    receipt: dict = field(default_factory=dict)
    command: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
def check_ready() -> list[str]:
    """检查 env / worker / 权重，返回问题列表（空 = 可用）。"""
    problems = []
    if not ENV_PYTHON.exists():
        problems.append(f"缺少环境：{ENV_PYTHON}（运行 envs/install.sh yingmusic）")
    if not WORKER.is_file():
        problems.append(f"缺少 worker：{WORKER}")
    if not LIB_DIR.is_dir():
        problems.append(f"缺少上游代码：{LIB_DIR}")
    for p in (ROFORMER_CONFIG, ROFORMER_CKPT):
        if not p.is_file():
            problems.append(f"缺少分离器权重：{p}（运行 scripts/models.py status）")
    return problems


def _build_env(gpu: int | None) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(LIB_DIR)      # 上游靠 `from src.third_party...` 导入
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("HF_HOME", str(Path.home() / ".cache/song-edit/huggingface"))
    return env


def build_command(
    input_path: Path,
    out_dir: Path,
    *,
    device: str = "cuda",
    subtype: str = "PCM_24",
) -> list[str]:
    return [
        str(ENV_PYTHON),
        str(WORKER),
        "--input", str(Path(input_path).resolve()),
        "--out-dir", str(Path(out_dir).resolve()),
        "--config", str(ROFORMER_CONFIG),
        "--checkpoint", str(ROFORMER_CKPT),
        "--device", device,
        "--subtype", subtype,
    ]


# --------------------------------------------------------------------------
def separate_tracks(
    input_path: str | Path,
    out_dir: str | Path,
    *,
    gpu: int | None = None,
    device: str = "cuda",
    subtype: str = "PCM_24",
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> SeparateResult:
    """把 `input_path` 拆成 `<out_dir>/vocals.wav` 和 `<out_dir>/accompaniment.wav`。

    Args:
        gpu: 绑定物理 GPU 编号；None 表示用默认可见设备。
        device: 传给 worker 的 torch device（"cuda" / "cpu" / "auto"）。
        subtype: 输出 wav 的位深；PCM_24 够用，FLOAT 可无损但体积翻倍。
    """
    input_path = Path(input_path)
    out_dir = Path(out_dir)
    if not input_path.is_file():
        raise SeparateError(f"输入不存在：{input_path}")

    problems = check_ready()
    if problems:
        raise SeparateError("分离环境未就绪：\n  " + "\n  ".join(problems))

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_command(input_path, out_dir, device=device, subtype=subtype)

    log.info("分离 %s → %s（GPU=%s）", input_path.name, out_dir,
             gpu if gpu is not None else "默认")
    log.debug("命令：%s", " ".join(cmd))

    t0 = time.time()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(LIB_DIR),
            env=_build_env(gpu),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        raise SeparateError(
            f"分离超时（>{timeout_s}s）。stderr 尾部：\n{(exc.stderr or '')[-1500:]}"
        ) from exc

    if proc.returncode != 0:
        raise SeparateError(
            f"分离失败，退出码 {proc.returncode}\n--- stderr ---\n"
            f"{(proc.stderr or proc.stdout or '')[-2500:]}"
        )

    receipt = _parse_receipt(proc.stdout)
    vocals = out_dir / "vocals.wav"
    accomp = out_dir / "accompaniment.wav"
    for p in (vocals, accomp):
        if not p.is_file() or p.stat().st_size == 0:
            raise SeparateError(f"worker 未产出 {p}\nstderr：{(proc.stderr or '')[-1500:]}")

    log.info("完成，耗时 %.1fs（worker 自报 %.1fs）", time.time() - t0,
             receipt.get("elapsed_s", -1))

    return SeparateResult(
        vocals=vocals,
        accompaniment=accomp,
        sr=int(receipt.get("out_sr", 0)),
        channels=int(receipt.get("channels", 0)),
        duration_s=float(receipt.get("duration_s", 0.0)),
        gain_applied=float(receipt.get("gain_applied", 1.0)),
        elapsed_s=float(receipt.get("elapsed_s", round(time.time() - t0, 2))),
        receipt=receipt,
        command=cmd,
    )


def _parse_receipt(stdout: str) -> dict:
    """worker 约定：stdout 最后一行是 JSON；前面任何噪音都忽略。"""
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise SeparateError(f"worker 没有输出可解析的收据。stdout 尾部：\n{(stdout or '')[-1500:]}")
