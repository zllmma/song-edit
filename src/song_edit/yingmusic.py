"""YingMusic-Singer-Plus 的调用层。

只做一件事：把「一段人声 + 原词 + 新词」变成「重新唱过的一段人声」。
内部通过子进程调用 `envs/yingmusic` 里的解释器，不 import torch，
也不把上游代码拉进主进程（上游有 `src/`、`modules/` 这类会撞名的顶层包）。

上游入口：libs/YingMusic-Singer-Plus/inference_mp.py（JSONL 批量模式）。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from .audio import DEFAULT_SR, Clip, load

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
LIB_DIR = REPO / "libs" / "YingMusic-Singer-Plus"
ENV_PYTHON = REPO / "envs" / "yingmusic" / ".venv" / "bin" / "python"
CKPT_DIR = REPO / "pretrained" / "YingMusic-Singer-Plus"

DEFAULT_TIMEOUT_S = 900


class SynthError(RuntimeError):
    """生成失败。message 里带上上游的 stderr 尾巴，方便定位。"""


def validate_text_pair(ref_text: str, gen_text: str, label: str = "edit") -> None:
    """原词/新词的基本校验：非空、句子数一致。

    上游要求句子数与音频里的乐句对应，数量不一致会导致对齐错乱，
    所以在切片之前就该拦住。
    """
    if not ref_text.strip():
        raise ValueError(f"{label}: ref_text 不能为空")
    if not gen_text.strip():
        raise ValueError(f"{label}: gen_text 不能为空")
    n_ref = ref_text.count("|") + 1
    n_gen = gen_text.count("|") + 1
    if n_ref != n_gen:
        raise ValueError(f"{label}: 原词 {n_ref} 句，新词 {n_gen} 句，句子数必须一致")


# --------------------------------------------------------------------------
@dataclass
class SynthRequest:
    """一次「改词重唱」请求。

    vocals_path 既当音色参考也当旋律参考（sing-edit 模式），
    所以它应该是**只包含要改的那几句**的人声片段。
    """

    id: str
    vocals_path: Path
    ref_text: str          # 原词，句子之间用 |
    gen_text: str          # 新词，句子之间用 |
    seed: int = 42
    nfe_step: int = 32
    cfg_strength: float = 3.0
    t_shift: float = 0.5
    sil_len_to_end: float = 0.0

    def __post_init__(self) -> None:
        self.vocals_path = Path(self.vocals_path)
        validate_text_pair(self.ref_text, self.gen_text, self.id)

    def to_jsonl(self) -> dict:
        return {
            "id": self.id,
            "melody_ref_path": str(self.vocals_path.resolve()),
            "timbre_ref_path": str(self.vocals_path.resolve()),
            "timbre_ref_text": self.ref_text,
            "gen_text": self.gen_text,
        }


@dataclass
class SynthResult:
    request: SynthRequest
    audio: Clip
    path: Path
    elapsed_s: float
    command: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
def check_ready() -> list[str]:
    """检查环境和权重是否就位，返回问题列表（空 = 可用）。"""
    problems = []
    if not ENV_PYTHON.exists():
        problems.append(f"缺少环境：{ENV_PYTHON}（运行 envs/install.sh yingmusic）")
    if not LIB_DIR.is_dir():
        problems.append(f"缺少上游代码：{LIB_DIR}")
    if not CKPT_DIR.is_dir():
        problems.append(f"缺少权重：{CKPT_DIR}（运行 scripts/models.py plan 看怎么下）")
    elif not (CKPT_DIR / "model.safetensors").exists():
        problems.append(f"权重不完整：{CKPT_DIR}/model.safetensors 不存在")
    return problems


def _build_env(gpu: int | None) -> dict[str, str]:
    env = dict(os.environ)
    # 上游靠 cwd 和 PYTHONPATH 找 src.YingMusicSinger，必须两个都设
    env["PYTHONPATH"] = str(LIB_DIR)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    # 别把上游下载的权重写进仓库
    env.setdefault("HF_HOME", str(Path.home() / ".cache/song-edit/huggingface"))
    return env


def build_command(
    input_jsonl: Path,
    output_dir: Path,
    *,
    overwrite: bool = True,
    verbose: bool = False,
) -> list[str]:
    cmd = [
        str(ENV_PYTHON),
        "inference_mp.py",
        "--input_type", "jsonl",
        "--input_path", str(input_jsonl),
        "--output_dir", str(output_dir),
        "--ckpt_path", str(CKPT_DIR),
        "--num_gpus", "1",
    ]
    if overwrite:
        cmd.append("--overwrite")
    if verbose:
        cmd.append("--verbose")
    return cmd


# --------------------------------------------------------------------------
def synthesize(
    request: SynthRequest,
    workdir: str | Path,
    *,
    gpu: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> SynthResult:
    """单条生成。等价于只放一条的批量调用。"""
    return synthesize_batch([request], workdir, gpu=gpu, timeout_s=timeout_s)[0]


def synthesize_batch(
    requests: list[SynthRequest],
    workdir: str | Path,
    *,
    gpu: int | None = None,
    overwrite: bool = True,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    verbose: bool = False,
) -> list[SynthResult]:
    """批量生成。一次进程加载模型，比逐条起进程省很多时间。"""
    if not requests:
        return []

    problems = check_ready()
    if problems:
        raise SynthError("环境未就绪：\n  " + "\n  ".join(problems))

    for req in requests:
        if not req.vocals_path.exists():
            raise SynthError(f"{req.id}: 输入音频不存在 {req.vocals_path}")

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out_dir = workdir / "gen"
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = workdir / "input.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for req in requests:
            f.write(json.dumps(req.to_jsonl(), ensure_ascii=False) + "\n")

    cmd = build_command(jsonl_path, out_dir, overwrite=overwrite, verbose=verbose)
    log.info("调用 YingMusic：%d 条，GPU=%s", len(requests), gpu if gpu is not None else "默认")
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
        raise SynthError(
            f"推理超时（>{timeout_s}s）。命令：{' '.join(cmd)}\n"
            f"stderr 尾部：{(exc.stderr or '')[-1500:]}"
        ) from exc
    elapsed = time.time() - t0

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-2000:]
        raise SynthError(
            f"YingMusic 退出码 {proc.returncode}\n"
            f"命令：{' '.join(cmd)}\n--- stderr ---\n{tail}"
        )

    # 上游是「逐条 try/except，失败只打印不中断」，所以要按产物核对
    results, missing = [], []
    for req in requests:
        path = out_dir / f"{req.id}.wav"
        if not path.exists():
            missing.append(req.id)
            continue
        audio = load(path)
        if audio.sr != DEFAULT_SR:
            log.warning("%s: 输出采样率 %d 与预期 %d 不同", req.id, audio.sr, DEFAULT_SR)
        results.append(
            SynthResult(
                request=req,
                audio=audio,
                path=path,
                elapsed_s=round(elapsed, 2),
                command=cmd,
            )
        )

    if missing:
        tail = (proc.stderr or "")[-1500:]
        raise SynthError(
            f"以下条目没有产出音频：{', '.join(missing)}\n"
            f"模型日志尾部：\n{tail}"
        )

    log.info(
        "完成 %d 条，耗时 %.1fs（%.1fs/条），输出在 %s",
        len(results), elapsed, elapsed / len(results), out_dir,
    )
    return results
