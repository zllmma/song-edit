"""端到端伴奏编辑调度层（主包 torch-free）。

核心路线：
  - 拍点/强拍：Beat This! (DBN) via envs/beat -> beat_grid.json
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

BEAT_WORKER = REPO / "workers" / "arrange_beats.py"
BEAT_CKPT = REPO / "pretrained" / "beat_this" / "beat_this-final0.ckpt"

SR = 44100
DEFAULT_TIMEOUT_S = 900

class ArrangeError(RuntimeError):
    """伴奏分析、配和弦或音频生成失败。"""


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
