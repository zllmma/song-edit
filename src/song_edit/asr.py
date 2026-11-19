"""语音识别：把一段人声转成文字，填进「原词」框。

走 `envs/asr` 的子进程（FireRedASR2S，py3.11 + torch 2.10），和别的模型
一样不 import 进主进程——主包保持 torch-free。

开 VAD + ASR + PUNC：标点模型给出「我愿变成童话里，你爱的那个天使，……」
这种带逗号的文本，正好对应歌词的分句，所以 lines_of() 按标点拆成一行一句。
LID（语种识别）仍关着——输入本来就是中文人声。

标点模型缺失时会自动降级成 --no-punc，结果就退化成整段一行。
"""
from __future__ import annotations

import json
import logging
import re
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from . import audio

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
ENV_PYTHON = REPO / "envs" / "asr" / ".venv" / "bin" / "python"
LIB_DIR = REPO / "libs" / "FireRedASR2S"
WORKER = REPO / "workers" / "transcribe.py"
MODELS = LIB_DIR / "pretrained_models"
PUNC_MODEL = MODELS / "FireRedPunc"

# FireRedASR2 期望 16kHz 单声道
ASR_SR = 16000
DEFAULT_TIMEOUT_S = 900.0


class AsrError(RuntimeError):
    """识别失败。消息直接面向用户。"""


def check_ready() -> list[str]:
    """返回问题列表，空表示可用。"""
    problems: list[str] = []
    if not ENV_PYTHON.is_file():
        problems.append(f"缺少环境：{ENV_PYTHON}（运行 envs/install.sh asr）")
    if not WORKER.is_file():
        problems.append(f"缺少 worker：{WORKER}")
    if not LIB_DIR.is_dir():
        problems.append(f"缺少上游代码：{LIB_DIR}（scripts/libs.py sync）")
    for rel in ("FireRedASR2-AED", "FireRedVAD/VAD"):
        if not (MODELS / rel).is_dir():
            problems.append(f"缺少权重：{MODELS / rel}")
    return problems


def has_punctuation_model() -> bool:
    """标点模型在不在。没有也能识别，只是结果不带标点。"""
    return (PUNC_MODEL / "configuration.json").is_file()


def _prepare_segment(
    vocals_path: str | Path,
    start: float,
    end: float,
    out_path: Path,
) -> dict:
    """切出区间、转成 16k 单声道、存成 PCM_16。"""
    source = Path(vocals_path)
    if not source.is_file():
        raise AsrError(f"输入音频不存在：{source}")

    clip = audio.load(source)
    if end <= start:
        raise AsrError("区间终点必须大于起点")
    if start < 0 or end > clip.duration + 0.01:
        raise AsrError(f"区间 {start:.2f}–{end:.2f}s 超出文件时长 {clip.duration:.2f}s")

    seg = audio.to_mono(audio.slice_clip(clip, start, end))
    if seg.sr != ASR_SR:
        seg = audio.resample(seg, ASR_SR)
    audio.save(out_path, seg, subtype="PCM_16")
    return {"duration_s": round(seg.duration, 3), "sr": seg.sr}


def transcribe_segment(
    vocals_path: str | Path,
    start: float,
    end: float,
    *,
    gpu: int | None = None,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> dict:
    """识别 [start, end) 这段人声，返回 {text, sentences, ...}。"""
    problems = check_ready()
    if problems:
        raise AsrError("ASR 环境未就绪：\n  " + "\n  ".join(problems))

    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="song_edit_asr_") as tmp:
        wav = Path(tmp) / "segment.wav"
        out = Path(tmp) / "result.json"
        info = _prepare_segment(vocals_path, start, end, wav)

        env = os.environ.copy()
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)

        # 模型是每次子进程现加载的（4.4GB，约 35 秒），先说一声，
        # 否则界面会安静一分钟不知道在干嘛
        print("正在加载 ASR 模型（首次约 35 秒）…", file=sys.stderr, flush=True)

        # cwd 必须是库根：配置里的模型路径是相对 libs/FireRedASR2S 的
        cmd = [str(ENV_PYTHON), str(WORKER), str(wav), "--out", str(out)]
        if not has_punctuation_model():
            cmd.append("--no-punc")
        try:
            proc = subprocess.run(
                cmd, cwd=str(LIB_DIR), env=env,
                capture_output=True, text=True, timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise AsrError(f"识别超时（{timeout_s:.0f}s）") from exc

        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "")[-1500:]
            raise AsrError(f"识别失败（退出码 {proc.returncode}）：\n{tail}")
        if not out.is_file():
            raise AsrError("worker 没有产出结果文件")

        result = json.loads(out.read_text(encoding="utf-8"))

    result["punctuated"] = has_punctuation_model()
    result["lines"] = lines_of(result)
    result["interval"] = [round(float(start), 3), round(float(end), 3)]
    result["input_s"] = info["duration_s"]
    result["elapsed_s"] = round(time.time() - t0, 2)
    log.info("识别完成：%.1fs 音频，%.1fs 耗时，%d 句",
             info["duration_s"], result["elapsed_s"], len(result.get("sentences") or []))
    return result


# 断句用的标点。顿号不算——那是并列词，拆开反而碎了
_SPLIT_RE = re.compile(r"[，。！？；,.!?;]+")


def lines_of(result: dict) -> list[str]:
    """拆成「每行一句」，给前端直接填进 textarea。

    标点模型给的是「我愿变成童话里，你爱的那个天使，……」这种，逗号正好
    对应歌词的分句。拆完把标点去掉——原词是用来跟唱词对照的，标点没用。
    """
    sentences = [s.get("text", "").strip() for s in result.get("sentences") or []]
    if not sentences:
        sentences = [(result.get("text") or "").strip()]

    out: list[str] = []
    for sentence in sentences:
        if not sentence:
            continue
        out.extend(part.strip() for part in _SPLIT_RE.split(sentence) if part.strip())
    return out
