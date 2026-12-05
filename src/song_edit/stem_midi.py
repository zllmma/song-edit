"""非人声分轨 Audio → MIDI 转录适配层（主进程保持 torch-free）。

在独立环境 `envs/separate` 中调用 `workers/stem_midi.py`：
- 音高乐器轨（piano / guitar / bass / other / accompaniment）使用 Spotify basic-pitch (ONNX)；
- 鼓组轨（drums）使用多频段瞬态鼓点检测映射 GM 鼓组 MIDI。
每条分轨同时产出 `<stem_id>.mid` 与 `<stem_id>.midi.json`。
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

log = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[2]
ENV_PYTHON = REPO / "envs" / "separate" / ".venv" / "bin" / "python"
WORKER = REPO / "workers" / "stem_midi.py"
DEFAULT_TIMEOUT_S = 600.0


class StemMidiError(RuntimeError):
    """非人声轨 MIDI 转录失败。"""


def check_ready() -> List[str]:
    problems: List[str] = []
    if not ENV_PYTHON.exists():
        problems.append(f"缺少 MIDI 转录环境：{ENV_PYTHON}（运行 envs/install.sh separate）")
    if not WORKER.is_file():
        problems.append(f"缺少 MIDI 转录 worker：{WORKER}")
    return problems


def _build_env(gpu: Optional[int]) -> Dict[str, str]:
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("TORCH_HOME", str(Path.home() / ".cache/song-edit/torch"))
    return env


def midi_json_path(stems_dir: Path, stem_id: str) -> Path:
    return Path(stems_dir) / f"{stem_id}.midi.json"


def midi_file_path(stems_dir: Path, stem_id: str) -> Path:
    return Path(stems_dir) / f"{stem_id}.mid"


def load_stem_midi(stems_dir: Path, stem_id: str) -> Optional[Dict[str, Any]]:
    p = midi_json_path(stems_dir, stem_id)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def transcribe_stems(
    stems: Mapping[str, Path],
    out_dir: str | Path,
    *,
    gpu: Optional[int] = None,
    force: bool = False,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> Dict[str, Path]:
    """批量将所有非人声分轨转录为 `.mid` 和 `.midi.json`，返回 `{stem_id: midi_json_path}`。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    existing: Dict[str, Path] = {}
    todo: List[Dict[str, str]] = []
    for stem_id, wav_path in stems.items():
        if str(stem_id).lower() in ("vocals", "vocal"):
            continue
        p = Path(wav_path)
        if not p.is_file():
            continue
        cached = midi_json_path(out_dir, stem_id)
        if not force and cached.is_file():
            existing[stem_id] = cached
            continue
        todo.append({"id": str(stem_id), "kind": str(stem_id), "path": str(p.resolve())})

    if not todo:
        return existing

    problems = check_ready()
    if problems:
        raise StemMidiError("MIDI 转录环境未就绪：\n  " + "\n  ".join(problems))

    with tempfile.NamedTemporaryFile(suffix=".json", dir=out_dir, delete=False) as tf:
        stems_json = Path(tf.name)
    try:
        stems_json.write_text(json.dumps(todo, ensure_ascii=False), encoding="utf-8")
        cmd = [
            str(ENV_PYTHON),
            "-B",
            str(WORKER),
            "--stems-json", str(stems_json),
            "--out-dir", str(out_dir.resolve()),
        ]
        log.info("批量转录 %d 条非人声轨 MIDI → %s", len(todo), out_dir)
        try:
            proc = subprocess.run(
                cmd,
                env=_build_env(gpu),
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise StemMidiError(f"MIDI 转录超时（>{timeout_s}s）") from exc

        if proc.returncode != 0:
            raise StemMidiError(
                f"MIDI 转录失败（退出码 {proc.returncode}）：\n"
                f"{(proc.stderr or proc.stdout or '')[-2000:]}"
            )
        receipt = _parse_receipt(proc.stdout)
        for sid, info in (receipt.get("results") or {}).items():
            jp = Path(info["json"])
            if jp.is_file():
                existing[str(sid)] = jp
        return existing
    finally:
        stems_json.unlink(missing_ok=True)


def _parse_receipt(stdout: str) -> Dict[str, Any]:
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            continue
    raise StemMidiError(f"stem_midi worker 未输出有效 JSON 收据：\n{(stdout or '')[-1500:]}")
