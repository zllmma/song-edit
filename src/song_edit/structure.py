"""Studio 结构轨。start 和 editStart 都用原曲秒数，末端由下一行或音频时长确定。"""

import itertools
import json
import math
import threading
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

from . import arrange
from .structure_rules import light, partition

LABELS = frozenset(
    [
        "intro",
        "verse",
        "prechorus",
        "chorus",
        "bridge",
        "inst",
        "solo",
        "break",
        "outro",
        "silence",
        "unknown",
    ]
)
_LOCK = threading.Lock()


class RevisionConflict(Exception):
    """The editor was displaying an older analysis."""


def read(work: Path):
    path = work / "structure.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def sections(track):
    rows = track["segments"]
    return [
        {
            "start": row["start"],
            "label": row["label"],
            "end": rows[i + 1]["start"] if i + 1 < len(rows) else track["duration"],
        }
        for i, row in enumerate(rows)
    ]


def validate(rows, duration):
    if not rows or not math.isfinite(duration) or duration <= 0:
        raise ValueError("结构轨不能为空")
    for key in ("start", "editStart"):
        times = [row[key] for row in rows] + [duration]
        if times[0] != 0 or not all(
            math.isfinite(t) and t < u for t, u in itertools.pairwise(times)
        ):
            raise ValueError("结构边界与伴奏切点均须从 0 开始、严格递增且在原曲内")
    if any(r["label"] not in LABELS for r in rows):
        raise ValueError("段落类型无效")


def commit(work, track, revision):
    validate(track["segments"], track["duration"])
    with _LOCK:
        if (read(work) or {}).get("revision") != revision:
            raise RevisionConflict("结构已更新，请重新加载后再编辑")
        saved = dict(track, revision=uuid.uuid4().hex)
        tmp = work / f".structure-{saved['revision']}.tmp"
        try:
            tmp.write_text(
                json.dumps(saved, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            tmp.replace(work / "structure.json")
        finally:
            tmp.unlink(missing_ok=True)
        return saved


def save_edits(work, revision, edits):
    track = read(work)
    if not track or track["revision"] != revision:
        raise RevisionConflict("结构已更新，请重新加载后再编辑")
    original = {r["start"]: r for r in track["segments"]}
    rows = []
    for item in edits:
        prev = original.get(item["start"])
        if prev and prev["label"] == item["label"]:
            row = {**prev, **item}
            if item["editStart"] != prev["editStart"]:
                row["alignment"] = "手动"
        else:
            row = dict(
                item,
                source="手动",
                confidence="手动",
                reason="用户编辑",
                alignment="手动",
                cue=None,
            )
        rows.append(row)
    return commit(work, dict(track, segments=rows, manual=True), revision)


def align(rows, duration, grid):
    """优先靠近模型候选的实测强拍，随后考虑相邻拍点。保留原始候选。"""
    for i, row in enumerate(rows):
        t = row["start"]
        cue = row.get("cue")
        point = cue if cue is not None else t
        kind = "模型" if cue is not None else "乐句"
        if i == 0:
            row.update(editStart=0.0, alignment="起点")
            continue
        left = (rows[i - 1]["start"] + t) / 2
        right = (t + (rows[i + 1]["start"] if i + 1 < len(rows) else duration)) / 2
        if not left < point < right:
            point, kind = t, "乐句"
        for key, limit, name in (("downbeats", 0.35, "强拍"), ("beats", 0.12, "拍点")):
            nearby = [
                u
                for u in (grid or {}).get(key, [])
                if left < u < right and abs(u - point) <= limit and abs(u - t) <= 3
            ]
            if nearby:
                point, kind = min(nearby, key=lambda u: abs(u - point)), name
                break
        row.update(editStart=point, alignment=kind)


def analyze(song, audio, grid, gpu, *, audio_only=False):
    duration = sf.info(audio).duration
    result = arrange._run_worker(
        arrange.REPO / "envs/yingmusic/.venv/bin/python",
        [str(arrange.REPO / "workers/songformer.py"), str(audio)],
        gpu=gpu,
    )
    a = [
        {
            "start": round(float(r["start"]), 3),
            "label": r["label"] if r["label"] in LABELS else "unknown",
        }
        for r in result.get("segments", [])
        if round(float(r["start"]), 3) < duration - 0.001
    ]
    if (
        not a
        or a[0]["start"] != 0
        or any(x["start"] >= y["start"] for x, y in itertools.pairwise(a))
    ):
        raise arrange.ArrangeError("SongFormer 未返回有效的段落边界")
    b = []
    if not audio_only:
        f0 = song.get("f0Orig") or {}
        hz = np.asarray(f0.get("hz", []), dtype=float)
        pitch = np.where(
            (hz > 60) & np.isfinite(hz),
            69 + 12 * np.log2(np.maximum(hz, 1) / 440),
            np.nan,
        )
        b = partition(
            song.get("sentencesOrig") or [],
            pitch,
            duration,
            f0.get("hopSec") or 512 / 44100,
        )
    rows = light(a, b, duration)
    if not b:
        for row in rows:
            row["cue"] = row["start"]
    align(rows, duration, grid)
    validate(rows, duration)
    return {
        "method": "E",
        "mode": "fusion" if b else "audio",
        "duration": duration,
        "manual": False,
        "segments": rows,
    }
