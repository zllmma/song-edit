"""从原曲 Beat This! 时间戳推断起音目标，所有时间单位为秒。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_beats(work_dir: Path, duration: float) -> np.ndarray | None:
    try:
        data = json.loads((work_dir / "beat_grid.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("source") != "beat_this_dbn":
            return None
        beats = np.asarray(data["beats"], dtype=float)
        if not abs(float(data.get("duration_s", duration)) - duration) <= 0.2:
            return None
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if (beats.ndim != 1 or len(beats) < 3 or not np.isfinite(beats).all()
            or beats[0] < 0 or beats[-1] > duration + 0.05 or np.any(np.diff(beats) <= 0)):
        return None
    return beats


def _subdivision(positions: np.ndarray) -> int:
    """局部 IOI 和相位共同支持三连音时才启用三分。避免对每个音穷举最近的细分。"""
    intervals = np.diff(positions)
    thirds = np.round(intervals * 3)
    ternary = (np.abs(intervals * 3 - thirds) < 0.15) & (thirds % 3 != 0)
    if np.count_nonzero(ternary) >= 2:
        def error(n):
            return np.mean(np.abs(positions - np.round(positions * n) / n))
        if error(3) < error(4):
            return 3
    return 4


def beat_targets(notes: list[dict], beats: np.ndarray) -> list[dict]:
    """依实测相邻拍间距插值。跳过拍点覆盖以外、局部失稳和落点不确定的音。"""
    starts = np.asarray([row["start_sec"] for row in notes])
    positions = np.interp(starts, beats, np.arange(len(beats)), left=np.nan, right=np.nan)
    periods = np.diff(beats)
    targets = []
    for i, pos in enumerate(positions):
        if not np.isfinite(pos) or pos >= len(periods):
            continue
        k = int(pos)
        period = periods[k]
        typical = np.median(periods[max(0, k-2):k+3])
        if not 0.25 <= period <= 1.6 or abs(period / typical - 1) > 0.25:
            continue
        local = positions[np.abs(positions - pos) <= 2]
        if len(local) < 3:
            continue
        div = _subdivision(local)
        # 缺少附近的稳定落点时，不对自由节奏给出强制量化建议。
        near = np.abs(local - np.round(local * div) / div) * period < 0.035
        if np.count_nonzero(near) < 2:
            continue
        fraction = round((pos - k) * div) / div
        target = float(beats[k] + fraction * period)
        start = float(starts[i])
        end = float(notes[i]["end_sec"])
        delta = abs(target - start)
        # 接近两格中点、过短装饰音、与前后音冲突时不建议拉伸。
        if target <= 0 or delta > min(0.095, 0.44 * period / div) or end - start < max(0.09, 2 * delta):
            continue
        if i and target - starts[i - 1] < 0.08:
            continue
        if i + 1 < len(starts) and starts[i + 1] - target < 0.08:
            continue
        targets.append(dict(index=i, start=start, end=end, target=target, target_end=end,
                            meta={"rhythm_source": "beat_this_dbn", "subdivision": div,
                                  "beat_index": k, "beat_interval": beats[k:k+2].tolist()}))
    return targets
