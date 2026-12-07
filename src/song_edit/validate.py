"""编辑区间校验：目前只做时长校验。

不做音节数、不做 ASR 回读、不做边界吸附——那些留给后续步骤，
这里保证「区间长度在 2~15s 之间」，超了就把原因说清楚，别让模型那边抛 assert。
"""
from __future__ import annotations

from .constants import MAX_INTERVAL_S, MIN_INTERVAL_S


class IntervalError(ValueError):
    """区间不合法。message 直接面向用户，要能照着改。"""


def validate_interval(
    start: float,
    end: float,
    audio_duration: float | None = None,
    *,
    min_s: float = MIN_INTERVAL_S,
    max_s: float = MAX_INTERVAL_S,
) -> tuple[float, float]:
    """校验并返回 (start, end)。

    Args:
        start: 区间起点（秒，相对整段人声文件）。
        end:   区间终点（秒）。
        audio_duration: 音频总时长；给了就顺带检查越界。
        min_s / max_s: 允许的区间时长范围（默认 2~15s）。

    Raises:
        IntervalError: 区间非法，message 里写明怎么改。
    """
    if start < 0:
        raise IntervalError(f"起点不能为负：start={start:.3f}s")
    if end <= start:
        raise IntervalError(f"终点必须大于起点：start={start:.3f}s, end={end:.3f}s")
    if audio_duration is not None and end > audio_duration + 1e-6:
        raise IntervalError(
            f"区间终点 {end:.3f}s 超出音频长度 {audio_duration:.3f}s"
        )

    duration = end - start
    if duration < min_s:
        raise IntervalError(
            f"区间只有 {duration:.2f}s，短于下限 {min_s:.1f}s。"
            "请扩大选区（太短的片段提不出稳定旋律）。"
        )
    if duration > max_s:
        raise IntervalError(
            f"区间 {duration:.2f}s，超过上限 {max_s:.1f}s。"
            "请拆成多段分别生成。"
        )
    return start, end
