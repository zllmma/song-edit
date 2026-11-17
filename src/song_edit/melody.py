"""旋律变换：把「原音高」变成「目标音高」。

这里只有纯函数，不碰模型、不碰音频，可以直接单测。

对外语义（用户看到的）只有两种粒度：
- 逐 token：transpose / scale / invert —— 对所有发声 token 生效，melisma 的相对音程保持不变
- 逐音节：retrograde / notes —— 以音节为单位整体替换，延续音跟随父音节
"""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

from .score import REST_PHONEME, Score

SCALES: dict[str, frozenset[int]] = {
    "major": frozenset({0, 2, 4, 5, 7, 9, 11}),
    "minor": frozenset({0, 2, 3, 5, 7, 8, 10}),
    "pentatonic": frozenset({0, 2, 4, 7, 9}),
    "chromatic": frozenset(range(12)),
}

# 绝对兜底音域（MIDI）。超出直接拒绝，不让模型去试。
HARD_LO, HARD_HI = 24, 96


class MelodyError(ValueError):
    """旋律参数不合法。message 直接面向用户。"""


@dataclass(frozen=True)
class MelodyPlan:
    kind: str                       # transpose | scale | invert | retrograde | notes
    value: object = None

    # ---- 构造器 ----
    @classmethod
    def transpose(cls, semitones: int) -> "MelodyPlan":
        if semitones == 0:
            raise MelodyError("--transpose 不能是 0")
        return cls("transpose", int(semitones))

    @classmethod
    def scale(cls, name: str) -> "MelodyPlan":
        if name not in SCALES:
            raise MelodyError(f"未知音阶 {name!r}，可选：{', '.join(SCALES)}")
        return cls("scale", name)

    @classmethod
    def identity(cls) -> "MelodyPlan":
        """不改任何音高。只用于「只分析谱面」的场景（--dry-run 且没给操作）。"""
        return cls("none")

    @classmethod
    def invert(cls) -> "MelodyPlan":
        return cls("invert")

    @classmethod
    def retrograde(cls) -> "MelodyPlan":
        return cls("retrograde")

    @classmethod
    def notes(cls, values: list[int]) -> "MelodyPlan":
        if not values:
            raise MelodyError("--notes 不能为空")
        return cls("notes", [int(v) for v in values])

    def describe(self) -> str:
        if self.kind == "none":
            return "不修改（只分析）"
        if self.kind == "transpose":
            return f"整体移调 {self.value:+d} 半音"
        if self.kind == "scale":
            return f"映射到 {self.value} 音阶"
        if self.kind == "invert":
            return "轮廓反转（以中位音高为轴）"
        if self.kind == "retrograde":
            return "音高序列倒序（节奏不动）"
        if self.kind == "notes":
            return f"指定音高（{len(self.value)} 个）"
        return self.kind


# --------------------------------------------------------------------------
def _voiced_indices(score: Score) -> list[int]:
    phonemes = score.segment["phoneme"].split()
    return [i for i, ph in enumerate(phonemes) if ph != REST_PHONEME]


def slot_indices(score: Score) -> list[int]:
    """发声 token 的下标列表（音符槽）。"""
    return _voiced_indices(score)


def n_slots(score: Score) -> int:
    """音符槽数量 = 发声 token 数（含转音延续槽）。"""
    return len(_voiced_indices(score))


def current_slots(score: Score) -> list[int]:
    """当前的逐个音符槽音高，可直接作为 --notes 的模板。"""
    pitches = score.token_pitches
    return [pitches[i] for i in _voiced_indices(score)]


def _nearest_in_scale(p: int, pcs: frozenset[int]) -> int:
    for d in range(0, 7):
        for cand in ((p,) if d == 0 else (p + d, p - d)):
            if cand % 12 in pcs:
                return cand
    return p


def apply_plan(plan: MelodyPlan, score: Score) -> dict[int, int]:
    """返回 {token_index: 新音高}，只包含需要改动的 token。"""
    if plan.kind == "none":
        return {}

    orig = score.token_pitches
    voiced = _voiced_indices(score)
    out: dict[int, int] = {}

    if plan.kind == "transpose":
        n = plan.value
        for i in voiced:
            out[i] = orig[i] + n

    elif plan.kind == "scale":
        pcs = SCALES[plan.value]
        for i in voiced:
            out[i] = _nearest_in_scale(orig[i], pcs)

    elif plan.kind == "invert":
        base = median([s.pitch for s in score.syllables]) or 0
        for i in voiced:
            out[i] = int(round(2 * base - orig[i]))

    elif plan.kind == "retrograde":
        # 只倒「主音高序列」，节奏和每个音节自己的 melisma 形状都原位保留。
        # （如果连音高组一起搬，长度不同的组会对不上，而且长音槽拿到多个音很怪。）
        mains = [s.pitch for s in score.syllables]
        for syl, p in zip(score.syllables, reversed(mains)):
            for j, tok in enumerate(syl.token_indices):
                out[tok] = p + (syl.pitches[j] - syl.pitch)

    elif plan.kind == "notes":
        values = plan.value
        n_tok = len(voiced)
        n_syl = len(score.syllables)

        if len(values) == n_tok:
            # 逐音符槽：可以显式写转音
            for tok, p in zip(voiced, values):
                out[tok] = p
        elif len(values) == n_syl:
            # 逐音节：转音沿用原唱的相对音程
            for syl, p in zip(score.syllables, values):
                for j, tok in enumerate(syl.token_indices):
                    out[tok] = p + (syl.pitches[j] - syl.pitches[0])
        else:
            template = " ".join(str(x) for x in current_slots(score))
            raise MelodyError(
                f"音高数量不对。该区间有 {n_syl} 个音节、{n_tok} 个音符槽"
                f"（{sum(1 for s in score.syllables if len(s.token_indices) > 1)} 个音节带转音）。\n"
                f"  给 {n_tok} 个 = 逐个音符槽（可写转音）\n"
                f"  给 {n_syl} 个 = 逐音节（转音沿用原唱）\n"
                f"  你给了 {len(values)} 个。先用 --dry-run 查看，或照抄改：\n"
                f'  --notes "{template}"'
            )
    else:
        raise MelodyError(f"未知变换：{plan.kind}")

    return out


# --------------------------------------------------------------------------
def check_range(
    pitches: list[int],
    *,
    lo: float,
    hi: float,
    tolerance: float = 7.0,
) -> None:
    """检查音域。超出 tolerance 就报错，并给出可执行的建议。"""
    if not pitches:
        return
    low, high = min(pitches), max(pitches)
    if low < HARD_LO or high > HARD_HI:
        raise MelodyError(
            f"音高 {low}–{high} 超出 MIDI 合理范围 {HARD_LO}–{HARD_HI}"
        )
    if low >= lo - tolerance and high <= hi + tolerance:
        return

    shift = 0
    if high > hi + tolerance:
        shift = -12
    elif low < lo - tolerance:
        shift = 12
    hint = f"，试试 --transpose {shift:+d}" if shift else ""
    raise MelodyError(
        f"音域越界：新旋律 {low}–{high}，该歌者可用约 {lo:.0f}–{hi:.0f}{hint}"
    )


def jump_warnings(score: Score, token_pitches: dict[int, int], *, threshold: int = 7) -> list[str]:
    """单槽跳变过大时给提示：模型的音高有惯性，大跳通常唱不到。"""
    orig = score.token_pitches
    notes = []
    for idx, p in sorted(token_pitches.items()):
        if orig[idx] <= 0:
            continue
        delta = p - orig[idx]
        if abs(delta) > threshold:
            notes.append(f"槽 {idx}: {orig[idx]} → {p}（{delta:+d} 半音），模型可能唱不到位")
    return notes


def summarise(orig: list[int], new: list[int]) -> dict:
    """给报告/CLI 用的一行摘要。"""
    return {
        "n_syllables": len(orig),
        "orig_range": [min(orig), max(orig)] if orig else [],
        "new_range": [min(new), max(new)] if new else [],
        "orig_median": float(median(orig)) if orig else None,
        "new_median": float(median(new)) if new else None,
        "delta_median": (float(median(new)) - float(median(orig))) if orig and new else None,
    }
