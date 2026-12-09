"""语义修音配方：把「更抒情 / 更有爆发力 / 干净一点」翻译成一组技巧步骤。

每个配方是若干个 ``technique`` 步骤（都走现有的 DSP 技巧处理，秒级、可回退），
强度按 ``intensity`` 等比缩放并钳在安全区间内。模型只负责挑配方、定位区间、
决定轻重，具体参数落在这里调好的范围里，避免它自己乱填 rate_hz / strength。
"""
from __future__ import annotations

from typing import Any

MIN_STRENGTH, MAX_STRENGTH = 0.05, 1.0
INTENSITY_RANGE = (0.3, 1.5)

RECIPES: dict[str, dict[str, Any]] = {
    "lyrical_soft": {
        "label": "抒情柔化",
        "when": "唱得太直、太硬、太机械，想要更温柔抒情",
        "steps": [
            {"technique": "onset", "mode": "soft", "strength": 0.55},
            {"technique": "glissando", "mode": "smooth", "strength": 0.45},
            {"technique": "vibrato", "mode": "add", "strength": 0.35, "rate_hz": 5.2},
        ],
    },
    "chorus_power": {
        "label": "副歌提气",
        "when": "情绪不够顶、不够有爆发力，想要更有力量",
        "steps": [
            {"technique": "pitch_stabilize", "mode": "stabilize", "strength": 0.55},
            {"technique": "onset", "mode": "punch", "strength": 0.6},
        ],
    },
    "clean_dry": {
        "label": "干声净化",
        "when": "呼吸声吵、齿音刺耳，想要更干净",
        "steps": [
            {"technique": "breath", "mode": "reduce", "strength": 0.6},
            {"technique": "sibilance", "mode": "deess", "strength": 0.6},
        ],
    },
    "steady_long_note": {
        "label": "长音稳定",
        "when": "长音发抖、不稳，想要稳住再带一点自然颤音",
        "steps": [
            {"technique": "pitch_stabilize", "mode": "stabilize", "strength": 0.7},
            {"technique": "vibrato", "mode": "add", "strength": 0.3, "rate_hz": 5.4},
        ],
    },
    "tame_wobble": {
        "label": "收敛抖动",
        "when": "颤音太多太夸张、听着发飘，想收一收",
        "steps": [
            {"technique": "vibrato", "mode": "reduce", "strength": 0.6},
            {"technique": "pitch_stabilize", "mode": "stabilize", "strength": 0.45},
        ],
    },
    "airy_intimate": {
        "label": "气声贴耳",
        "when": "想要更有气息感、更亲密贴耳",
        "steps": [
            {"technique": "breath", "mode": "boost", "strength": 0.45},
            {"technique": "onset", "mode": "soft", "strength": 0.5},
        ],
    },
    "natural_tail": {
        "label": "自然收尾",
        "when": "句尾收得太突兀，想要自然下滑收尾",
        "steps": [
            {"technique": "glissando", "mode": "down", "strength": 0.45, "semitones": 1.2},
        ],
    },
}


class RecipeError(ValueError):
    """配方名或强度不合法。"""


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def expand_recipe(name: str, intensity: float = 1.0) -> list[dict[str, Any]]:
    """配方 -> technique 参数列表（不含区间）。"""
    key = str(name or "").strip().lower()
    recipe = RECIPES.get(key)
    if recipe is None:
        raise RecipeError(f"没有这个配方：{name!r}，可选 {tuple(RECIPES)}")
    try:
        k = float(intensity)
    except (TypeError, ValueError) as exc:
        raise RecipeError(f"recipe.intensity 要数字，收到 {intensity!r}") from exc
    if not (INTENSITY_RANGE[0] <= k <= INTENSITY_RANGE[1]):
        raise RecipeError(f"recipe.intensity 必须在 {INTENSITY_RANGE[0]}..{INTENSITY_RANGE[1]} 之间，收到 {k}")
    out: list[dict[str, Any]] = []
    for step in recipe["steps"]:
        tech = dict(step)
        tech["strength"] = round(_clamp(float(step["strength"]) * k, MIN_STRENGTH, MAX_STRENGTH), 3)
        out.append(tech)
    return out


def recipe_label(name: str) -> str:
    r = RECIPES.get(str(name or "").strip().lower())
    return r["label"] if r else str(name)


def recipes_prompt_lines() -> list[str]:
    return [f"- `{k}`（{v['label']}）：{v['when']}" for k, v in RECIPES.items()]
