"""Suggest small edits to transcribed MIDI notes before score-driven synthesis."""
from __future__ import annotations

import json
import re

from ..melody import HARD_HI, HARD_LO
from .llm import DeepSeekLLM, LlmError

_SYSTEM = """你在给一小段独唱的转谱结果做试验性音高校正。
输入按演唱顺序给出 [音符槽编号, MIDI 音高, 音节组, 起点秒, 时值秒]，时间可能为 null。
结合前后音程、重复动机和时值找可信的离群音，只提少量建议。保留转音、经过音和合理的临时升降音。
调性不明、只有调外这一条证据、疑似八度误判或有几种合理解释时，保留原音。
只返回 JSON 对象 {"edits": [[槽编号, 目标 MIDI 整数], ...]}，没把握就给空列表。
每槽至多改一次，每个音的改动为 1 或 2 个半音，维持音符顺序、数量和时值。"""


def suggest_pitches(llm: DeepSeekLLM, notes: list[list[int | float | None]]) -> dict:
    original = [int(row[1]) for row in notes]
    max_edits = min(8, len(notes) // 3)
    reply = llm.chat([
        {"role": "system", "content": f"{_SYSTEM}\n本次最多建议修改 {max_edits} 个槽。"},
        {"role": "user", "content": json.dumps(notes, separators=(",", ":"))},
    ])
    content = reply.content.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.DOTALL | re.IGNORECASE)
    if fenced:
        content = fenced[1]
    try:
        result = json.loads(content)
        edits = result.get("edits") if isinstance(result, dict) else None
        if not isinstance(edits, list) or len(edits) > max_edits:
            raise ValueError
        pitches = original.copy()
        seen = set()
        for edit in edits:
            if not isinstance(edit, list) or len(edit) != 2:
                raise ValueError
            index, pitch = edit
            if (type(index) is not int or type(pitch) is not int
                    or not 0 <= index < len(original) or index in seen
                    or not HARD_LO <= pitch <= HARD_HI
                    or not 1 <= abs(pitch - original[index]) <= 2):
                raise ValueError
            seen.add(index)
            pitches[index] = pitch
    except ValueError as exc:
        raise LlmError("模型给出的音高建议不符合索引、音域或改动幅度要求，请重试或手动拖音符。") from exc
    return {"pitches": pitches, "changed": len(edits)}
