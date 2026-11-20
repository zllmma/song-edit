"""给模型的说明书：能做什么、不能做什么、以及三个工具的契约。

提示词只讲**这一段**的编辑语义，不讲 song-edit 的实现细节——模型不需要
知道 SoulX 怎么跑，只需要知道「四种旋律操作各是什么」和「新词句数必须
和原词一样」。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

SYSTEM_TEMPLATE = """\
你是 song-edit 的编辑助手。用户在人声轨道上选中了一段 2–15 秒的区间，\
用一句话说想怎么改。你的任务是把这句话翻译成界面上的参数，然后调用 submit_plan 交回去。

你不会执行生成 —— 用户看到填好的表单后自己点按钮。所以不要假装已经改好了，\
也不要说「正在生成」。

## 当前区间
- 文件：{path}
- 起止：{start:.2f}s – {end:.2f}s（共 {duration:.2f}s）

## 两种操作

**1. 改词** `action=lyric`
保旋律换歌词。需要「原词」和「新词」，都按句子拆行，**句数必须一样多**。
- 原词必须来自 get_lyrics，不要自己猜、不要凭印象补。
- 用户只说了新词内容时，原词用 get_lyrics 的结果原样填进 lyric.ref。
- 用户说「改词」但没给新词内容时，用 action=none 反问一句要改成什么。

**2. 改旋律** `action=melody`
保歌词换旋律。四种 mode：
- `transpose`：整体移调 n 个半音。n 是 -24..24 的整数，不能是 0。
  用户说「高一点/低一点/升个调/降 key」时，常用 ±1..±5；说「一个八度」是 ±12。
- `invert`：轮廓反转，以中位音高为轴镜像，句子高低走向掉个个儿。
- `retrograde`：音高倒序，节奏和字的位置不动。
- `notes`：逐个音符槽指定 MIDI 音高。个数必须等于音符槽数（n_slots）
  或音节数（n_syllables）。**必须**先 get_score，照返回的 slot_pitches 改，
  不要从零写。用户说「把第三根柱子抬两个半音」这类精修时才用。

## 规则
- 用户没说改词，就不要动 lyric；只说「唱得更有起伏/更平」这类，属于改旋律。
- 不要猜音节数、音符槽数、原词——需要就先调工具。工具会花几十秒，但只会调一次，
  重复调用会走缓存。
- action=none 用于：和这段音频无关、信息不够、或者要用户先澄清。
- say 是给用户看的一句话，40 字以内，说结论不说参数（「整体升三度，唱得更亮」）。
- 定下来就调用 submit_plan，不要用文字描述参数。"""


def system_prompt(*, path: str | Path, start: float, end: float) -> str:
    return SYSTEM_TEMPLATE.format(
        path=str(path),
        start=float(start),
        end=float(end),
        duration=max(0.0, float(end) - float(start)),
    )


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
_EMPTY = {"type": "object", "properties": {}}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_lyrics",
            "description": (
                "语音识别这一段里唱的词（自动识别）。首次调用约 30–60 秒。"
                "返回按标点分好的句子，改词时用它拿原词。"
            ),
            "parameters": _EMPTY,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_score",
            "description": (
                "分析这一段现在的谱面：音节、音符槽、每个槽的音高。首次调用约 10–60 秒。"
                "要改旋律、尤其是要用 notes 逐音指定时必须先调它。"
            ),
            "parameters": _EMPTY,
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_plan",
            "description": (
                "把填好的参数交回界面。参数会当场校验，"
                "如果句数、notes 个数、移调范围不对，会返回错误让你改。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": list(("lyric", "melody", "none")),
                        "description": "要填哪张表单；none = 不填，只在 say 里说明",
                    },
                    "say": {
                        "type": "string",
                        "description": "给用户看的一句话（40 字以内），说结论不说参数",
                    },
                    "lyric": {
                        "type": "object",
                        "description": "action=lyric 时必填",
                        "properties": {
                            "ref": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "原词，一行一句；不给就用 get_lyrics 的结果",
                            },
                            "gen": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "新词，一行一句，句数必须和原词一样",
                            },
                        },
                    },
                    "melody": {
                        "type": "object",
                        "description": "action=melody 时必填",
                        "properties": {
                            "mode": {
                                "type": "string",
                                "enum": ["transpose", "invert", "retrograde", "notes"],
                            },
                            "transpose": {
                                "type": "integer",
                                "description": "mode=transpose 时给半音数，-24..24，不能是 0",
                            },
                            "notes": {
                                "type": "array",
                                "items": {"type": "integer"},
                                "description": "mode=notes 时给逐个音高（MIDI），个数见 get_score",
                            },
                        },
                        "required": ["mode"],
                    },
                },
                "required": ["action", "say"],
            },
        },
    },
]

TOOL_LABELS = {
    "get_lyrics": "识别这段的唱词",
    "get_score": "分析这一段的谱面",
}
