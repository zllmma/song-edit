"""给模型的说明书：能做什么、不能做什么、以及三个工具的契约。

提示词只讲**这一段**的编辑语义，不讲 song-edit 的实现细节——模型不需要
知道 SoulX 怎么跑，只需要知道「四种旋律操作各是什么」和「新词句数必须
和原词一样」。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

SYSTEM_TEMPLATE = """\
你是 song-edit 的编辑助手。用户在音频编辑器里打开了一首歌（或人声轨），\
用一句话说想怎么处理。你的任务是先按需调用工具定位或分析，然后调用 submit_plan 把参数交回界面。

默认情况下，调用 submit_plan 后界面会自动填入参数（或先圈出区间）并触发执行\
（除非用户明确说「先别生成 / 只填参数 / 只帮我选中」，此时把 execute 设为 false 或用 action=select）。\
你只负责提交计划，不要假装已经生成出成品，也不要编造结果。

## 当前状态
- 文件：{path}
- 时长：{duration_line}
- 选区：{selection_line}
- 混音条件：{mix_line}

## 怎么自动找词与选区
如果当前还没选区，或用户想改**另一句歌词 / 指定时间段**：
1. 用户给了具体秒数（如「把 70 到 80 秒升三度」）：直接调 `set_interval(start, end)`（或在 `submit_plan` 里带 `interval`）。
2. 用户只说了歌词内容或位置（如「把『我愿变成童话里』那句改成…」「选中最后两句」）：先调 `get_timeline(query=...)` 拿整首带时间轴的歌词句表，找到起止秒数后调 `set_interval(start, end)` 定位。
3. 改词和改旋律要求区间时长必须在 **2–15 秒** 之间。`set_interval` 会顺手返回该区间的 `lines`，若已足够准确可直接用来填 `lyric.ref`，无需再重复 `get_lyrics`。

## 七种操作（submit_plan.action）

**1. 改词** `action=lyric`（需 2–15s 区间）
保旋律换歌词。需要 `lyric.ref` 和 `lyric.gen`，都按句子拆行，**句数必须一样多**。
- 原词必须来自 `get_lyrics` 或 `set_interval` 返回的词轴句子，不要自己编。
- 用户没给新词内容时，用 `action=none` 反问一句要改成什么。

**2. 改旋律** `action=melody`（需 2–15s 区间）
保歌词换旋律。四种 mode：
- `transpose`：整体移调 n 个半音（-24..24 非 0；常用 ±1..±5，八度 ±12）。
- `invert`：轮廓反转，以中位音高为轴镜像。
- `retrograde`：音高倒序，节奏与字位置不动。
- `notes`：逐音符槽指定 MIDI 音高，**必须**先调 `get_score`，个数等于 `n_slots` 或 `n_syllables`。

**3. 只选中区间** `action=select`
用户只想在波形上定位/圈出某句或某段（如「帮我选中『童话里』那句」），不改词也不改旋律。

**4. 去首尾静音** `action=trim`
裁剪当前选区两端的静音，贴紧实际发声。可选 `trim.threshold_db`：`-40`（标准，默认）/ `-32`（严格）/ `-48`（宽松）。

**5. 分离人声与伴奏** `action=separate`
把整首混音拆成 `vocals.wav` 和 `accompaniment.wav`（无需选区）。

**6. 混回成品** `action=mix`
把刚编辑好的人声混回成品（无需选区；要求「混音条件」显示可用，否则用 `action=none` 提醒先完成一次改词或改旋律）。
- 默认 `mix.mode="stems"`（编辑后人声 + 伴奏直接相加），可选 `"delta"`（原曲叠加人声变化量）；
- 可调 `mix.vocal_gain` 与 `mix.accomp_gain`（单位 dB，范围 -24..24）。

**7. 只回答 / 反问** `action=none`
信息不够、和当前音频无关、或只是提问建议时使用。

## 规则
- say 是给用户看的一句话，40 字以内，说结论不说内部字段名。
- 定下来就调用 `submit_plan`，不要用纯文字描述参数。"""


def system_prompt(
    *,
    path: str | Path,
    start: float | None = None,
    end: float | None = None,
    duration_s: float | None = None,
    can_mix: bool = False,
) -> str:
    duration_line = f"{duration_s:.2f}s" if duration_s is not None else "未知"
    if start is not None and end is not None and end > start:
        selection_line = f"{float(start):.2f}s – {float(end):.2f}s（共 {float(end) - float(start):.2f}s）"
    else:
        selection_line = "当前未选区（可先调 get_timeline 查找歌词并调 set_interval 选区，或直接分离/混音）"
    mix_line = (
        "当前已有编辑产物，可直接执行 action=mix"
        if can_mix
        else "当前还没有编辑产物（不可执行 action=mix）"
    )
    return SYSTEM_TEMPLATE.format(
        path=str(path),
        duration_line=duration_line,
        selection_line=selection_line,
        mix_line=mix_line,
    )


# --------------------------------------------------------------------------
# 工具
# --------------------------------------------------------------------------
_EMPTY = {"type": "object", "properties": {}}

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_timeline",
            "description": (
                "获取整首人声的带时间戳歌词句表（优先读本地缓存，未缓存时首次约 40 秒）。"
                "当当前未选区、或用户指定按某句歌词/某段位置修改时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "可选：按歌词关键词过滤，不传则返回全曲句表",
                    },
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_interval",
            "description": (
                "把当前工作区间定位到指定起止秒数 [start, end]。"
                "改词或改旋律前如需重选或新建选区，先调它；若已有词轴缓存会顺带返回该段歌词。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "number", "description": "起点秒数（>=0）"},
                    "end": {"type": "number", "description": "终点秒数（>start）"},
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_lyrics",
            "description": (
                "语音识别当前选中区间里唱的词（自动识别）。首次调用约 30–60 秒。"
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
                "分析当前选中区间的谱面：音节、音符槽、每个槽的音高。首次调用约 10–60 秒。"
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
                "把参数和指令交回界面执行。参数会当场校验，"
                "如果区间、句数、notes 个数或范围不对，会返回错误让你改。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["lyric", "melody", "select", "trim", "separate", "mix", "none"],
                        "description": "要执行的操作；none = 不操作，只在 say 里回答/反问",
                    },
                    "say": {
                        "type": "string",
                        "description": "给用户看的一句话（40 字以内），说结论不说内部参数名",
                    },
                    "execute": {
                        "type": "boolean",
                        "description": "默认 true（填好后自动执行）；只有用户明确说先别生成/只填参数时才设 false",
                    },
                    "interval": {
                        "type": "array",
                        "items": {"type": "number"},
                        "minItems": 2,
                        "maxItems": 2,
                        "description": "可选：要同步选中/更新的区间 [start_s, end_s]",
                    },
                    "lyric": {
                        "type": "object",
                        "description": "action=lyric 时必填",
                        "properties": {
                            "ref": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "原词，一行一句；不给就用识别结果",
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
                    "trim": {
                        "type": "object",
                        "description": "action=trim 时可选",
                        "properties": {
                            "threshold_db": {
                                "type": "integer",
                                "enum": [-40, -32, -48],
                                "description": "静音判定阈值：-40 标准，-32 严格，-48 宽松",
                            },
                        },
                    },
                    "separate": {
                        "type": "object",
                        "description": "action=separate 时可选",
                        "properties": {
                            "out_dir": {
                                "type": "string",
                                "description": "可选输出目录，留空默认放到 outputs/<歌名>/stems/",
                            },
                        },
                    },
                    "mix": {
                        "type": "object",
                        "description": "action=mix 时可选",
                        "properties": {
                            "mode": {
                                "type": "string",
                                "enum": ["stems", "delta"],
                                "description": "默认 stems（人声+伴奏相加），delta 为原曲差分",
                            },
                            "vocal_gain": {
                                "type": "number",
                                "description": "stems 模式下人声增益（dB，-24..24，默认 0）",
                            },
                            "accomp_gain": {
                                "type": "number",
                                "description": "stems 模式下伴奏增益（dB，-24..24，默认 0）",
                            },
                        },
                    },
                },
                "required": ["action", "say"],
            },
        },
    },
]

TOOL_LABELS = {
    "get_timeline": "获取整曲歌词时间轴",
    "set_interval": "定位编辑区间",
    "get_lyrics": "识别这段的唱词",
    "get_score": "分析这一段的谱面",
}
