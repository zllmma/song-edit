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
3. 改词要求区间时长在 **2–15 秒** 之间；改旋律默认走 NSF-HiFiGAN，不限时长（支持整首歌），仅显式选 SoulX 引擎时限制 **2–60 秒**。`set_interval` 会顺手返回该区间的 `lines`，若已足够准确可直接用来填 `lyric.ref`，无需再重复 `get_lyrics`。

## 十种操作（submit_plan.action）

**1. 改词** `action=lyric`（需 2–15s 区间）
保旋律换歌词。需要 `lyric.ref` 和 `lyric.gen`，都按句子拆行，**句数必须一样多**。
- 原词必须来自 `get_lyrics` 或 `set_interval` 返回的词轴句子，不要自己编。
- 用户没给新词内容时，用 `action=none` 反问一句要改成什么。

**2. 改旋律** `action=melody`（默认 NSF-HiFiGAN，快速且不限时长；可选 SoulX 引擎支持 2–60s）
保歌词换旋律。四种 mode：
- `transpose`：整体移调 n 个半音（-24..24 非 0；常用 ±1..±5，八度 ±12）。
- `invert`：轮廓反转，以中位音高为轴镜像。
- `retrograde`：音高倒序，节奏与字位置不动。
- `notes`：逐音符槽指定 MIDI 音高，**必须**先调 `get_score`，个数等于 `n_slots` 或 `n_syllables`。
- `backend`（可选）：默认 `"hifigan"`（NSF-HiFiGAN，快速高保真、支持整首歌）；仅当用户明确要求「用 SoulX 重唱」时填 `"soulx"`（2–60s）。

**3. 歌声美化修复** `action=beautify`（可全曲或针对当前选区）
针对已检测出的音高偏离、节奏抢拍/拖拍、颤音/滑音/长音技巧、气口/齿音/能量问题执行一键修复（或 `revert=true` 撤销修复）。
- 需要先了解当前检出了哪些问题时，调 `get_issues(category?, start?, end?)`。
- `beautify.category` 可选 `"all"` / `"pitch"` / `"rhythm"` / `"technique"` / `"timbre"`，也可给具体 `beautify.issue_ids`。

**4. 选区歌唱技巧处理** `action=technique`（需 0.05–60s 选区）
直接给选中片段添加或调整某种歌唱技巧（不依赖问题检测）：
- `vibrato`：颤音，mode=`"add"`（添加颤音，默认）或 `"reduce"`（减弱抚平）；可调 `rate_hz`（3.0–8.5，默认 5.4）。
- `glissando`：滑音，mode=`"up"`（上滑起音）、`"down"`（下滑收尾）或 `"smooth"`（柔化过渡）；可调 `semitones`（0.3–5.0，默认 1.8）。
- `pitch_stabilize`：局部音准稳定，mode=`"stabilize"`。
- `onset`：起音动态，mode=`"soft"`（柔和渐入）或 `"punch"`（强化起音）。
- `breath`：气口处理，mode=`"reduce"`（压低换气声）或 `"boost"`（增强气声）。
- `sibilance`：齿音柔化，mode=`"deess"`。
- `strength` 强度 0.05–1.0（轻度 ~0.35，适中 ~0.65，强 ~0.9）。

**5. 节拍伸缩（WSOLA 单字/片段多唱或少唱几拍）** `action=stretch`（需 0.05–30s 选区）
使用 WSOLA 无变调拉长或缩短选中字/片段，并默认同步伸缩对应时间段的伴奏与后续时间轴：
- `stretch.delta_beats`：增减拍数（正数多唱、负数少唱，如 `+1` / `+0.5` / `-0.5`），或用 `stretch.delta_sec` 指定增减秒数。
- `stretch.sync_accompaniment`：默认 `true`（同步伸缩伴奏）；用户明确说不动伴奏时设为 `false`。
- `stretch.word_text`：可选，记录目标单字文本用于展示。

**4. 只选中区间** `action=select`
用户只想在波形上定位/圈出某句或某段（如「帮我选中『童话里』那句」），不改词也不改旋律。

**5. 去首尾静音** `action=trim`
裁剪当前选区两端的静音，贴紧实际发声。可选 `trim.threshold_db`：`-40`（标准，默认）/ `-32`（严格）/ `-48`（宽松）。

**6. 分离人声与伴奏** `action=separate`
把整首混音拆成 `vocals.wav` 和 `accompaniment.wav`（无需选区）。

**8. 调整混音音量 / 导出** `action=mix`
调整人声与伴奏音量平衡（无需选区；要求「混音条件」显示可用，否则用 `action=none` 提醒先分离伴奏）。统一采用 `stems` 分轨混音：
- 可调 `mix.vocal_gain` 与 `mix.accomp_gain`（单位 dB，范围 -24..24）。

**8. 只回答 / 反问** `action=none`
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
            "name": "get_issues",
            "description": (
                "查看当前歌曲（或指定时间区间/类别）已检出的歌声问题：音高偏离、节奏抢拖拍、技巧瑕疵、气口齿音等。"
                "用户询问「有哪些问题 / 哪里唱跑调了」或需要精确按问题修复时调用。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {
                        "type": "string",
                        "enum": ["all", "pitch", "rhythm", "technique", "timbre"],
                        "description": "按类别过滤，默认 all",
                    },
                    "start": {"type": "number", "description": "可选时间起点（秒）"},
                    "end": {"type": "number", "description": "可选时间终点（秒）"},
                },
            },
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
                        "enum": ["lyric", "melody", "beautify", "technique", "stretch", "select", "trim", "separate", "mix", "none"],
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
                            "backend": {
                                "type": "string",
                                "enum": ["hifigan", "soulx"],
                                "description": "合成引擎：默认 hifigan（NSF-HiFiGAN，快速且不限时长），仅明确要求 SoulX 重唱时填 soulx（2–60s）",
                            },
                        },
                        "required": ["mode"],
                    },
                    "beautify": {
                        "type": "object",
                        "description": "action=beautify 时可选（不填默认修复全部未修问题）",
                        "properties": {
                            "category": {
                                "type": "string",
                                "enum": ["all", "pitch", "rhythm", "technique", "timbre"],
                                "description": "按类别修复：all / pitch / rhythm / technique / timbre",
                            },
                            "issue_ids": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "可选：精确指定要修复/撤销的问题 ID 列表",
                            },
                            "revert": {
                                "type": "boolean",
                                "description": "true 表示撤销修复，默认 false",
                            },
                        },
                    },
                    "technique": {
                        "type": "object",
                        "description": "action=technique 时必填：对选中片段施加歌唱技巧处理",
                        "properties": {
                            "technique": {
                                "type": "string",
                                "enum": ["vibrato", "glissando", "pitch_stabilize", "onset", "breath", "sibilance"],
                                "description": "技巧类型：vibrato/glissando/pitch_stabilize/onset/breath/sibilance",
                            },
                            "mode": {
                                "type": "string",
                                "description": "子模式：vibrato(add/reduce)、glissando(up/down/smooth)、pitch_stabilize(stabilize)、onset(soft/punch)、breath(reduce/boost)、sibilance(deess)",
                            },
                            "strength": {
                                "type": "number",
                                "description": "处理强度 0.05..1.0（默认 0.65）",
                            },
                            "rate_hz": {
                                "type": "number",
                                "description": "颤音频率 3.0..8.5 Hz（默认 5.4，仅 vibrato/add 生效）",
                            },
                            "semitones": {
                                "type": "number",
                                "description": "滑音幅度 0.3..5.0 半音（默认 1.8，仅 glissando 生效）",
                            },
                        },
                        "required": ["technique"],
                    },
                    "stretch": {
                        "type": "object",
                        "description": "action=stretch 时必填：WSOLA 伸缩选中字/片段时长（多唱/少唱几拍）",
                        "properties": {
                            "delta_beats": {
                                "type": "number",
                                "description": "增减拍数（正数拉长、负数缩短，如 1.0 / 0.5 / -0.5）",
                            },
                            "delta_sec": {
                                "type": "number",
                                "description": "可选：直接指定增减秒数（不填时按 delta_beats 和歌曲 BPM 自动换算）",
                            },
                            "sync_accompaniment": {
                                "type": "boolean",
                                "description": "是否对伴奏对应区间同步做 WSOLA 伸缩，默认 true",
                            },
                            "protect_consonant": {
                                "type": "boolean",
                                "description": "单字拉长时是否保护字头辅音原速，默认 true",
                            },
                            "word_text": {
                                "type": "string",
                                "description": "可选：被伸缩的单字文本",
                            },
                        },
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
                        "description": "action=mix 时可选（统一 stems 模式调节人声与伴奏增益）",
                        "properties": {
                            "vocal_gain": {
                                "type": "number",
                                "description": "人声增益（dB，-24..24，默认 0）",
                            },
                            "accomp_gain": {
                                "type": "number",
                                "description": "伴奏增益（dB，-24..24，默认 0）",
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
    "get_issues": "查看检测出的歌声问题",
}
