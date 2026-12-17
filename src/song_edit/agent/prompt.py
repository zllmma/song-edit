"""给模型的说明书：能做什么、不能做什么、以及三个工具的契约。

提示词只讲**这一段**的编辑语义，不讲 song-edit 的实现细节——模型不需要
知道 SoulX 怎么跑，只需要知道「四种旋律操作各是什么」和「新词句数必须
和原词一样」。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .. import arrange as arrange_mod
from .. import midi_synth
from .plan import STEP_ACTIONS
from . import profile as profile_mod
from .recipes import RECIPES, recipes_prompt_lines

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

## 歌曲乐理画像
{profile_lines}

## 语义修音配方（action=recipe，秒级可回退）
当用户表达「太直 / 更抒情 / 更有爆发力 / 干净一点 / 别抖 / 更贴耳 / 自然收尾」等主观听感意图时，优先挑一个配方（可通过 `recipe.intensity` 0.3..1.5 微调轻重，默认 1.0），或放进复合计划的一步：
{recipe_lines}

## 复合多步编辑（action=multi，最多 6 步）
当用户一句话里包含**多个修改需求**（例如「先把某句去齿音，再把最后一个字拉长半拍并升高两个半音」「分别改第 2 句和第 5 句」）时，用 `action=multi` 提交有序 `steps` 数组，后台会在同一条操作历史中原子执行。
- 每一项含 `action`（可选 `lyric` / `melody` / `technique` / `stretch` / `beautify` / `recipe` / `mix`）和各自参数及 `interval`。
- 多处 `stretch` 只要区间不重叠即可并列写入（系统会自动从后往前安全处理）；但不能在同一选区叠加相互覆盖的大改。

## 怎么自动找词与选区
如果当前还没选区，或用户想改**另一句歌词 / 指定时间段**：
1. 用户给了具体秒数（如「把 70 到 80 秒升三度」）：直接调 `set_interval(start, end)`（或在 `submit_plan` 里带 `interval`）。
2. 用户只说了歌词内容或位置（如「把『我愿变成童话里』那句改成…」「选中最后两句」）：先调 `get_timeline(query=...)` 拿整首带时间轴的歌词句表，找到起止秒数后调 `set_interval(start, end)` 定位。
3. 改词要求区间时长在 **2–15 秒** 之间；改旋律中 `transpose`/`notes` 默认走 NSF-HiFiGAN（不限时长），`invert`（轮廓反转）/`retrograde`（音高倒序）及显式选 SoulX 引擎默认走 SoulX 重唱（限制 **2–60 秒**）。`set_interval` 会顺手返回该区间的 `lines`，若已足够准确可直接用来填 `lyric.ref`，无需再重复 `get_lyrics`。

## 十种操作（submit_plan.action）

**1. 改词** `action=lyric`（需 2–15s 区间）
保旋律换歌词。需要 `lyric.ref` 和 `lyric.gen`，都按句子拆行，**句数必须一样多**。
- 原词必须来自 `get_lyrics` 或 `set_interval` 返回的词轴句子，不要自己编。
- 用户没给新词内容时，用 `action=none` 反问一句要改成什么。

**2. 改旋律** `action=melody`（移调/指定音符默认 NSF-HiFiGAN；轮廓反转/倒序默认 SoulX 重唱，2–60s）
保歌词换旋律。四种 mode：
- `transpose`：整体移调 n 个半音（-24..24 非 0；常用 ±1..±5，八度 ±12）。
- `invert`：轮廓反转，以中位音高为轴镜像（默认走 SoulX 重唱，需 2–60s 区间）。
- `retrograde`：音高倒序，节奏与字位置不动（默认走 SoulX 重唱，需 2–60s 区间）。
- `notes`：逐音符槽指定 MIDI 音高，**必须**先调 `get_score`，个数等于 `n_slots` 或 `n_syllables`。
- `backend`（可选）：`transpose`/`notes` 默认 `"hifigan"`，`invert`/`retrograde` 默认 `"soulx"`（2–60s）；也可按需显式指定 `"hifigan"` 或 `"soulx"`。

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

**6. 只选中区间** `action=select`
用户只想在波形上定位/圈出某句或某段（如「帮我选中『童话里』那句」），不改词也不改旋律。

**7. 去首尾静音** `action=trim`
裁剪当前选区两端的静音，贴紧实际发声。可选 `trim.threshold_db`：`-40`（标准，默认）/ `-32`（严格）/ `-48`（宽松）。

**8. 分离人声与伴奏** `action=separate`
把整首混音拆成 `vocals.wav` 和 `accompaniment.wav`（无需选区）。

**9. 调整混音音量 / 导出** `action=mix`
调整人声与伴奏音量平衡（无需选区；要求「混音条件」显示可用，否则用 `action=none` 提醒先分离伴奏）。统一采用 `stems` 分轨混音：
- 可调 `mix.vocal_gain` 与 `mix.accomp_gain`（单位 dB，范围 -24..24）。

**10. 只回答 / 反问** `action=none`
信息不够、和当前音频无关、或只是提问建议时使用。

**11. 语义配方** `action=recipe`（需 0.05–60s 选区）
用 `recipe: {{name, intensity?}}` 套用上面列出的预设技巧组合。

**12. 复合多步编辑** `action=multi`
传入 `steps: [...]`（1–6 步），原子完成一串编辑并记为一条操作历史。

**13. 端到端伴奏生成 / 局部重编（MIDI-SAG，主力推荐）** `action=arrange_generate`（支持选区局部重编或全曲生成，>47s 自动分段续写）
当用户想**重新编配伴奏、给纯人声/清唱配伴奏、按修改后的和弦重新生成伴奏、或做大幅风格改写**（如「用流行抒情钢琴弦乐重编这段伴奏」「把副歌改成摇滚乐队风」「把这几小节和弦改成暗黑小调并重新编曲」）时，**优先使用此操作**：
- `arrange_generate.preset`：可选风格预设 `pop_ballad`（流行抒情）/ `jazz_lounge`（爵士抒情）/ `pop_rock`（流行摇滚）/ `cinematic_strings`（电影管弦）/ `acoustic_folk`（清新民谣）/ `synth_pop`（梦幻电子）。
- `arrange_generate.prompt`：英文编曲风格与乐器描述（结尾带 `instrumental only, no vocals`）；留空时自动用 `preset` 对应描述。
- `arrange_generate.use_prefix`：局部重编时是否参考选区前段伴奏保证音色连贯（默认 `true`）。
- `arrange_generate.snap_to_bars`：是否自动对齐到 Beat This! 强拍小节边界（默认 `true`）。
- `arrange_generate.chord_edits`：可选，同步修改局部和弦再生成，数组项 `{{start, end, chord}}`（如 `"C#m"`, `"A#m7"`, `"G#7"`）。

**14. 伴奏风格改色 / 音色润色（Stable Audio 3）** `action=arrange_restyle`（清唱或选区缺少有效伴奏时会先用 MIDI-SAG 配伴奏，再润色）
当用户想**保留原有编曲骨架与节拍，但换一种音色质感/风格润色**（如「把这段伴奏改色成温暖爵士风」「给伴奏叠加电影弦乐质感」「让伴奏更有模拟合成器氛围」）时使用：
- `arrange_restyle.preset` / `arrange_restyle.prompt`：目标风格预设或英文描述。
- `arrange_restyle.model`：`"medium"`（质量最高，默认，安全锁拍）或 `"small-music"`（极速预览）。
- `arrange_restyle.noise_level`：改色幅度 `0.15–0.75`，**默认 `0.45`**（`0.30–0.50` 为安全锁拍区，高于 `0.55` 可能导致轻微节拍偏移）。
- `arrange_restyle.snap_to_bars`：是否对齐强拍小节边界（默认 `true`）。

**15. 编辑和弦轨 / 自动配和弦（AccoMontage2）** `action=arrange_chords`
当用户只想**修改和弦走向或按人声自动重新配一套和弦**（暂不立刻合成音频）时使用：
- `arrange_chords.mode`：`"harmonize"`（按人声自动重配全曲和弦）或 `"edit"`（按 `segments: [{{start, end, chord}}]` 修改指定时间段的和弦）。
- `arrange_chords.chord_style`：`POP_STANDARD` / `POP_COMPLEX` / `DARK` / `RANDB`（`harmonize` 时使用）。
- `arrange_chords.chords_per_bar`：`1` 或 `2`（每小节和弦数，默认 `1`）。
（提示：若用户要求「改和弦并且重编伴奏」，直接用 `action=arrange_generate` 并传入 `chord_edits` 一步完成。）

**16. 传统符号加轨（仅兜底，不优先）** `action=midi`
仅当用户明确要求「写自定义 MIDI 音符数组」时才使用；日常伴奏重编、换乐器、换风格一律优先用 `arrange_generate` 或 `arrange_restyle`。

## 规则
- 移调或逐音改旋律时注意参考上面的调性与和弦，尽量贴合调内音或告知可能离调。
- say 是给用户看的一句话，40 字以内，说结论不说内部字段名。
- 定下来就调用 `submit_plan`，不要用纯文字描述参数。"""


def system_prompt(
    *,
    path: str | Path,
    start: float | None = None,
    end: float | None = None,
    duration_s: float | None = None,
    can_mix: bool = False,
    profile: dict[str, Any] | None = None,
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
    prof_lines = "\n".join(profile_mod.profile_prompt_lines(profile, start, end))
    rec_lines = "\n".join(recipes_prompt_lines())
    return SYSTEM_TEMPLATE.format(
        path=str(path),
        duration_line=duration_line,
        selection_line=selection_line,
        mix_line=mix_line,
        profile_lines=prof_lines,
        recipe_lines=rec_lines,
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
            "name": "get_music_profile",
            "description": "获取歌曲乐理画像（调性、BPM、拍号、人声音域以及指定时间段内的伴奏和弦进行）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "number", "description": "可选起点秒数"},
                    "end": {"type": "number", "description": "可选终点秒数"},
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
                        "enum": [
                            "lyric", "melody", "beautify", "technique", "stretch",
                            "arrange_generate", "arrange_restyle", "arrange_chords",
                            "midi", "recipe", "multi", "select", "trim", "separate", "mix", "none",
                        ],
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
                                "description": "合成引擎：transpose/notes 默认 hifigan，invert/retrograde 默认 soulx（2–60s）；也可按需显式覆盖",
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
                    "arrange_generate": {
                        "type": "object",
                        "description": "action=arrange_generate 时必填：MIDI-SAG 端到端伴奏生成/局部重编（人声+和弦+拍点驱动，支持全曲与局部）",
                        "properties": {
                            "preset": {
                                "type": "string",
                                "enum": [p["id"] for p in arrange_mod.ARRANGE_STYLE_PRESETS],
                                "description": "预设编曲风格 ID",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "自定义英文编曲描述（建议以 instrumental only, no vocals 结尾）",
                            },
                            "use_prefix": {
                                "type": "boolean",
                                "description": "局部重编时是否参考左侧前段伴奏保持音色连贯，默认 true",
                            },
                            "snap_to_bars": {
                                "type": "boolean",
                                "description": "是否自动对齐强拍小节边界，默认 true",
                            },
                            "seed": {
                                "type": "integer",
                                "description": "随机种子，默认 42",
                            },
                            "chord_edits": {
                                "type": "array",
                                "description": "可选：生成前先修改指定时间段的和弦 [{start, end, chord}]",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "start": {"type": "number"},
                                        "end": {"type": "number"},
                                        "chord": {"type": "string"},
                                    },
                                    "required": ["start", "end", "chord"],
                                },
                            },
                        },
                    },
                    "arrange_restyle": {
                        "type": "object",
                        "description": "action=arrange_restyle 时必填：Stable Audio 3 伴奏风格改色/音色润色（缺少伴奏时自动先配伴奏）",
                        "properties": {
                            "preset": {
                                "type": "string",
                                "enum": [p["id"] for p in arrange_mod.ARRANGE_STYLE_PRESETS],
                                "description": "目标风格预设 ID",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "自定义英文风格描述",
                            },
                            "model": {
                                "type": "string",
                                "enum": ["medium", "small-music"],
                                "description": "medium（质量最高，默认）或 small-music（极速）",
                            },
                            "noise_level": {
                                "type": "number",
                                "description": "改色幅度 0.15..0.75，默认 0.45（0.30..0.50 安全锁拍）",
                            },
                            "snap_to_bars": {
                                "type": "boolean",
                                "description": "是否自动对齐强拍小节边界，默认 true",
                            },
                            "seed": {
                                "type": "integer",
                                "description": "随机种子，默认 42",
                            },
                        },
                    },
                    "arrange_chords": {
                        "type": "object",
                        "description": "action=arrange_chords 时必填：编辑和弦轨或按人声自动配和弦",
                        "properties": {
                            "mode": {
                                "type": "string",
                                "enum": ["harmonize", "edit"],
                                "description": "harmonize=按人声自动配和弦，edit=修改指定区间和弦",
                            },
                            "chord_style": {
                                "type": "string",
                                "enum": [p["id"] for p in arrange_mod.CHORD_STYLE_PRESETS],
                                "description": "自动配和弦风格（harmonize 时使用）",
                            },
                            "chords_per_bar": {
                                "type": "integer",
                                "enum": [1, 2],
                                "description": "每小节和弦数，1 或 2",
                            },
                            "segments": {
                                "type": "array",
                                "description": "mode=edit 时必填：[{start, end, chord}]",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "start": {"type": "number"},
                                        "end": {"type": "number"},
                                        "chord": {"type": "string"},
                                    },
                                    "required": ["start", "end", "chord"],
                                },
                            },
                        },
                    },
                    "midi": {
                        "type": "object",
                        "description": "action=midi 时必填：符号级伴奏 MIDI 编配与渲染融合",
                        "properties": {
                            "instrument": {
                                "type": "string",
                                "enum": list(midi_synth.INSTRUMENTS),
                                "description": "乐器音色：piano/epiano/strings/bass/guitar/eguitar_clean/eguitar_dist/drums",
                            },
                            "pattern": {
                                "type": "string",
                                "enum": list(midi_synth.PATTERNS),
                                "description": "按歌曲和弦自动编配的织体模板",
                            },
                            "notes": {
                                "type": "array",
                                "description": "自定义音符数组 [{start, end, midi, velocity?}]",
                                "items": {"type": "object"},
                            },
                            "blend_mode": {
                                "type": "string",
                                "enum": list(midi_synth.BLEND_MODES),
                                "description": "layer=叠加新轨(默认) / replace_region=局部替换 / replace_stem=整轨替换",
                            },
                            "gain_db": {
                                "type": "number",
                                "description": "新乐器音量增益 dB（-24..12，默认 -3）",
                            },
                            "reverb": {
                                "type": "number",
                                "description": "混响融合强度 0..1（默认 0.2）",
                            },
                            "stem_id": {
                                "type": "string",
                                "description": "可选：仅在只替换某条特定原分轨（保留其他伴奏）时填被替换的原分轨名（如 piano/bass）；替换整段伴奏时留空",
                            },
                        },
                    },
                    "recipe": {
                        "type": "object",
                        "description": "action=recipe 时必填：套用语义修音配方",
                        "properties": {
                            "name": {
                                "type": "string",
                                "enum": list(RECIPES),
                                "description": "配方名称",
                            },
                            "intensity": {
                                "type": "number",
                                "description": "整体轻重系数 0.3..1.5（默认 1.0）",
                            },
                        },
                        "required": ["name"],
                    },
                    "steps": {
                        "type": "array",
                        "description": "action=multi 时必填（1–6 步）：依次原子执行的编辑步骤列表",
                        "minItems": 1,
                        "maxItems": 6,
                        "items": {
                            "type": "object",
                            "properties": {
                                "action": {
                                    "type": "string",
                                    "enum": list(STEP_ACTIONS),
                                },
                                "interval": {
                                    "type": "array",
                                    "items": {"type": "number"},
                                    "minItems": 2,
                                    "maxItems": 2,
                                },
                                "lyric": {"type": "object"},
                                "melody": {"type": "object"},
                                "technique": {"type": "object"},
                                "stretch": {"type": "object"},
                                "arrange_generate": {
                        "type": "object",
                        "description": "action=arrange_generate 时必填：MIDI-SAG 端到端伴奏生成/局部重编（人声+和弦+拍点驱动，支持全曲与局部）",
                        "properties": {
                            "preset": {
                                "type": "string",
                                "enum": [p["id"] for p in arrange_mod.ARRANGE_STYLE_PRESETS],
                                "description": "预设编曲风格 ID",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "自定义英文编曲描述（建议以 instrumental only, no vocals 结尾）",
                            },
                            "use_prefix": {
                                "type": "boolean",
                                "description": "局部重编时是否参考左侧前段伴奏保持音色连贯，默认 true",
                            },
                            "snap_to_bars": {
                                "type": "boolean",
                                "description": "是否自动对齐强拍小节边界，默认 true",
                            },
                            "seed": {
                                "type": "integer",
                                "description": "随机种子，默认 42",
                            },
                            "chord_edits": {
                                "type": "array",
                                "description": "可选：生成前先修改指定时间段的和弦 [{start, end, chord}]",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "start": {"type": "number"},
                                        "end": {"type": "number"},
                                        "chord": {"type": "string"},
                                    },
                                    "required": ["start", "end", "chord"],
                                },
                            },
                        },
                    },
                    "arrange_restyle": {
                        "type": "object",
                        "description": "action=arrange_restyle 时必填：Stable Audio 3 伴奏风格改色/音色润色（缺少伴奏时自动先配伴奏）",
                        "properties": {
                            "preset": {
                                "type": "string",
                                "enum": [p["id"] for p in arrange_mod.ARRANGE_STYLE_PRESETS],
                                "description": "目标风格预设 ID",
                            },
                            "prompt": {
                                "type": "string",
                                "description": "自定义英文风格描述",
                            },
                            "model": {
                                "type": "string",
                                "enum": ["medium", "small-music"],
                                "description": "medium（质量最高，默认）或 small-music（极速）",
                            },
                            "noise_level": {
                                "type": "number",
                                "description": "改色幅度 0.15..0.75，默认 0.45（0.30..0.50 安全锁拍）",
                            },
                            "snap_to_bars": {
                                "type": "boolean",
                                "description": "是否自动对齐强拍小节边界，默认 true",
                            },
                            "seed": {
                                "type": "integer",
                                "description": "随机种子，默认 42",
                            },
                        },
                    },
                    "arrange_chords": {
                        "type": "object",
                        "description": "action=arrange_chords 时必填：编辑和弦轨或按人声自动配和弦",
                        "properties": {
                            "mode": {
                                "type": "string",
                                "enum": ["harmonize", "edit"],
                                "description": "harmonize=按人声自动配和弦，edit=修改指定区间和弦",
                            },
                            "chord_style": {
                                "type": "string",
                                "enum": [p["id"] for p in arrange_mod.CHORD_STYLE_PRESETS],
                                "description": "自动配和弦风格（harmonize 时使用）",
                            },
                            "chords_per_bar": {
                                "type": "integer",
                                "enum": [1, 2],
                                "description": "每小节和弦数，1 或 2",
                            },
                            "segments": {
                                "type": "array",
                                "description": "mode=edit 时必填：[{start, end, chord}]",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "start": {"type": "number"},
                                        "end": {"type": "number"},
                                        "chord": {"type": "string"},
                                    },
                                    "required": ["start", "end", "chord"],
                                },
                            },
                        },
                    },
                    "midi": {"type": "object"},
                                "beautify": {"type": "object"},
                                "recipe": {"type": "object"},
                                "mix": {"type": "object"},
                            },
                            "required": ["action"],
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
    "get_music_profile": "查看歌曲调性与和弦",
}
