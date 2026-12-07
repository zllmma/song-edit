"""把模型给的参数整理成「表单计划」，顺手挡住填进去也生成不出来的情况。

Phase A 不执行、不验证结果，所以这里的职责只有一件事：**在用户点「生成」
之前把能提前发现的错误顶回去**，让模型当场改了重来。典型的三类：

- 新词句数和原词对不上（CLI 会直接拒绝，YingMusic 对齐会乱）
- notes 个数既不等于音节数、也不等于音符槽数（后端只会抛一大段模板）
- 移调 0 半音（等于没改，模型偶尔会这么填）

message 一律面向模型，要求「照着改就能过」，不说废话。
"""
from __future__ import annotations

import math
from typing import Any

ACTIONS = ("lyric", "melody", "beautify", "technique", "stretch", "select", "trim", "separate", "mix", "none")
MELODY_MODES = ("transpose", "invert", "retrograde", "notes")
MELODY_BACKENDS = ("hifigan", "soulx")
BEAUTIFY_CATEGORIES = ("all", "pitch", "rhythm", "technique", "timbre")
TECHNIQUE_MODES: dict[str, tuple[str, ...]] = {
    "vibrato": ("add", "reduce"),
    "glissando": ("up", "down", "smooth"),
    "pitch_stabilize": ("stabilize",),
    "onset": ("soft", "punch"),
    "breath": ("reduce", "boost"),
    "sibilance": ("deess",),
}
MIX_MODES = ("stems", "delta")
TRIM_THRESHOLDS = (-40, -32, -48)
MAX_SEMITONES = 24
MAX_GAIN_DB = 24.0

# 和 melody.HARD_LO / HARD_HI 一致；超出这个范围的音高上游模型唱不出来
HARD_LO, HARD_HI = 24, 96


class PlanError(ValueError):
    """计划不合法。message 会原样回给模型。"""


def _as_float(value: Any, what: str) -> float:
    if isinstance(value, bool):
        raise PlanError(f"{what} 要数字，收到布尔值")
    try:
        v = float(value)
    except (TypeError, ValueError) as exc:
        raise PlanError(f"{what} 要数字，收到 {value!r}") from exc
    if not math.isfinite(v):
        raise PlanError(f"{what} 不能是 NaN 或无穷大")
    return v


def _parse_interval(value: Any, duration_s: float | None = None) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise PlanError("interval 必须是 [start, end] 两个数字（秒）")
    s = _as_float(value[0], "interval[0]")
    e = _as_float(value[1], "interval[1]")
    if s < 0 or e <= s:
        raise PlanError(f"interval 不合法：起点 {s:.2f}s 必须 >= 0 且小于终点 {e:.2f}s")
    if duration_s is not None:
        if s >= duration_s:
            raise PlanError(f"interval 起点 {s:.2f}s 超出音频总长 {duration_s:.2f}s")
        if e > duration_s + 0.05:
            raise PlanError(f"interval 终点 {e:.2f}s 超出音频总长 {duration_s:.2f}s")
        e = min(e, float(duration_s))
    return [round(s, 3), round(e, 3)]


def _normalize_trim(raw: dict) -> dict[str, int]:
    trim = raw.get("trim")
    if trim is None:
        return {"threshold_db": -40}
    if not isinstance(trim, dict):
        raise PlanError("trim 要给对象：{threshold_db: -40/-32/-48}")
    thr = trim.get("threshold_db", -40)
    val = _as_int(thr, "trim.threshold_db") if isinstance(thr, (int, str, bool)) else int(round(_as_float(thr, "trim.threshold_db")))
    if val not in TRIM_THRESHOLDS:
        raise PlanError(f"trim.threshold_db 必须是 {TRIM_THRESHOLDS} 之一，收到 {val}")
    return {"threshold_db": val}


def _normalize_separate(raw: dict) -> dict[str, Any]:
    sep = raw.get("separate")
    if sep is None:
        return {"out_dir": None}
    if not isinstance(sep, dict):
        raise PlanError("separate 要给对象：{out_dir: ...}")
    out_dir = str(sep.get("out_dir") or "").strip() or None
    return {"out_dir": out_dir}


def _normalize_mix(raw: dict, can_mix: bool) -> dict[str, Any]:
    if not can_mix:
        raise PlanError(
            "当前还没有可混音的编辑产物，请先改词或改旋律，或从历史打开一条编辑记录。"
            "请改用 action=none 告知用户。"
        )
    mix = raw.get("mix")
    if mix is None:
        return {"mode": "stems", "vocal_gain": 0.0, "accomp_gain": 0.0}
    if not isinstance(mix, dict):
        raise PlanError("mix 要给对象：{mode: 'stems'|'delta', vocal_gain: 0, accomp_gain: 0}")
    mode = str(mix.get("mode") or "stems").strip()
    if mode not in MIX_MODES:
        raise PlanError(f"mix.mode 必须是 {MIX_MODES} 之一，收到 {mode!r}")
    vg = _as_float(mix.get("vocal_gain", 0.0), "mix.vocal_gain")
    ag = _as_float(mix.get("accomp_gain", 0.0), "mix.accomp_gain")
    if abs(vg) > MAX_GAIN_DB or abs(ag) > MAX_GAIN_DB:
        raise PlanError(f"混音增益不能超过 ±{MAX_GAIN_DB:g} dB")
    return {"mode": mode, "vocal_gain": round(vg, 2), "accomp_gain": round(ag, 2)}


def _normalize_beautify(raw: dict) -> dict[str, Any]:
    b = raw.get("beautify")
    if b is None:
        return {"category": "all", "issue_ids": None, "revert": False}
    if not isinstance(b, dict):
        raise PlanError("beautify 要给对象：{category: 'all'|'pitch'|'rhythm'|'technique'|'timbre', issue_ids?: [...], revert?: false}")
    cat = str(b.get("category") or "all").strip().lower()
    if cat not in BEAUTIFY_CATEGORIES:
        raise PlanError(f"beautify.category 必须是 {BEAUTIFY_CATEGORIES} 之一，收到 {cat!r}")
    raw_ids = b.get("issue_ids")
    issue_ids: list[str] | None = None
    if raw_ids is not None:
        if not isinstance(raw_ids, (list, tuple)):
            raise PlanError("beautify.issue_ids 必须是字符串数组")
        issue_ids = [str(x).strip() for x in raw_ids if str(x).strip()]
    revert = b.get("revert", False)
    if not isinstance(revert, bool):
        raise PlanError(f"beautify.revert 必须是布尔值，收到 {revert!r}")
    return {"category": cat, "issue_ids": issue_ids, "revert": revert}


def _normalize_technique(raw: dict) -> dict[str, Any]:
    t = raw.get("technique")
    if not isinstance(t, dict):
        raise PlanError(
            "technique 要给对象：{technique: 'vibrato'|'glissando'|'pitch_stabilize'|'onset'|'breath'|'sibilance', "
            "mode?: ..., strength?: 0.05..1.0}"
        )
    tech = str(t.get("technique") or t.get("kind") or "").strip().lower()
    if tech not in TECHNIQUE_MODES:
        raise PlanError(f"technique.technique 必须是 {tuple(TECHNIQUE_MODES)} 之一，收到 {tech!r}")
    allowed = TECHNIQUE_MODES[tech]
    mode = str(t.get("mode") or allowed[0]).strip().lower()
    if mode not in allowed:
        raise PlanError(f"技巧 {tech} 的 mode 必须是 {allowed} 之一，收到 {mode!r}")
    strength = _as_float(t.get("strength", 0.65), "technique.strength")
    if strength < 0.05 or strength > 1.0:
        raise PlanError(f"technique.strength 必须在 0.05..1.0 之间，收到 {strength}")
    rate_hz = _as_float(t.get("rate_hz", 5.4), "technique.rate_hz")
    if rate_hz < 3.0 or rate_hz > 8.5:
        raise PlanError(f"technique.rate_hz 必须在 3.0..8.5 Hz 之间，收到 {rate_hz}")
    semitones = _as_float(t.get("semitones", 1.8), "technique.semitones")
    if semitones < 0.3 or semitones > 5.0:
        raise PlanError(f"technique.semitones 必须在 0.3..5.0 半音之间，收到 {semitones}")
    return {
        "technique": tech,
        "mode": mode,
        "strength": round(strength, 3),
        "rate_hz": round(rate_hz, 2),
        "semitones": round(semitones, 2),
    }


def _normalize_stretch(raw: dict) -> dict[str, Any]:
    s = raw.get("stretch")
    if not isinstance(s, dict):
        raise PlanError(
            "stretch 要给对象：{delta_beats?: 数字, delta_sec?: 数字, sync_accompaniment?: true, word_text?: ...}"
        )
    raw_beats = s.get("delta_beats")
    raw_sec = s.get("delta_sec")
    if raw_beats is None and raw_sec is None:
        raise PlanError("stretch 必须提供 delta_beats（增减拍数）或 delta_sec（增减秒数）")
    delta_beats: float | None = None
    delta_sec: float | None = None
    if raw_beats is not None:
        delta_beats = _as_float(raw_beats, "stretch.delta_beats")
        if abs(delta_beats) < 0.05 or delta_beats < -8.0 or delta_beats > 16.0:
            raise PlanError(f"stretch.delta_beats 必须在 [-8, 16] 且非 0，收到 {delta_beats}")
    if raw_sec is not None:
        delta_sec = _as_float(raw_sec, "stretch.delta_sec")
        if abs(delta_sec) < 0.02 or delta_sec < -10.0 or delta_sec > 20.0:
            raise PlanError(f"stretch.delta_sec 必须在 [-10, 20] 且绝对值 >=0.02，收到 {delta_sec}")
    sync_acc = s.get("sync_accompaniment", True)
    if not isinstance(sync_acc, bool):
        raise PlanError(f"stretch.sync_accompaniment 必须是布尔值，收到 {sync_acc!r}")
    protect = s.get("protect_consonant", True)
    if not isinstance(protect, bool):
        raise PlanError(f"stretch.protect_consonant 必须是布尔值，收到 {protect!r}")
    word_text = str(s.get("word_text") or "").strip() or None
    return {
        "delta_beats": round(delta_beats, 3) if delta_beats is not None else None,
        "delta_sec": round(delta_sec, 4) if delta_sec is not None else None,
        "sync_accompaniment": sync_acc,
        "protect_consonant": protect,
        "word_text": word_text,
    }


def _lines(value: Any) -> list[str]:
    """把「每行一句」的几种写法统一成 list[str]。

    模型有时候给数组，有时候给一个带换行的字符串，还有时候句子里带 `|`
    （CLI 用 `|` 拼句子）。这里一并接受，省得为了格式反复来回。
    """
    if value is None:
        return []
    if isinstance(value, str):
        parts = value.replace("|", "\n").splitlines()
    elif isinstance(value, (list, tuple)):
        parts = []
        for item in value:
            parts.extend(str(item).replace("|", "\n").splitlines())
    else:
        raise PlanError(f"句子必须是数组，收到 {type(value).__name__}")
    return [p.strip() for p in parts if p and p.strip()]


def _as_int(value: Any, what: str) -> int:
    if isinstance(value, bool):                       # bool 是 int 的子类，别放过去
        raise PlanError(f"{what} 要整数，收到布尔值")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        return int(value.strip())
    raise PlanError(f"{what} 要整数，收到 {value!r}")


def _normalize_lyric(raw: dict, transcript: list[str] | None) -> dict:
    lyric = raw.get("lyric") or {}
    if not isinstance(lyric, dict):
        raise PlanError("lyric 要给对象：{ref: [...], gen: [...]}")

    gen = _lines(lyric.get("gen"))
    if not gen:
        raise PlanError("改词必须给 lyric.gen（新词），一行一句")

    ref = _lines(lyric.get("ref"))
    if not ref:
        # 原词让模型自己写等于让它编，必须来自 ASR 或用户
        if not transcript:
            raise PlanError(
                "还没有原词。先调用 get_lyrics 识别这段唱词，"
                "把返回的 lines 原样填进 lyric.ref；不要自己编原词。"
            )
        ref = list(transcript)

    if len(ref) != len(gen):
        raise PlanError(
            f"句数必须一致：原词 {len(ref)} 句，新词 {len(gen)} 句。"
            f"新词要么拆成 {len(ref)} 句，要么先确认原词是不是识别错了。"
        )
    return {"ref": ref, "gen": gen}


def _normalize_melody(raw: dict, score: dict | None) -> dict:
    melody = raw.get("melody") or {}
    if not isinstance(melody, dict):
        raise PlanError("melody 要给对象：{mode: ..., transpose/notes: ..., backend?: 'hifigan'|'soulx'}")

    mode = str(melody.get("mode") or "").strip()
    if mode not in MELODY_MODES:
        raise PlanError(f"melody.mode 必须是 {MELODY_MODES} 之一，收到 {mode!r}")

    backend_raw = melody.get("backend")
    backend: str | None = None
    if backend_raw is not None and str(backend_raw).strip():
        backend = str(backend_raw).strip().lower()
        if backend not in MELODY_BACKENDS:
            raise PlanError(f"melody.backend 必须是 {MELODY_BACKENDS} 之一，收到 {backend_raw!r}")

    def _pack(transpose_val: int | None, notes_val: list[int] | None) -> dict:
        out = {"mode": mode, "transpose": transpose_val, "notes": notes_val}
        if backend == "soulx":
            out["backend"] = backend
        return out

    if mode == "transpose":
        n = _as_int(melody.get("transpose"), "melody.transpose")
        if n == 0:
            raise PlanError("移调 0 半音等于没改，换个非 0 的整数")
        if abs(n) > MAX_SEMITONES:
            raise PlanError(f"移调 {n:+d} 半音超出 ±{MAX_SEMITONES}，模型唱不出来")
        return _pack(n, None)

    if mode == "notes":
        values = melody.get("notes")
        if not isinstance(values, (list, tuple)) or not values:
            raise PlanError("melody.notes 要给音高数组，比如 [62, 64, 65]")
        notes = [_as_int(v, "melody.notes 里的音高") for v in values]

        if score is None:
            raise PlanError(
                "要逐音符指定音高，必须先调用 get_score 拿到音符槽，"
                "再照着返回的 slot_pitches 改。"
            )
        n_syl = int(score.get("n_syllables") or 0)
        n_slot = int(score.get("n_slots") or 0)
        if len(notes) not in (n_syl, n_slot):
            template = " ".join(str(p) for p in _slot_pitches(score))
            raise PlanError(
                f"notes 个数不对：这段 {n_syl} 个音节 / {n_slot} 个音符槽，"
                f"你给了 {len(notes)} 个。\n"
                f"  给 {n_slot} 个 = 逐个音符槽（可写转音）\n"
                f"  给 {n_syl} 个 = 逐音节（转音沿用原唱）\n"
                f"  现有音符槽是：{template}"
            )
        _check_range(notes)
        return _pack(None, notes)

    return _pack(None, None)


def _slot_pitches(score: dict) -> list[int]:
    """音符槽的现有音高，直接来自 dry-run 的 slots（界面也是按这个画柱子的）。"""
    return [int(row["orig"]) for row in (score.get("slots") or []) if row.get("orig", 0) > 0]


def _check_range(pitches: list[int]) -> None:
    if not pitches:
        return
    lo, hi = min(pitches), max(pitches)
    if lo < HARD_LO or hi > HARD_HI:
        raise PlanError(
            f"音高 {lo}–{hi} 超出 MIDI 合理范围 {HARD_LO}–{HARD_HI}，"
            "生成会直接失败。整体挪回去再改。"
        )


def normalize(
    raw: dict,
    *,
    score: dict | None = None,
    transcript: list[str] | None = None,
    interval: tuple[float, float] | list[float] | None = None,
    duration_s: float | None = None,
    can_mix: bool = True,
    require_interval: bool = False,
) -> dict:
    """校验并规整模型给的 submit_plan 参数。

    Args:
        raw: 模型传进来的原始参数。
        score: dry-run 的谱面 manifest；改旋律时应该已经拿到。
        transcript: 已识别的原词（自动识别工具的结果）。
        interval: 当前选中的区间 [start, end]。
        duration_s: 当前音频总时长（用于区间越界校验）。
        can_mix: 界面当前是否有可混音的编辑产物。
        require_interval: 为 True 时，lyric/melody 必须有明确区间。

    Returns:
        可以直接 JSON 给前端的计划。

    Raises:
        PlanError: 参数不能用，消息直接回给模型。
    """
    if not isinstance(raw, dict):
        raise PlanError("submit_plan 的参数必须是对象")

    action = str(raw.get("action") or "").strip()
    if action not in ACTIONS:
        raise PlanError(f"action 必须是 {ACTIONS} 之一，收到 {action!r}")

    say = str(raw.get("say") or "").strip()
    if not say:
        raise PlanError("say 不能为空：用一句话告诉用户你改了什么")

    resolved_interval: list[float] | None = None
    if raw.get("interval") is not None:
        resolved_interval = _parse_interval(raw.get("interval"), duration_s)
    elif interval is not None:
        resolved_interval = _parse_interval(interval, duration_s)

    execute_raw = raw.get("execute")
    if action in ("none", "select"):
        execute = False
    elif execute_raw is None:
        execute = True
    elif isinstance(execute_raw, bool):
        execute = execute_raw
    else:
        raise PlanError(f"execute 必须是布尔值 true/false，收到 {execute_raw!r}")

    plan: dict[str, Any] = {
        "action": action,
        "say": say,
        "execute": execute,
        "interval": resolved_interval,
        "lyric": None,
        "melody": None,
        "beautify": None,
        "technique": None,
        "stretch": None,
        "trim": None,
        "separate": None,
        "mix": None,
        "warnings": [],
    }

    if action == "lyric":
        if resolved_interval is None:
            if require_interval:
                raise PlanError(
                    "还没有选中区间。先调 get_timeline 查找歌词位置并调 set_interval 选中 2–15 秒区间，"
                    "或在 submit_plan 里带上 interval: [start, end]。"
                )
        else:
            span = resolved_interval[1] - resolved_interval[0]
            if span < 2.0 or span > 15.0:
                raise PlanError(
                    f"改词的区间必须在 2–15 秒内，当前选中 {span:.2f}s"
                    f"（{resolved_interval[0]:.2f}–{resolved_interval[1]:.2f}s），请调整 interval。"
                )
        plan["lyric"] = _normalize_lyric(raw, transcript)

    elif action == "melody":
        plan["melody"] = _normalize_melody(raw, score)
        mel = plan["melody"]
        req_backend = str(mel.get("backend") or "hifigan")
        if resolved_interval is None:
            if require_interval:
                raise PlanError(
                    "还没有选中区间。先调 get_timeline 查找歌词位置并调 set_interval 选中区间，"
                    "或在 submit_plan 里带上 interval: [start, end]。"
                )
        else:
            span = resolved_interval[1] - resolved_interval[0]
            if req_backend == "soulx":
                if span < 2.0 or span > 60.0:
                    raise PlanError(
                        f"SoulX 引擎的改旋律区间必须在 2–60 秒内，当前选中 {span:.2f}s"
                        f"（{resolved_interval[0]:.2f}–{resolved_interval[1]:.2f}s），请调整 interval 或使用默认 HiFiGAN 引擎。"
                    )
            else:
                if span < 0.08:
                    raise PlanError(
                        f"改旋律区间至少需要 0.08 秒，当前选中 {span:.2f}s，请扩大 interval。"
                    )
        new_pitches = _result_pitches(mel, score)
        if new_pitches:
            lo, hi = min(new_pitches), max(new_pitches)
            if lo < HARD_LO or hi > HARD_HI:
                # 不挡住：CLI 那边有更准的音域检查，这里只提醒
                plan["warnings"].append(
                    f"新音高 {lo}–{hi} 接近 MIDI 边界，生成可能失败"
                )

    elif action == "beautify":
        plan["beautify"] = _normalize_beautify(raw)

    elif action == "technique":
        if resolved_interval is None or (resolved_interval[1] - resolved_interval[0]) < 0.05:
            raise PlanError("action=technique 需要先有选中区间（先调 get_timeline/set_interval 或传入 interval）")
        if (resolved_interval[1] - resolved_interval[0]) > 60.0:
            raise PlanError("单次技巧处理选区不能超过 60 秒，请缩小区间")
        plan["technique"] = _normalize_technique(raw)

    elif action == "stretch":
        if resolved_interval is None or (resolved_interval[1] - resolved_interval[0]) < 0.05:
            raise PlanError("action=stretch 需要先有选中区间（单个字或片段的 [start, end]）")
        if (resolved_interval[1] - resolved_interval[0]) > 30.0:
            raise PlanError("单次节拍伸缩选区不能超过 30 秒，请定位到具体字或短句")
        plan["stretch"] = _normalize_stretch(raw)

    elif action == "select":
        if resolved_interval is None or (resolved_interval[1] - resolved_interval[0]) < 0.05:
            raise PlanError("action=select 必须先通过 set_interval 或 interval 参数指定合法区间")

    elif action == "trim":
        if resolved_interval is None or (resolved_interval[1] - resolved_interval[0]) < 0.05:
            raise PlanError("action=trim 需要先有选中区间（先调 set_interval 或传入 interval）")
        plan["trim"] = _normalize_trim(raw)

    elif action == "separate":
        plan["separate"] = _normalize_separate(raw)

    elif action == "mix":
        plan["mix"] = _normalize_mix(raw, can_mix)

    return plan


def _result_pitches(melody: dict, score: dict | None) -> list[int]:
    """算一下改完之后大概是什么音高，只用来给提醒。"""
    if melody["mode"] == "notes":
        return list(melody["notes"] or [])
    if melody["mode"] == "transpose" and score is not None:
        n = melody["transpose"]
        return [p + n for p in _slot_pitches(score)]
    return []
