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
from typing import Any, Callable

from .. import arrange as arrange_mod
from .. import midi_synth
from . import profile as profile_mod
from .recipes import RecipeError, expand_recipe, recipe_label

ACTIONS = (
    "lyric", "melody", "beautify", "technique", "stretch", "midi",
    "arrange_generate", "arrange_restyle", "arrange_chords",
    "recipe", "multi", "select", "trim", "separate", "mix", "none",
)
# 多步计划里允许出现的动作；recipe 会在校验时展开成若干 technique
STEP_ACTIONS = ("lyric", "melody", "technique", "stretch", "midi", "beautify", "recipe", "mix")
MAX_STEPS = 6            # 模型最多写几步
MAX_EXPANDED_STEPS = 10  # 配方展开后的总步数上限
TECH_LABELS: dict[tuple[str, str], str] = {
    ("vibrato", "add"): "添加颤音",
    ("vibrato", "reduce"): "减弱颤音",
    ("glissando", "up"): "上滑起音",
    ("glissando", "down"): "下滑收尾",
    ("glissando", "smooth"): "柔化滑音",
    ("pitch_stabilize", "stabilize"): "音准稳定",
    ("onset", "soft"): "柔和起音",
    ("onset", "punch"): "强化起音",
    ("breath", "reduce"): "压低气口",
    ("breath", "boost"): "增强气声",
    ("sibilance", "deess"): "齿音柔化",
}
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

    default_backend = "soulx" if mode in ("invert", "retrograde") else "hifigan"
    effective_backend = backend or default_backend

    def _pack(transpose_val: int | None, notes_val: list[int] | None) -> dict:
        out = {"mode": mode, "transpose": transpose_val, "notes": notes_val}
        if effective_backend == "soulx" or (backend == "hifigan" and default_backend == "soulx"):
            out["backend"] = effective_backend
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


def _normalize_midi(raw: dict, can_mix: bool) -> dict[str, Any]:
    if not can_mix:
        raise PlanError("当前歌曲还没有伴奏分轨，请先分离人声和伴奏，或改用 action=none 告知用户。")
    m = raw.get("midi")
    if not isinstance(m, dict):
        raise PlanError(
            "midi 要给对象：{instrument?: 'piano'|'epiano'|'strings'|'bass'|'guitar'|'eguitar_clean'|'eguitar_dist'|'drums', "
            "pattern?: ..., notes?: [...], blend_mode?: 'layer'|'replace_region'|'replace_stem', gain_db?: -3, reverb?: 0.2}"
        )

    pat_raw = m.get("pattern")
    pattern: str | None = None
    if pat_raw is not None and str(pat_raw).strip():
        pattern = str(pat_raw).strip().lower()
        if pattern not in midi_synth.PATTERNS:
            raise PlanError(f"midi.pattern 必须是 {tuple(midi_synth.PATTERNS)} 之一，收到 {pat_raw!r}")

    inst_raw = m.get("instrument")
    if inst_raw is not None and str(inst_raw).strip():
        inst = str(inst_raw).strip().lower()
        if inst not in midi_synth.INSTRUMENTS:
            raise PlanError(f"midi.instrument 必须是 {tuple(midi_synth.INSTRUMENTS)} 之一，收到 {inst_raw!r}")
    else:
        inst = midi_synth.resolve_instrument(None, pattern=pattern)

    blend_mode = str(m.get("blend_mode") or "layer").strip().lower()
    if blend_mode not in midi_synth.BLEND_MODES:
        raise PlanError(f"midi.blend_mode 必须是 {midi_synth.BLEND_MODES} 之一，收到 {blend_mode!r}")

    gain_db = _as_float(m.get("gain_db", -3.0), "midi.gain_db")
    if gain_db < -24.0 or gain_db > 12.0:
        raise PlanError(f"midi.gain_db 必须在 -24..12 dB 之间，收到 {gain_db}")

    reverb = _as_float(m.get("reverb", 0.2), "midi.reverb")
    if reverb < 0.0 or reverb > 1.0:
        raise PlanError(f"midi.reverb 必须在 0.0..1.0 之间，收到 {reverb}")

    stem_id = str(m.get("stem_id") or "").strip() or None

    raw_notes = m.get("notes")
    norm_notes: list[dict[str, Any]] | None = None
    if raw_notes is not None:
        if not isinstance(raw_notes, (list, tuple)):
            raise PlanError("midi.notes 必须是音符数组 [{start, end, midi, velocity?}, ...]")
        norm_notes = []
        for idx, row in enumerate(raw_notes):
            if not isinstance(row, dict):
                raise PlanError(f"midi.notes[{idx}] 必须是对象")
            ns = _as_float(row.get("start"), f"midi.notes[{idx}].start")
            ne = _as_float(row.get("end"), f"midi.notes[{idx}].end")
            if ns < 0 or ne <= ns:
                raise PlanError(f"midi.notes[{idx}] 时间不合法：start={ns}, end={ne}")
            pitch = _as_int(row.get("midi"), f"midi.notes[{idx}].midi")
            if pitch < 0 or pitch > 127:
                raise PlanError(f"midi.notes[{idx}].midi 必须在 0..127 之间，收到 {pitch}")
            vel = _as_int(row.get("velocity", 84), f"midi.notes[{idx}].velocity")
            if vel < 1 or vel > 127:
                raise PlanError(f"midi.notes[{idx}].velocity 必须在 1..127 之间，收到 {vel}")
            norm_notes.append({
                "start": round(ns, 4),
                "end": round(ne, 4),
                "midi": pitch,
                "velocity": vel,
            })

    if not pattern and not norm_notes:
        raise PlanError("midi 必须至少提供 pattern（按和弦自动编配织体）或 notes（音符数组）之一")

    return {
        "instrument": inst,
        "pattern": pattern,
        "notes": norm_notes,
        "stem_id": stem_id,
        "blend_mode": blend_mode,
        "gain_db": round(gain_db, 2),
        "reverb": round(reverb, 2),
    }


def _normalize_recipe(raw: dict) -> dict[str, Any]:
    rec = raw.get("recipe")
    if isinstance(rec, str):
        rec = {"name": rec}
    if not isinstance(rec, dict):
        raise PlanError("recipe 要给对象：{name: '配方名', intensity?: 0.3..1.5}")
    name = str(rec.get("name") or rec.get("kind") or "").strip().lower()
    intensity = rec.get("intensity", 1.0)
    try:
        expanded = expand_recipe(name, intensity)
    except RecipeError as exc:
        raise PlanError(str(exc)) from exc
    norm_techs = [_normalize_technique({"technique": t}) for t in expanded]
    return {
        "name": name,
        "label": recipe_label(name),
        "intensity": round(float(intensity), 2),
        "steps": norm_techs,
    }


_ARRANGE_PRESET_MAP = {p["id"]: p["prompt"] for p in arrange_mod.ARRANGE_STYLE_PRESETS}
_CHORD_STYLE_IDS = tuple(p["id"] for p in arrange_mod.CHORD_STYLE_PRESETS)


def _normalize_chord_edits(raw_edits: Any) -> list[dict[str, Any]]:
    if raw_edits is None:
        return []
    if not isinstance(raw_edits, list):
        raise PlanError("chord_edits 必须是数组：[{start, end, chord}, ...]")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(raw_edits):
        if not isinstance(item, dict):
            raise PlanError(f"chord_edits[{i}] 必须是对象")
        s = _as_float(item.get("start"), f"chord_edits[{i}].start")
        e = _as_float(item.get("end"), f"chord_edits[{i}].end")
        if s < 0 or e <= s:
            raise PlanError(f"chord_edits[{i}] 时间区间不合法：start={s}, end={e}")
        raw_chord = str(item.get("chord") or "").strip()
        if not raw_chord:
            raise PlanError(f"chord_edits[{i}].chord 不能为空")
        norm = arrange_mod.normalize_chord_label(raw_chord)
        out.append({
            "start": round(s, 3),
            "end": round(e, 3),
            "chord": norm,
            "label": arrange_mod.display_chord_label(norm),
        })
    return out


def _normalize_arrange_generate(raw: dict) -> dict[str, Any]:
    cfg = raw.get("arrange_generate")
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise PlanError(
            "arrange_generate 要给对象：{preset?, prompt?, use_prefix?, snap_to_bars?, seed?, chord_edits?}"
        )
    preset = str(cfg.get("preset") or "").strip() or None
    prompt_text = str(cfg.get("prompt") or "").strip()
    if preset and preset not in _ARRANGE_PRESET_MAP:
        raise PlanError(f"arrange_generate.preset 必须是 {tuple(_ARRANGE_PRESET_MAP)} 之一，收到 {preset!r}")
    if not prompt_text:
        preset = preset or "pop_ballad"
        prompt_text = _ARRANGE_PRESET_MAP[preset]
    use_prefix = cfg.get("use_prefix", True)
    if not isinstance(use_prefix, bool):
        raise PlanError("arrange_generate.use_prefix 必须是布尔值")
    snap_to_bars = cfg.get("snap_to_bars", True)
    if not isinstance(snap_to_bars, bool):
        raise PlanError("arrange_generate.snap_to_bars 必须是布尔值")
    seed = _as_int(cfg.get("seed", 42), "arrange_generate.seed")
    chord_edits = _normalize_chord_edits(cfg.get("chord_edits"))
    return {
        "preset": preset,
        "prompt": prompt_text,
        "use_prefix": use_prefix,
        "snap_to_bars": snap_to_bars,
        "seed": seed,
        "chord_edits": chord_edits,
    }


def _normalize_arrange_restyle(raw: dict, can_mix: bool) -> tuple[dict[str, Any], list[str]]:
    cfg = raw.get("arrange_restyle")
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise PlanError(
            "arrange_restyle 要给对象：{preset?, prompt?, model?: 'medium'|'small-music', noise_level?: 0.3..0.6, snap_to_bars?, seed?}"
        )
    preset = str(cfg.get("preset") or "").strip() or None
    prompt_text = str(cfg.get("prompt") or "").strip()
    if preset and preset not in _ARRANGE_PRESET_MAP:
        raise PlanError(f"arrange_restyle.preset 必须是 {tuple(_ARRANGE_PRESET_MAP)} 之一，收到 {preset!r}")
    if not prompt_text:
        preset = preset or "cinematic_strings"
        prompt_text = _ARRANGE_PRESET_MAP[preset]
    model = str(cfg.get("model") or "medium").strip().lower()
    if model not in ("medium", "small-music"):
        raise PlanError(f"arrange_restyle.model 必须是 ('medium', 'small-music') 之一，收到 {model!r}")
    noise_level = _as_float(cfg.get("noise_level", 0.45), "arrange_restyle.noise_level")
    if noise_level < 0.15 or noise_level > 0.75:
        raise PlanError(f"arrange_restyle.noise_level 必须在 0.15..0.75 之间，收到 {noise_level}")
    warnings: list[str] = []
    if not can_mix:
        warnings.append("没有现成伴奏，将先用 MIDI-SAG 配伴奏，再用 Stable Audio 3 润色")
    if noise_level > 0.55:
        warnings.append(f"改色强度 {noise_level:.2f} 高于安全锁拍区（0.30–0.50），可能出现轻微节拍偏移")
    snap_to_bars = cfg.get("snap_to_bars", True)
    if not isinstance(snap_to_bars, bool):
        raise PlanError("arrange_restyle.snap_to_bars 必须是布尔值")
    seed = _as_int(cfg.get("seed", 42), "arrange_restyle.seed")
    return {
        "preset": preset,
        "prompt": prompt_text,
        "model": model,
        "noise_level": round(noise_level, 3),
        "snap_to_bars": snap_to_bars,
        "seed": seed,
    }, warnings


def _normalize_arrange_chords(raw: dict) -> dict[str, Any]:
    cfg = raw.get("arrange_chords")
    if cfg is None:
        cfg = {}
    if not isinstance(cfg, dict):
        raise PlanError("arrange_chords 要给对象：{mode: 'harmonize'|'edit', chord_style?, chords_per_bar?, segments?}")
    segments = _normalize_chord_edits(cfg.get("segments"))
    default_mode = "edit" if segments else "harmonize"
    mode = str(cfg.get("mode") or default_mode).strip().lower()
    if mode not in ("harmonize", "edit"):
        raise PlanError(f"arrange_chords.mode 必须是 ('harmonize', 'edit') 之一，收到 {mode!r}")
    if mode == "edit" and not segments:
        raise PlanError("arrange_chords.mode='edit' 必须提供非空 segments 数组")
    chord_style = str(cfg.get("chord_style") or "POP_STANDARD").strip().upper()
    if chord_style not in _CHORD_STYLE_IDS:
        raise PlanError(f"arrange_chords.chord_style 必须是 {_CHORD_STYLE_IDS} 之一，收到 {chord_style!r}")
    chords_per_bar = _as_int(cfg.get("chords_per_bar", 1), "arrange_chords.chords_per_bar")
    if chords_per_bar not in (1, 2):
        raise PlanError(f"arrange_chords.chords_per_bar 必须是 1 或 2，收到 {chords_per_bar}")
    return {
        "mode": mode,
        "chord_style": chord_style,
        "chords_per_bar": chords_per_bar,
        "segments": segments,
    }


def _step_label(step: dict[str, Any]) -> str:
    act = str(step.get("action") or "")
    iv = step.get("interval")
    span = f"（{float(iv[0]):.1f}–{float(iv[1]):.1f}s）" if iv and len(iv) == 2 else ""
    if act == "technique":
        t = step.get("technique") or {}
        name = TECH_LABELS.get((str(t.get("technique") or ""), str(t.get("mode") or "")), str(t.get("technique") or "技巧"))
        return f"技巧：{name}{span}"
    if act == "melody":
        m = step.get("melody") or {}
        mode = str(m.get("mode") or "")
        if mode == "transpose":
            return f"改旋律：移调 {int(m['transpose']):+d} 半音{span}"
        if mode == "invert":
            return f"改旋律：轮廓反转{span}"
        if mode == "retrograde":
            return f"改旋律：音高倒序{span}"
        return f"改旋律：指定音高{span}"
    if act == "lyric":
        gen = (step.get("lyric") or {}).get("gen") or []
        preview = " / ".join(gen)
        short = f"{preview[:14]}{'…' if len(preview) > 14 else ''}"
        return f"改词：{short}{span}"
    if act == "stretch":
        s = step.get("stretch") or {}
        if s.get("delta_beats") is not None:
            amt = f"{float(s['delta_beats']):+.2g}拍"
        else:
            amt = f"{float(s.get('delta_sec') or 0.0):+.2f}s"
        return f"节拍伸缩：{amt}{span}"
    if act == "beautify":
        b = step.get("beautify") or {}
        cat = str(b.get("category") or "all")
        if iv and len(iv) == 2:
            return f"美化修复（{cat} · {float(iv[0]):.1f}–{float(iv[1]):.1f}s）"
        return f"美化修复（{cat}）"
    if act == "midi":
        m = step.get("midi") or {}
        inst_label = midi_synth.INSTRUMENTS.get(str(m.get("instrument") or "piano"), {}).get("label", "钢琴")
        pat = m.get("pattern")
        pat_label = midi_synth.PATTERNS.get(str(pat or ""), {}).get("label") if pat else None
        desc = f"{inst_label}·{pat_label}" if pat_label else f"{inst_label} ({len(m.get('notes') or [])} 音符)"
        return f"伴奏 MIDI：{desc}{span}"
    if act == "mix":
        mx = step.get("mix") or {}
        return f"混音（人声 {float(mx.get('vocal_gain') or 0):+.1f}dB / 伴奏 {float(mx.get('accomp_gain') or 0):+.1f}dB）"
    return act


def _reorder_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """按安全依赖顺序重排多步计划：常规操作 -> stretch（按起点降序）-> mix。"""
    stretches = [s for s in steps if s.get("action") == "stretch"]
    if len(stretches) > 1:
        sorted_st = sorted(stretches, key=lambda x: (float(x["interval"][0]), float(x["interval"][1])))
        for prev, curr in zip(sorted_st, sorted_st[1:]):
            if float(curr["interval"][0]) < float(prev["interval"][1]) - 1e-6:
                raise PlanError("多个节拍伸缩步骤的区间不能重叠，请合并或分开执行")
        stretches_desc = sorted(stretches, key=lambda x: float(x["interval"][0]), reverse=True)
    else:
        stretches_desc = stretches

    normal = [s for s in steps if s.get("action") not in ("stretch", "mix")]
    mixes = [s for s in steps if s.get("action") == "mix"]
    return normal + stretches_desc + mixes


def _normalize_step(
    step_raw: dict[str, Any],
    *,
    idx: int,
    default_interval: list[float] | None,
    duration_s: float | None,
    can_mix: bool,
    score: dict | None,
    transcript: list[str] | None,
    profile: dict | None,
    lines_for: Callable[[float, float], list[str] | None] | None,
) -> tuple[list[dict[str, Any]], list[str]]:
    if not isinstance(step_raw, dict):
        raise PlanError(f"steps[{idx}] 必须是对象")
    act = str(step_raw.get("action") or "").strip()
    if act not in STEP_ACTIONS:
        raise PlanError(f"steps[{idx}].action 必须是 {STEP_ACTIONS} 之一，收到 {act!r}")

    iv = _parse_interval(step_raw["interval"], duration_s) if step_raw.get("interval") is not None else default_interval
    warnings: list[str] = []

    if act == "recipe":
        if iv is None or (iv[1] - iv[0]) < 0.05:
            raise PlanError(f"steps[{idx}] (recipe) 需要先有选中区间或传入 interval")
        if (iv[1] - iv[0]) > 60.0:
            raise PlanError(f"steps[{idx}] (recipe) 单次处理选区不能超过 60 秒")
        rec = _normalize_recipe(step_raw)
        atoms: list[dict[str, Any]] = []
        for t_cfg in rec["steps"]:
            atom: dict[str, Any] = {
                "action": "technique",
                "interval": list(iv),
                "technique": t_cfg,
                "from_recipe": rec["name"],
            }
            atom["label"] = _step_label(atom)
            atoms.append(atom)
        return atoms, warnings

    if act == "technique":
        if iv is None or (iv[1] - iv[0]) < 0.05:
            raise PlanError(f"steps[{idx}] (technique) 需要选中区间")
        if (iv[1] - iv[0]) > 60.0:
            raise PlanError(f"steps[{idx}] (technique) 单次技巧处理选区不能超过 60 秒")
        atom = {"action": "technique", "interval": list(iv), "technique": _normalize_technique(step_raw)}
        atom["label"] = _step_label(atom)
        return [atom], warnings

    if act == "stretch":
        if iv is None or (iv[1] - iv[0]) < 0.05:
            raise PlanError(f"steps[{idx}] (stretch) 需要选中区间")
        if (iv[1] - iv[0]) > 30.0:
            raise PlanError(f"steps[{idx}] (stretch) 单次节拍伸缩选区不能超过 30 秒")
        atom = {"action": "stretch", "interval": list(iv), "stretch": _normalize_stretch(step_raw)}
        atom["label"] = _step_label(atom)
        return [atom], warnings

    if act == "melody":
        if iv is None:
            raise PlanError(f"steps[{idx}] (melody) 需要指定 interval")
        mel = _normalize_melody(step_raw, score)
        req_backend = str(mel.get("backend") or ("soulx" if mel.get("mode") in ("invert", "retrograde") else "hifigan"))
        span = iv[1] - iv[0]
        if req_backend == "soulx":
            if span < 2.0 or span > 60.0:
                raise PlanError(f"steps[{idx}] SoulX 改旋律区间必须在 2–60 秒内，当前 {span:.2f}s")
        elif span < 0.08:
            raise PlanError(f"steps[{idx}] 改旋律区间至少需要 0.08 秒，当前 {span:.2f}s")
        new_pitches = _result_pitches(mel, score)
        if new_pitches:
            lo, hi = min(new_pitches), max(new_pitches)
            if lo < HARD_LO or hi > HARD_HI:
                warnings.append(f"步骤 {idx + 1} 新音高 {lo}–{hi} 接近 MIDI 边界")
            if profile:
                bad = profile_mod.out_of_scale(new_pitches, profile.get("key"))
                if bad:
                    key_name = (profile.get("key") or {}).get("name") or "当前调性"
                    warnings.append(f"步骤 {idx + 1} 有 {len(bad)} 个音不在 {key_name} 调内")
        atom = {"action": "melody", "interval": list(iv), "melody": mel}
        atom["label"] = _step_label(atom)
        return [atom], warnings

    if act == "lyric":
        if iv is None:
            raise PlanError(f"steps[{idx}] (lyric) 需要指定 2–15 秒的 interval")
        span = iv[1] - iv[0]
        if span < 2.0 or span > 15.0:
            raise PlanError(f"steps[{idx}] 改词区间必须在 2–15 秒内，当前 {span:.2f}s")
        step_lines = lines_for(iv[0], iv[1]) if lines_for is not None else None
        lyr = _normalize_lyric(step_raw, step_lines or transcript)
        atom = {"action": "lyric", "interval": list(iv), "lyric": lyr}
        atom["label"] = _step_label(atom)
        return [atom], warnings

    if act == "beautify":
        b = _normalize_beautify(step_raw)
        atom = {"action": "beautify", "interval": list(iv) if iv is not None else None, "beautify": b}
        atom["label"] = _step_label(atom)
        return [atom], warnings

    if act == "midi":
        m = _normalize_midi(step_raw, can_mix)
        use_iv = iv
        if use_iv is None and duration_s is not None and duration_s > 0.1 and m.get("pattern"):
            use_iv = [0.0, round(float(duration_s), 3)]
        if use_iv is not None and (use_iv[1] - use_iv[0]) < 0.05:
            raise PlanError(f"steps[{idx}] (midi) 区间至少需要 0.05 秒")
        if use_iv is None and m.get("pattern"):
            raise PlanError(f"steps[{idx}] (midi) 按 pattern 生成时需指定 interval")
        atom = {"action": "midi", "interval": list(use_iv) if use_iv is not None else None, "midi": m}
        atom["label"] = _step_label(atom)
        return [atom], warnings

    # mix
    mx = _normalize_mix(step_raw, can_mix)
    atom = {"action": "mix", "interval": None, "mix": mx}
    atom["label"] = _step_label(atom)
    return [atom], warnings


def normalize(
    raw: dict,
    *,
    score: dict | None = None,
    transcript: list[str] | None = None,
    interval: tuple[float, float] | list[float] | None = None,
    duration_s: float | None = None,
    can_mix: bool = True,
    require_interval: bool = False,
    profile: dict | None = None,
    lines_for: Callable[[float, float], list[str] | None] | None = None,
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
        profile: 乐理画像（调性 / 和弦），只用来生成提醒，不挡参数。
        lines_for: 按区间取原词的回调；多步计划里每步区间不同，靠它补 lyric.ref。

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
        "midi": None,
        "arrange_generate": None,
        "arrange_restyle": None,
        "arrange_chords": None,
        "recipe": None,
        "steps": [],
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
        req_backend = str(mel.get("backend") or ("soulx" if mel.get("mode") in ("invert", "retrograde") else "hifigan"))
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
            if profile:
                bad = profile_mod.out_of_scale(new_pitches, profile.get("key"))
                if bad:
                    key_name = (profile.get("key") or {}).get("name") or "当前调性"
                    plan["warnings"].append(
                        f"改动后有 {len(bad)} 个音不在 {key_name} 调内，建议确认是否符合伴奏和声"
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

    elif action == "midi":
        m = _normalize_midi(raw, can_mix)
        if resolved_interval is None:
            if m.get("pattern"):
                if duration_s is not None and duration_s > 0.1:
                    resolved_interval = [0.0, round(float(duration_s), 3)]
                    plan["interval"] = resolved_interval
                elif require_interval:
                    raise PlanError("action=midi 使用 pattern 时请先选中区间或传入 interval")
        elif (resolved_interval[1] - resolved_interval[0]) < 0.05:
            raise PlanError("action=midi 区间至少需要 0.05 秒")
        plan["midi"] = m

    elif action == "arrange_generate":
        if resolved_interval is not None and (resolved_interval[1] - resolved_interval[0]) < 1.0:
            raise PlanError("action=arrange_generate 局部重编区间至少需要 1.0 秒（推荐 2–4 小节以上）")
        plan["arrange_generate"] = _normalize_arrange_generate(raw)

    elif action == "arrange_restyle":
        if resolved_interval is not None and (resolved_interval[1] - resolved_interval[0]) < 1.0:
            raise PlanError("action=arrange_restyle 局部改色区间至少需要 1.0 秒")
        restyle_cfg, restyle_warnings = _normalize_arrange_restyle(raw, can_mix)
        plan["arrange_restyle"] = restyle_cfg
        plan["warnings"].extend(restyle_warnings)

    elif action == "arrange_chords":
        plan["arrange_chords"] = _normalize_arrange_chords(raw)

    elif action == "recipe":
        if resolved_interval is None or (resolved_interval[1] - resolved_interval[0]) < 0.05:
            raise PlanError("action=recipe 需要先有选中区间（先调 get_timeline/set_interval 或传入 interval）")
        if (resolved_interval[1] - resolved_interval[0]) > 60.0:
            raise PlanError("单次配方处理选区不能超过 60 秒，请缩小区间")
        rec = _normalize_recipe(raw)
        plan["recipe"] = rec
        atoms: list[dict[str, Any]] = []
        for t_cfg in rec["steps"]:
            atom: dict[str, Any] = {
                "action": "technique",
                "interval": list(resolved_interval),
                "technique": t_cfg,
                "from_recipe": rec["name"],
            }
            atom["label"] = _step_label(atom)
            atoms.append(atom)
        plan["steps"] = atoms

    elif action == "multi":
        raw_steps = raw.get("steps")
        if not isinstance(raw_steps, list) or not raw_steps:
            raise PlanError("action=multi 必须提供非空的 steps 数组")
        if len(raw_steps) > MAX_STEPS:
            raise PlanError(f"单次复合计划最多支持 {MAX_STEPS} 步，当前有 {len(raw_steps)} 步，请拆分成两次执行")
        expanded: list[dict[str, Any]] = []
        all_warnings: list[str] = []
        for idx, step_raw in enumerate(raw_steps):
            sub, sub_w = _normalize_step(
                step_raw,
                idx=idx,
                default_interval=resolved_interval,
                duration_s=duration_s,
                can_mix=can_mix,
                score=score,
                transcript=transcript,
                profile=profile,
                lines_for=lines_for,
            )
            expanded.extend(sub)
            all_warnings.extend(sub_w)
        if len(expanded) > MAX_EXPANDED_STEPS:
            raise PlanError(f"配方展开后总计 {len(expanded)} 步，超过单次上限 {MAX_EXPANDED_STEPS} 步，请精简")
        ordered = _reorder_steps(expanded)
        plan["steps"] = ordered
        if plan["interval"] is None:
            first_iv = next((s.get("interval") for s in ordered if s.get("interval")), None)
            if first_iv:
                plan["interval"] = list(first_iv)
        plan["warnings"].extend(all_warnings)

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
