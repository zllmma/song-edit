"""agent 主循环：调模型 -> 跑工具 -> 校验参数 -> 把计划交回界面。

刻意做得短。Phase A 只解析不执行，所以这里没有「观察结果再重试」的闭环，
只有一条：**submit_plan 校验不过就把错误原样回给模型重填**，最多三次。
其余情况一律一轮定性——该问用户就直接问（action=none）。
"""
from __future__ import annotations

import json
from typing import Any, Callable

from . import prompt
from .plan import PlanError, normalize
from .tools import SegmentTools, ToolError

MAX_ROUNDS = 8
MAX_PLAN_TRIES = 3
HISTORY_LIMIT = 6

# 模型偶尔会用一段话描述参数而不调 submit_plan（「好的，我把这段升高三度」）。
# 用户看到的是一句已经改好了的话，表单却还是空的——最坏的一种失败方式。
# 所以第一次纯文字回复先催一次；它还坚持说话，就当成「不填表，只回答」。
_NUDGE = (
    "如果你已经能确定参数，现在调用 submit_plan 交回表单；"
    "需要原词先调 get_lyrics，需要谱面先调 get_score。不要用文字描述参数。"
)


class AgentError(RuntimeError):
    """一轮对话失败。message 直接显示在聊天框里。"""


def run_chat(
    *,
    path: str,
    start: float | None = None,
    end: float | None = None,
    duration_s: float | None = None,
    can_mix: bool = False,
    message: str,
    llm: Any,
    tools: SegmentTools,
    emit: Callable[[dict[str, Any]], None],
    history: list[dict[str, Any]] | None = None,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """跑一轮指令解析。

    Returns:
        计划字典（action / say / execute / interval / ...）。
    """
    resolved_profile = profile
    if resolved_profile is None and hasattr(tools, "profile_data"):
        resolved_profile = tools.profile_data()

    default_interval = (
        [round(float(start), 3), round(float(end), 3)]
        if start is not None and end is not None
        else None
    )
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": prompt.system_prompt(
                path=path,
                start=start,
                end=end,
                duration_s=duration_s,
                can_mix=can_mix,
                profile=resolved_profile,
            ),
        }
    ]
    messages.extend(_history_messages(history))
    messages.append({"role": "user", "content": message})

    plan_tries = 0
    nudged = False
    for _round in range(MAX_ROUNDS):
        emit({"type": "status", "text": "思考中…"})
        reply = llm.chat(messages, prompt.TOOLS)

        if not reply.tool_calls:
            text = (reply.content or "").strip()
            if not text:
                raise AgentError("模型没有返回任何内容，换个说法再试")
            if plan_tries == 0 and not nudged:
                nudged = True
                messages.append({"role": "assistant", "content": text})
                messages.append({"role": "user", "content": _NUDGE})
                continue

            # 催过一次还是只说话：当成「不填表，只回答」。
            # 这比逼它硬填更稳——它想问清楚的时候确实不该动表单。
            plan = _empty_plan(text)
            emit({"type": "plan", "plan": plan})
            return plan

        messages.append({
            "role": "assistant",
            "content": reply.content or "",
            "tool_calls": [tc.to_message() for tc in reply.tool_calls],
        })

        for call in reply.tool_calls:
            if call.parse_error:
                _push_result(messages, call.id, {"error": call.parse_error})
                continue

            if call.name == "submit_plan":
                plan_tries += 1
                try:
                    plan = _build_plan(
                        call.arguments,
                        tools,
                        default_interval=default_interval,
                        duration_s=duration_s,
                        can_mix=can_mix,
                        profile=resolved_profile,
                    )
                except PlanError as exc:
                    # 把校验错误当成工具结果喂回去，模型下一轮就能照着改
                    if plan_tries >= MAX_PLAN_TRIES:
                        raise AgentError(f"参数改了 {plan_tries} 次还是不对：{exc}") from exc
                    emit({"type": "status", "text": "参数不对，正在重填…"})
                    _push_result(messages, call.id, {"ok": False, "error": str(exc)})
                    continue

                emit({"type": "plan", "plan": plan})
                return plan

            _run_tool(call, tools, messages, emit)

    raise AgentError(f"聊了 {MAX_ROUNDS} 轮还没定下来，把话说得更具体一点试试")


# --------------------------------------------------------------------------
def _run_tool(call: Any, tools: SegmentTools, messages: list[dict], emit) -> None:
    label = prompt.TOOL_LABELS.get(call.name, call.name)
    if call.name not in prompt.TOOL_LABELS:
        _push_result(messages, call.id, {"error": f"没有这个工具：{call.name}"})
        return

    emit({"type": "tool", "name": call.name, "text": f"{label}…"})
    try:
        result = tools.call(call.name, call.arguments)
    except ToolError as exc:
        result = {"error": str(exc)}
        emit({"type": "tool_done", "name": call.name, "ok": False, "text": str(exc)})
    except Exception as exc:                       # noqa: BLE001 —— 别让工具炸掉整轮
        result = {"error": f"{type(exc).__name__}: {exc}"}
        emit({"type": "tool_done", "name": call.name, "ok": False, "text": result["error"]})
    else:
        emit({"type": "tool_done", "name": call.name, "ok": True, "text": _tool_summary(call.name, result)})

    _push_result(messages, call.id, result)


def _tool_summary(name: str, result: dict[str, Any]) -> str:
    if name == "get_timeline":
        return f"已加载 {result.get('n_sentences', 0)} 句 / {result.get('n_words', 0)} 字词轴"
    if name == "set_interval":
        return f"已定位到 {result.get('start')}–{result.get('end')}s"
    if name == "get_lyrics":
        return f"识别到 {result.get('n_lines', 0)} 句"
    if name == "get_score":
        return (
            f"{result.get('n_syllables')} 个音节 / "
            f"{result.get('n_slots')} 个音符槽"
        )
    if name == "get_issues":
        return f"共 {result.get('total', 0)} 处问题（待修 {result.get('open', 0)} 处）"
    if name == "get_music_profile":
        if not result.get("available"):
            return "暂无乐理画像"
        key_name = (result.get("key") or {}).get("name") or "未知调性"
        bpm = result.get("bpm") or "?"
        n_chords = len(result.get("chords") or [])
        return f"{key_name} · {bpm} BPM · {n_chords} 段和弦"
    return "完成"


def _build_plan(
    raw: dict[str, Any],
    tools: SegmentTools,
    *,
    default_interval: list[float] | None = None,
    duration_s: float | None = None,
    can_mix: bool = True,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """校验参数。若有区间变动先更新工具状态；改旋律时先把谱面拿到。"""
    raw_dict = raw if isinstance(raw, dict) else {}
    if raw_dict.get("interval") is not None and hasattr(tools, "set_interval"):
        iv = raw_dict["interval"]
        if isinstance(iv, (list, tuple)) and len(iv) == 2:
            try:
                tools.set_interval(iv[0], iv[1])
            except ToolError as exc:
                raise PlanError(str(exc)) from exc

    cur_interval: tuple[float, float] | list[float] | None = default_interval
    if hasattr(tools, "current_interval"):
        cur_interval = tools.current_interval()

    action = str(raw_dict.get("action") or "")
    score: dict | None = None
    if action == "melody":
        try:
            score = tools.ensure_score()
        except ToolError as exc:
            raise PlanError(
                f"谱面分析失败了，没法填旋律参数：{exc}。"
                "这种情况改用 action=none，把原因告诉用户。"
            ) from exc
    elif action == "multi":
        for step in (raw_dict.get("steps") or []):
            if not isinstance(step, dict) or str(step.get("action") or "") != "melody":
                continue
            mel_cfg = step.get("melody") or {}
            if isinstance(mel_cfg, dict) and str(mel_cfg.get("mode") or "") == "notes":
                step_iv = step.get("interval")
                if isinstance(step_iv, (list, tuple)) and len(step_iv) == 2 and hasattr(tools, "set_interval"):
                    try:
                        tools.set_interval(step_iv[0], step_iv[1])
                    except ToolError as exc:
                        raise PlanError(str(exc)) from exc
                try:
                    score = tools.ensure_score()
                except ToolError as exc:
                    raise PlanError(f"谱面分析失败了，没法逐音指定音高：{exc}") from exc
                break

    plan = normalize(
        raw,
        score=score,
        transcript=tools.cached_lines(),
        interval=cur_interval,
        duration_s=duration_s,
        can_mix=can_mix,
        require_interval=True,
        profile=profile,
        lines_for=getattr(tools, "lines_for_interval", None),
    )
    plan["score"] = score
    plan["timeline_ready"] = bool(getattr(tools, "_timeline_loaded", False))
    return plan


def _empty_plan(text: str) -> dict[str, Any]:
    return {
        "action": "none",
        "say": text,
        "execute": False,
        "interval": None,
        "lyric": None,
        "melody": None,
        "beautify": None,
        "technique": None,
        "stretch": None,
        "midi": None,
        "recipe": None,
        "steps": [],
        "trim": None,
        "separate": None,
        "mix": None,
        "score": None,
        "timeline_ready": False,
        "warnings": [],
    }


def _push_result(messages: list[dict], call_id: str, result: dict[str, Any]) -> None:
    messages.append({
        "role": "tool",
        "tool_call_id": call_id,
        "content": json.dumps(result, ensure_ascii=False),
    })


def _history_messages(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
    """只回放纯文本的问答，不带上一轮的工具调用。

    工具结果里最值钱的是原词和谱面，但它们都缓存住了：模型真需要会再调一次，
    第二次是毫秒级。反过来把历史 tool_calls 拼回去，格式错一点整轮就 400。
    """
    out: list[dict[str, str]] = []
    for item in (history or []):
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "")
        content = str(item.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            out.append({"role": role, "content": content})
    # 先过滤再截断：反过来的话，被筛掉的 system 消息会白占一个名额
    return out[-HISTORY_LIMIT:]
