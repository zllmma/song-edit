"""AI 助手（Phase A）：一句话 -> 表单参数。

只做解析，不做执行：模型可以调「自动识别」和「分析谱面」两个只读工具，
然后把参数填进界面，生成还是用户自己点按钮。

这样切的理由见 README；简而言之，生成一次要几十秒到几分钟，
让模型自己决定什么时候按下那个按钮不划算。
"""
from __future__ import annotations

from .llm import DeepSeekLLM, LlmError, describe
from .loop import AgentError, run_chat
from .plan import PlanError, normalize
from .profile import build_music_profile
from .recipes import RECIPES
from .tools import SegmentTools, ToolError

__all__ = [
    "AgentError",
    "DeepSeekLLM",
    "LlmError",
    "PlanError",
    "RECIPES",
    "SegmentTools",
    "ToolError",
    "build_music_profile",
    "describe",
    "normalize",
    "run_chat",
]
