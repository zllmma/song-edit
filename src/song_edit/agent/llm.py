"""DeepSeek 的对话接口（OpenAI 兼容格式）。

用标准库 urllib 而不是 requests / httpx：主包一直保持「除了 numpy + soundfile
什么都能省则省」，为了一个 POST 拉一个客户端库进来不划算。

配置全部走环境变量，命令行参数传 key 会出现在 ps 里：
    DEEPSEEK_API_KEY   必填
    DEEPSEEK_BASE_URL  默认 https://api.deepseek.com
    DEEPSEEK_MODEL     默认 deepseek-chat
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any

DEFAULT_BASE = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-chat"
KEY_ENV = "DEEPSEEK_API_KEY"

# 默认给足：改词/旋律的一次思考通常几秒，但模型偶尔会先想很久
DEFAULT_TIMEOUT_S = 120.0
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class LlmError(RuntimeError):
    """调用模型失败。message 直接给用户看。"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    parse_error: str | None = None

    def to_message(self) -> dict[str, Any]:
        """回填进 messages 的形态，arguments 必须是原始字符串。"""
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.raw},
        }


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCall]
    finish_reason: str = ""


def _config() -> dict[str, Any]:
    key = (os.environ.get(KEY_ENV) or "").strip()
    base = (os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_BASE).strip().rstrip("/")
    model = (os.environ.get("DEEPSEEK_MODEL") or DEFAULT_MODEL).strip() or DEFAULT_MODEL
    return {"api_key": key, "base_url": base or DEFAULT_BASE, "model": model}


def describe() -> dict[str, Any]:
    """给界面看的配置状态。绝不回传完整 key，只留尾巴好让人确认选对了。"""
    cfg = _config()
    key = cfg["api_key"]
    return {
        "available": bool(key),
        "model": cfg["model"],
        "base_url": cfg["base_url"],
        "key_hint": f"…{key[-4:]}" if len(key) >= 8 else (None if not key else "已配置"),
        "env_var": KEY_ENV,
    }


class DeepSeekLLM:
    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
    ) -> None:
        cfg = _config()
        self.api_key = (api_key if api_key is not None else cfg["api_key"]).strip()
        self.base_url = (base_url or cfg["base_url"]).rstrip("/")
        self.model = model or cfg["model"]
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls) -> "DeepSeekLLM":
        return cls()

    @property
    def available(self) -> bool:
        return bool(self.api_key)

    # ---- 调用 ----
    def chat(self, messages: list[dict[str, Any]], tools: list[dict] | None = None) -> Reply:
        if not self.api_key:
            raise LlmError(
                f"没配置 {KEY_ENV}。先在启动服务的那个终端里 "
                f"export {KEY_ENV}=sk-xxx，再重启 song-edit gui。"
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        data = self._post(payload)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"模型返回的结构不对：{str(data)[:300]}") from exc

        return Reply(
            content=(message.get("content") or "").strip(),
            tool_calls=[_parse_call(tc) for tc in (message.get("tool_calls") or [])],
            finish_reason=str(data["choices"][0].get("finish_reason") or ""),
        )

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}/chat/completions"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
        }

        last: str = ""
        for attempt in range(3):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8", "replace")
            except urllib.error.HTTPError as exc:
                detail = _short(exc.read().decode("utf-8", "replace"))
                last = f"HTTP {exc.code}：{detail}"
                if exc.code in RETRY_STATUS and attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if exc.code in (401, 403):
                    raise LlmError(
                        f"{KEY_ENV} 被拒绝（HTTP {exc.code}），检查 key 有没有过期"
                    ) from exc
                raise LlmError(f"调用模型失败：{last}") from exc
            except urllib.error.URLError as exc:
                last = f"连不上 {self.base_url}：{exc.reason}"
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise LlmError(last) from exc
            except TimeoutError as exc:
                raise LlmError(f"模型 {self.timeout_s:.0f}s 没响应，稍后再试") from exc

            try:
                return json.loads(raw)
            except json.JSONDecodeError as exc:
                raise LlmError(f"模型返回的不是 JSON：{_short(raw)}") from exc

        raise LlmError(f"调用模型失败：{last}")


def _parse_call(raw: Any) -> ToolCall:
    fn = (raw or {}).get("function") or {}
    text = fn.get("arguments") or ""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    try:
        args = json.loads(text) if text.strip() else {}
    except json.JSONDecodeError as exc:
        return ToolCall(
            id=str(raw.get("id") or ""),
            name=str(fn.get("name") or ""),
            arguments={},
            raw=text,
            parse_error=f"arguments 不是合法 JSON（{exc.msg}）",
        )
    if not isinstance(args, dict):
        return ToolCall(
            id=str(raw.get("id") or ""),
            name=str(fn.get("name") or ""),
            arguments={},
            raw=text,
            parse_error="arguments 必须是 JSON 对象",
        )
    return ToolCall(id=str(raw.get("id") or ""), name=str(fn.get("name") or ""),
                    arguments=args, raw=text)


def _short(text: str, limit: int = 300) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit] + "…"
