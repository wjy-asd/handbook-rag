"""Small provider adapters for the existing LangGraph invoke contract.

The graph only needs ``invoke(prompt)`` and a response with ``content``.
DeepSeek is deliberately implemented against its OpenAI-compatible HTTP API
so Ollama-specific structured-output arguments never leak into cloud calls.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any, Dict, Optional

import requests


class ProviderError(RuntimeError):
    """A provider call failed before the graph could validate its output."""


@dataclass
class ProviderResponse:
    content: str
    provider: str
    model: str
    usage: Dict[str, int]
    latency_seconds: float


class DeepSeekChatModel:
    """Bounded DeepSeek Chat Completions adapter.

    Chat Completions supports JSON Object mode, not Ollama's schema argument.
    The prompt remains responsible for the application-level contract and the
    graph continues to validate citations and status after the call.
    """

    def __init__(
        self,
        model: str = "deepseek-flash",
        base_url: str = "https://api.deepseek.com",
        api_key: Optional[str] = None,
        timeout: float = 60.0,
        max_tokens: int = 1200,
        max_calls: int = 20,
        json_output: bool = False,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY", "").strip()
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.max_calls = max_calls
        self.json_output = json_output
        self.calls = 0
        self.total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        self.last_response: Optional[ProviderResponse] = None

    def invoke(self, prompt: str) -> ProviderResponse:
        if not self.api_key:
            raise ProviderError("DEEPSEEK_API_KEY 未配置，未发起云端请求")
        if self.calls >= self.max_calls:
            raise ProviderError("DeepSeek 调用次数达到本次进程上限")
        self.calls += 1
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "max_tokens": self.max_tokens,
            "thinking": {"type": "disabled"},
        }
        if self.json_output:
            payload["response_format"] = {"type": "json_object"}
        started = time.perf_counter()
        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=self.timeout,
            )
            if response.status_code == 401:
                raise ProviderError("DeepSeek authentication_error (HTTP 401)")
            if response.status_code == 402:
                raise ProviderError("DeepSeek billing_or_balance_error (HTTP 402)")
            if response.status_code == 403:
                raise ProviderError("DeepSeek permission_error (HTTP 403)")
            if response.status_code == 429:
                raise ProviderError("DeepSeek rate_limit (HTTP 429)")
            if response.status_code >= 500:
                raise ProviderError(f"DeepSeek provider_server_error (HTTP {response.status_code})")
            response.raise_for_status()
            body = response.json()
            content = body.get("choices", [{}])[0].get("message", {}).get("content")
            if not isinstance(content, str):
                raise ProviderError("DeepSeek 返回缺少 message.content")
            usage_raw = body.get("usage") or {}
            usage = {
                "prompt_tokens": int(usage_raw.get("prompt_tokens", 0) or 0),
                "completion_tokens": int(usage_raw.get("completion_tokens", 0) or 0),
                "total_tokens": int(usage_raw.get("total_tokens", 0) or 0),
            }
        except requests.Timeout as exc:
            raise ProviderError("DeepSeek timeout") from exc
        except requests.RequestException as exc:
            raise ProviderError(f"DeepSeek 网络或 HTTP 错误: {exc}") from exc
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            raise ProviderError(f"DeepSeek 响应解析失败: {exc}") from exc
        latency = time.perf_counter() - started
        for key in self.total_usage:
            self.total_usage[key] += usage[key]
        result = ProviderResponse(content, "deepseek", self.model, usage, latency)
        self.last_response = result
        return result


def provider_mode() -> str:
    value = os.getenv("RAG_LLM_MODE", "local").strip().lower()
    return value if value in {"local", "hybrid", "cloud"} else "local"


def provider_for_role(role: str) -> str:
    explicit = os.getenv(f"RAG_LLM_{role.upper()}_PROVIDER", "").strip().lower()
    if explicit in {"local", "deepseek", "cloud"}:
        return "deepseek" if explicit in {"deepseek", "cloud"} else "local"
    mode = provider_mode()
    if mode == "cloud":
        return "deepseek"
    if mode == "hybrid" and role == "generation":
        return "deepseek"
    return "local"


def make_deepseek(role: str, json_output: bool = False) -> DeepSeekChatModel:
    return DeepSeekChatModel(
        model=os.getenv("DEEPSEEK_MODEL") or os.getenv("DEEPSEEK_CHAT_MODEL", "deepseek-flash"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        timeout=float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "60")),
        max_tokens=int(os.getenv("DEEPSEEK_MAX_TOKENS", "1200")),
        max_calls=int(os.getenv("DEEPSEEK_MAX_CALLS", "20")),
        json_output=json_output,
    )
