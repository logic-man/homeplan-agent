from __future__ import annotations

import json
import os
from typing import Any

from homeplan_agent.llm.base_client import BaseLLMClient
from homeplan_agent.llm.json_utils import parse_llm_json
from homeplan_agent.llm.retry import retry_with_backoff


class OpenAIClient(BaseLLMClient):
    """OpenAI-compatible LLM client. Uses the DashScope Chat Completions endpoint."""

    def __init__(
        self,
        api_key: str,
        model: str | None = None,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ):
        self.api_key = api_key
        self.model = model or os.getenv("QWEN_MODEL") or "qwen3.7-flash"
        self.base_url = base_url

    @retry_with_backoff(max_retries=3, base_delay=1.0)
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2000,
        **kwargs,
    ) -> str:
        import urllib.request
        import urllib.error

        params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if self.model == "qwen3.7-flash" or self.model.startswith("qwen3.7-flash-"):
            params["enable_thinking"] = False
        payload = json.dumps(params).encode("utf-8")

        try:
            req = urllib.request.Request(
                f"{self.base_url}/chat/completions",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )

            with urllib.request.urlopen(req, timeout=90) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choice = body["choices"][0]
                usage = body.get("usage") or {}
                print(f"[Qwen API] model={body.get('model', self.model)} request_id={body.get('id', 'unavailable')} "
                      f"input_tokens={usage.get('prompt_tokens')} output_tokens={usage.get('completion_tokens')}")
                if choice.get("finish_reason") == "length":
                    raise ValueError("模型输出达到 token 上限，响应不完整")
                return choice["message"]["content"]

        except urllib.error.HTTPError as e:
            error_body = ""
            try:
                error_body = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            raise RuntimeError(
                f"LLM API HTTP {e.code}: {error_body[:500]}"
            ) from e
        except Exception as e:
            raise RuntimeError(f"LLM API call failed: {e}") from e

    def chat_with_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 2000,
        **kwargs,
    ) -> dict[str, Any]:
        raw = self.chat(messages, temperature=temperature, max_tokens=max_tokens, **kwargs)
        return parse_llm_json(raw)
