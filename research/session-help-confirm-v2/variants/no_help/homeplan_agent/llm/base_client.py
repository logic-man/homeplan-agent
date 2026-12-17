from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseLLMClient(ABC):
    """Abstract base for LLM clients used by LLM-driven agents."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 2000,
        **kwargs,
    ) -> str:
        """Send a chat completion request and return the response text."""
        ...

    @abstractmethod
    def chat_with_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 2000,
        **kwargs,
    ) -> dict[str, Any]:
        """Send a chat completion request expecting JSON, return parsed dict."""
        ...
