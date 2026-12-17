"""PrefixCacheBackend — 支持前缀 KV cache 复用的推理后端抽象。

动机: MemoryJudge 的输入拆成 [稳定前缀(状态快照) + 变化后缀(新事件)],
前缀不变时其 KV cache 可复用, 只计算后缀部分, 大幅降低重复推理成本。

接口约定 (留接口, 可替换实现):
    PrefixCacheBackend.complete(prefix_messages, suffix_messages, prefix_key) -> dict

内置实现:
- OpenAICompatibleBackend: 普通 OpenAI 兼容 API (DashScope 等), 拼接前缀+后缀,
  无客户端显式 KV cache 控制, 靠服务端 prefix caching (若有)。
- VLLMPrefixCacheBackend: 自托管 vLLM (--enable-prefix-caching), 相同前缀自动复用
  KV cache, 客户端与 OpenAI 兼容, 无需额外处理。
- SGLangPrefixCacheBackend: 自托管 SGLang (RadixAttention), 预留。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class PrefixCacheBackend(ABC):
    """支持前缀 KV cache 复用的推理后端接口。"""

    @abstractmethod
    def complete(
        self,
        prefix_messages: list[dict[str, str]],
        suffix_messages: list[dict[str, str]],
        prefix_key: str = "",
    ) -> dict[str, Any]:
        """给定稳定前缀 + 变化后缀完成推理, 返回 JSON dict。

        prefix_key: 前缀标识 (状态快照 hash), 用于日志/显式 cache 管理;
                    后端若支持自动 prefix caching, 前缀不变时复用 KV cache。
        """
        ...


class OpenAICompatibleBackend(PrefixCacheBackend):
    """普通 OpenAI 兼容后端 (DashScope 等)。

    无客户端显式 KV cache 控制; 通过前缀分离设计, 让服务端 prefix caching
    (若开启) 能命中前缀。
    """

    def __init__(self, llm_client: Any):
        self._llm = llm_client

    def complete(self, prefix_messages, suffix_messages, prefix_key=""):
        return self._llm.chat_with_json(
            prefix_messages + suffix_messages, temperature=0.0,
        )


class VLLMPrefixCacheBackend(OpenAICompatibleBackend):
    """自托管 vLLM 后端 (需启动时 --enable-prefix-caching)。

    相同前缀的请求, vLLM 服务端自动复用前缀 KV cache, 只对后缀做增量推理。
    客户端与 OpenAI 兼容, 关键要求是前缀逐 token 稳定 (由 MemoryJudge 保证)。
    """

    def complete(self, prefix_messages, suffix_messages, prefix_key=""):
        # 语义与 OpenAI 兼容一致; 前缀稳定时服务端自动复用 KV cache。
        return super().complete(prefix_messages, suffix_messages, prefix_key)


class SGLangPrefixCacheBackend(OpenAICompatibleBackend):
    """自托管 SGLang 后端 (RadixAttention)。

    与 vLLM 类似, SGLang 用 RadixAttention 对相同前缀自动缓存 KV。
    预留实现, 客户端行为与 OpenAI 兼容一致。
    """

    def complete(self, prefix_messages, suffix_messages, prefix_key=""):
        return super().complete(prefix_messages, suffix_messages, prefix_key)


__all__ = [
    "PrefixCacheBackend",
    "OpenAICompatibleBackend",
    "VLLMPrefixCacheBackend",
    "SGLangPrefixCacheBackend",
]
