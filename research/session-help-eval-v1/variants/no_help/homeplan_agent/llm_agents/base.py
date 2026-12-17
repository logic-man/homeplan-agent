from __future__ import annotations

import json
from abc import ABC, abstractmethod
from typing import Any

from pydantic import ValidationError

from homeplan_agent.llm.base_client import BaseLLMClient
from homeplan_agent.schemas.agent_protocol import AgentMessage


class ModelStageError(RuntimeError):
    """A required model stage failed before it could produce a usable result."""

    def __init__(self, stage: str, reason: str):
        self.stage = stage
        super().__init__(f"{stage}: {reason}")


class BaseLLMAgent(ABC):
    """Base class for all LLM-driven agents.

    Each agent:
    1. Builds a prompt with context
    2. Calls the LLM via the client
    3. Parses and validates the JSON output against Pydantic schemas
    4. Reports unusable API responses as stage failures
    5. Returns a standard AgentMessage
    """

    def __init__(self, llm_client: BaseLLMClient):
        self.llm = llm_client
        self.agent_id = self.__class__.__name__

    @abstractmethod
    def run(self, **kwargs) -> AgentMessage:
        """Execute the agent's main logic and return an AgentMessage."""
        ...

    def _call_llm(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> dict[str, Any]:
        """Call the LLM with system and user prompts, return parsed JSON.

        Uses temperature=0.0 by default for maximum determinism in structured outputs.
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        result = self.llm.chat_with_json(messages, temperature=temperature)
        if not isinstance(result, dict):
            raise ValueError("模型响应必须为 JSON 对象")
        return result

    def _request_output(self, schema, system_prompt: str, user_prompt: str, *, recover_invalid=None):
        """Ask the API for a typed result and allow one schema correction."""
        contract = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        system_prompt += "\n返回一个符合以下 JSON Schema 的对象，数组字段使用数组，可选字段可以省略。\n" + contract
        try:
            result = self._call_llm(system_prompt, user_prompt)
        except ValueError:
            # A malformed JSON response is repairable; transport and account errors propagate.
            result = self._call_llm(system_prompt, user_prompt + "\n上一条响应不是有效 JSON。请重新输出简洁完整的 JSON。")
        try:
            return schema.model_validate(result)
        except ValidationError as exc:
            errors = exc.errors(include_url=False, include_input=False)
            correction = json.dumps(errors, ensure_ascii=False, default=str)
            prompt = f"{user_prompt}\n上一版响应未通过结构校验：{correction}。请重新输出完整对象。"
            corrected = self._call_llm(system_prompt, prompt)
            try:
                return schema.model_validate(corrected)
            except ValidationError:
                if recover_invalid is None:
                    raise
                return schema.model_validate(recover_invalid(corrected))
