from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.llm_agent_outputs import HumanAgentOutput


class LLMHumanAgent(BaseLLMAgent):
    """LLM-driven human interaction agent for generating help requests."""

    def run(self, context: dict | None = None, reason: str = "", **kwargs) -> AgentMessage:
        self.agent_id = "llm_human_agent"
        ctx = context or {}

        # If there is already a human_request in the context, use it directly
        existing_request = ctx.get("human_request")
        if existing_request:
            return AgentMessage(
                agent_id=self.agent_id,
                status="HALT_FOR_HUMAN",
                confidence=1.0,
                current_context=reason or "需要人类介入。",
                human_request=existing_request,
            )

        try:
            context_info = json.dumps({
                "errors": ctx.get("errors", []),
                "reason": reason,
                "current_context": ctx.get("current_context", ""),
            }, ensure_ascii=False, indent=2)

            system_prompt = load_prompt("human")
            user_prompt = f"## 当前情境\n{context_info}"

            user_prompt = f"[agent=human]\n{user_prompt}"
            output = self._request_output(HumanAgentOutput, system_prompt, user_prompt)

            return AgentMessage(
                agent_id=self.agent_id,
                status="HALT_FOR_HUMAN",
                confidence=output.confidence,
                current_context=output.reasoning,
                human_request={
                    "question": output.question,
                    "options": output.options,
                    "reason": output.reason,
                },
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc


    def ask(self, question: str, options: list[str] | None = None, reason: str = "") -> AgentMessage:
        return AgentMessage(
            agent_id=self.agent_id,
            status="HALT_FOR_HUMAN",
            confidence=1.0,
            current_context=question,
            human_request={
                "question": question,
                "options": options or [],
                "reason": reason,
            },
        )

    def ask_disambiguation(
        self,
        question: str,
        candidates: list[dict],
        context: str = "",
    ) -> AgentMessage:
        """Ask human to disambiguate between multiple object candidates.

        Used when the LLM Object Grounder finds multiple matching objects
        and needs the human to pick one.

        Args:
            question: Natural language question (e.g. "场景中有3个杯子，你指的是哪一个？")
            candidates: List of candidate objects with object_id, name, category, location
            context: Additional context about the task
        """
        self.agent_id = "llm_human_agent"
        options = []
        for i, c in enumerate(candidates, 1):
            label = f"{c.get('name', '')} ({c.get('category', '')})"
            if c.get("location"):
                label += f" - {c['location']}"
            options.append(f"{i}. {label} [ID: {c.get('object_id', '')}]")

        return AgentMessage(
            agent_id=self.agent_id,
            status="HALT_FOR_HUMAN",
            confidence=1.0,
            current_context=context or "需要人类消歧物体选择。",
            human_request={
                "question": question,
                "options": options,
                "reason": context or "场景中存在多个匹配物体。",
                "candidates": candidates,
                "interaction_type": "disambiguation",
            },
        )

    def ask_recovery(
        self,
        failed_step_id: str,
        failed_skill: str,
        error_message: str,
        error_classification: dict | None = None,
        available_alternatives: list[str] | None = None,
    ) -> AgentMessage:
        """Ask human how to recover from an execution failure.

        Used when AI2-THOR execution fails and the system needs human
        guidance on how to proceed.

        Args:
            failed_step_id: Which step failed
            failed_skill: The skill that failed
            error_message: What went wrong
            error_classification: Structured error classification from ErrorClassifier
            available_alternatives: Alternative object IDs or strategies
        """
        self.agent_id = "llm_human_agent"
        severity = (error_classification or {}).get("severity", "unknown")
        recovery = (error_classification or {}).get("recovery_strategy", "ask_human")

        options = ["重试当前步骤", "跳过此步骤", "重新规划", "取消任务"]
        if available_alternatives:
            options = available_alternatives + options

        question = (
            f"执行步骤 {failed_step_id} ({failed_skill}) 时出错：{error_message}\n"
            f"错误严重程度: {severity}，推荐恢复策略: {recovery}\n"
            f"请问如何继续？"
        )

        return AgentMessage(
            agent_id=self.agent_id,
            status="HALT_FOR_HUMAN",
            confidence=1.0,
            current_context=f"执行失败于 {failed_step_id}: {error_message}",
            human_request={
                "question": question,
                "options": options,
                "reason": f"步骤 {failed_step_id} 执行失败，需要人类决策。",
                "failed_step_id": failed_step_id,
                "failed_skill": failed_skill,
                "error_classification": error_classification,
                "interaction_type": "recovery",
            },
        )
