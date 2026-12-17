from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.llm_agent_outputs import ExecutionMonitorOutput


class LLMExecutionMonitorAgent(BaseLLMAgent):
    """LLM-driven execution monitor that analyzes failures and suggests recovery."""

    def run(self, execution_report=None, **kwargs) -> AgentMessage:
        self.agent_id = "llm_execution_monitor_agent"

        try:
            report_context = json.dumps(
                execution_report.model_dump() if hasattr(execution_report, "model_dump") else (execution_report or {}),
                ensure_ascii=False, indent=2,
            )

            system_prompt = load_prompt("execution_monitor")
            user_prompt = f"## 执行报告\n{report_context}"

            user_prompt = f"[agent=execution_monitor]\n{user_prompt}"
            output = self._request_output(ExecutionMonitorOutput, system_prompt, user_prompt)

            return AgentMessage(
                agent_id=self.agent_id,
                status=output.status,
                confidence=output.confidence,
                current_context=output.reasoning,
                output_payload={
                    "recommended_recovery": [r.model_dump() for r in output.recommended_recovery],
                    "failure_analysis": output.failure_analysis,
                },
                errors=[{"type": "execution_failure", "message": output.failure_analysis}] if output.failure_analysis else [],
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc
