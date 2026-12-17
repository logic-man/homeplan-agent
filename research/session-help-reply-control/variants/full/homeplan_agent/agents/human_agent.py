from __future__ import annotations

from homeplan_agent.schemas.agent_protocol import AgentMessage


class HumanAgent:
    """Generates human-in-the-loop requests for tasks that require human judgment."""

    def __init__(self):
        self.agent_id = "human_agent"

    def run(self, context: dict | None = None, reason: str = "") -> AgentMessage:
        ctx = context or {}

        # If there is already a human_request in the context, use it
        existing_request = ctx.get("human_request")
        if existing_request:
            return AgentMessage(
                agent_id=self.agent_id,
                status="HALT_FOR_HUMAN",
                confidence=1.0,
                current_context=reason or "需要人类介入。",
                human_request=existing_request,
            )

        errors = ctx.get("errors", [])
        error_msgs = [e.get("message", str(e)) for e in errors]

        request = {
            "question": ctx.get("question", "任务需要人类确认。"),
            "options": ctx.get("options", ["允许", "不允许"]),
            "reason": reason or "; ".join(error_msgs) if error_msgs else "系统无法自主完成该任务。",
        }

        return AgentMessage(
            agent_id=self.agent_id,
            status="HALT_FOR_HUMAN",
            confidence=1.0,
            current_context=reason or "需要人类介入。",
            human_request=request,
        )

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
