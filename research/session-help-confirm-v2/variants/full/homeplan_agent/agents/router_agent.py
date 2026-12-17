from __future__ import annotations

from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.task_graph import TaskType
from homeplan_agent.schemas.skill_schema import RiskLevel

HIGH_RISK_KEYWORDS = ["刀", "火", "热水", "药", "清洁剂", "化学品"]


class HomeRouterAgent:
    """Routes user commands to task types and assesses risk levels."""

    def __init__(self):
        self.agent_id = "home_router_agent"

    def run(self, user_command: str) -> AgentMessage:
        task_type = self._classify(user_command)
        risk_level = self._assess_risk(user_command, task_type)
        context = self._build_context(task_type, risk_level)

        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.8,
            task_type=task_type,
            risk_level=risk_level,
            current_context=context,
        )

    def _classify(self, command: str) -> TaskType:
        has_high_risk = any(kw in command for kw in HIGH_RISK_KEYWORDS)

        if any(kw in command for kw in ["放到", "拿到", "收起来", "移动到"]):
            base = "pick_and_place"
        elif any(kw in command for kw in ["找", "看看有没有", "在哪里"]):
            base = "search"
        elif any(kw in command for kw in ["整理", "收拾", "清理桌面"]):
            base = "tidy_up"
        else:
            base = "unknown"

        if has_high_risk and base != "search":
            return "unsafe_task"
        return base

    def _assess_risk(self, command: str, task_type: TaskType) -> RiskLevel:
        if task_type == "unsafe_task":
            return "high"
        if any(kw in command for kw in HIGH_RISK_KEYWORDS):
            return "high"
        if any(kw in command for kw in ["打碎", "易碎", "玻璃"]):
            return "medium"
        if any(kw in command for kw in ["杯子", "碗", "瓶", "液体"]):
            return "medium"
        return "low"

    def _build_context(self, task_type: TaskType, risk_level: RiskLevel) -> str:
        if task_type == "unsafe_task":
            return "任务涉及高风险物体，需要人类确认。"
        if task_type == "pick_and_place":
            return "任务涉及移动和抓取物体，需要进行场景解析和安全检查。"
        if task_type == "search":
            return "任务为搜索类型，需要在场景中定位物体。"
        if task_type == "tidy_up":
            return "任务为整理类型，需要解析目标区域。"
        return "任务类型未知，尝试默认规划流程。"
