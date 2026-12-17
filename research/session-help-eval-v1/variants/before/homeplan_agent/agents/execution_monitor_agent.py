from __future__ import annotations

from typing import Any

from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.execution_report import ExecutionReport
from homeplan_agent.runtime.error_classifier import ErrorClassifier


class ExecutionMonitorAgent:
    """Analyzes execution failures and recommends recovery actions."""

    def __init__(self):
        self.agent_id = "execution_monitor_agent"
        self._classifier = ErrorClassifier()

    def run(self, execution_report: ExecutionReport) -> AgentMessage:
        if execution_report.success:
            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=1.0,
                current_context="符号执行成功完成，所有步骤通过。",
            )

        failure_reason = execution_report.failure_reason or ""
        recommendations = self._build_recommendations(execution_report)

        return AgentMessage(
            agent_id=self.agent_id,
            status="RETRY",
            confidence=0.5,
            current_context=f"符号执行在 {execution_report.failed_step_id} 失败：{failure_reason}。",
            output_payload={
                "recommended_recovery": recommendations,
                "failed_step_id": execution_report.failed_step_id,
            },
            errors=[{"type": "execution_failure", "message": failure_reason}],
        )

    def _build_recommendations(self, report: ExecutionReport) -> list[dict[str, Any]]:
        failure = report.failure_reason or ""

        # Use the failed step's own recovery recommendations if available
        for sr in report.step_results:
            if sr.step_id == report.failed_step_id and sr.recommended_recovery:
                return sr.recommended_recovery

        # Try ErrorClassifier for structured classification
        classification = self._classifier.classify(
            failure_reason=failure,
            error_type=getattr(
                next((sr for sr in report.step_results if sr.step_id == report.failed_step_id), None),
                'error_type', None
            ) if report.failed_step_id else None,
            failed_skill=getattr(
                next((sr for sr in report.step_results if sr.step_id == report.failed_step_id), None),
                'skill', ""
            ) if report.failed_step_id else "",
        )
        if classification.auto_recoverable:
            return [
                {"skill": action, "reason": f"Auto-recoverable: {classification.category}"}
                for action in classification.recovery_actions
            ]

        # Fallback: build from failure_reason string
        recs: list[dict[str, Any]] = []

        if "not visible" in failure or "not_visible" in failure:
            recs.append({"skill": "scan_area", "reason": "目标物体不可见，先扫描区域。"})
        if "not reachable" in failure or "not_reachable" in failure:
            recs.append({"skill": "navigate", "reason": "目标不可达，先导航到物体附近。"})
            recs.append({"skill": "ask_human", "reason": "如果导航后仍不可达，请求人类协助。"})
        if "not graspable" in failure or "not_graspable" in failure:
            recs.append({"skill": "ask_human", "reason": "物体不可抓取，需人类判断。"})
        if "not holding" in failure or "robot_not_holding" in failure:
            recs.append({
                "operation": "insert_before",
                "before_skill": "place",
                "skill": "grasp",
                "reason": "放置物体前，机器人必须先抓取该物体。",
            })
        if "not empty" in failure or "hand_not_empty" in failure:
            recs.append({"skill": "place", "reason": "先放下手中物体。"})
            recs.append({"skill": "ask_human", "reason": "请求人类确认如何处理手中物体。"})
        if "not a receptacle" in failure or "not_receptacle" in failure:
            recs.append({"skill": "ask_human", "reason": "目标位置不可放置，需要人类重新指定目标。"})
        if "missing_inspection" in failure or "NOT been inspected" in failure:
            recs.append({
                "operation": "insert_before",
                "before_skill": "grasp",
                "skill": "inspect_object",
                "reason": "搬运液体容器前必须先执行 inspect_object。",
            })
        if "payload" in failure:
            recs.append({"skill": "ask_human", "reason": "物体超重，需要人类确认。"})
        if "dangerous" in failure:
            recs.append({"skill": "ask_human", "reason": "涉及危险物体，必须人类确认。"})

        return recs
