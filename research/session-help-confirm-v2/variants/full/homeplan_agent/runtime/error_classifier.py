"""Structured error classifier for execution failures.

Maps raw error types from symbolic/AI2-THOR execution into standardized categories
with severity, recovery strategy, and auto-recoverability flags.
"""

from __future__ import annotations

import enum
from typing import Any

from homeplan_agent.schemas.llm_agent_outputs import ErrorClassification


class ErrorSeverity(str, enum.Enum):
    RECOVERABLE = "recoverable"
    NEEDS_REPLAN = "needs_replan"
    NEEDS_HUMAN = "needs_human"
    FATAL = "fatal"


class RecoveryStrategy(str, enum.Enum):
    RETRY_STEP = "retry_step"
    INSERT_PRE_STEP = "insert_pre_step"
    SCAN_AREA = "scan_area"
    NAVIGATE_CLOSER = "navigate_closer"
    ASK_HUMAN = "ask_human"
    SKIP_STEP = "skip_step"
    FULL_REPLAN = "full_replan"
    PLACE_HELD_OBJECT = "place_held_object"


# Mapping: error_type → (category, severity, recovery_strategy, auto_recoverable, recovery_actions)
_CLASSIFICATION_TABLE: dict[str, tuple[str, str, str, bool, list[str]]] = {
    "pddl_validation_failed": (
        "pddl_validation_failed", "needs_replan", "full_replan", True,
        ["full_replan"],
    ),
    "object_not_visible": (
        "object_not_visible", "recoverable", "scan_area", True,
        ["scan_area", "retry_step"],
    ),
    "object_not_reachable": (
        "object_not_reachable", "recoverable", "navigate_closer", True,
        ["navigate", "retry_step"],
    ),
    "object_not_graspable": (
        "object_not_graspable", "needs_human", "ask_human", False,
        ["ask_human"],
    ),
    "target_not_receptacle": (
        "target_not_receptacle", "needs_human", "ask_human", False,
        ["ask_human", "full_replan"],
    ),
    "robot_not_holding_object": (
        "robot_not_holding_object", "recoverable", "insert_pre_step", True,
        ["grasp", "retry_step"],
    ),
    "robot_hand_not_empty": (
        "robot_hand_not_empty", "recoverable", "place_held_object", True,
        ["place", "retry_step"],
    ),
    "payload_exceeded": (
        "payload_exceeded", "needs_human", "ask_human", False,
        ["ask_human"],
    ),
    "missing_inspection": (
        "missing_inspection", "recoverable", "insert_pre_step", True,
        ["inspect_object", "retry_step"],
    ),
    "target_not_found": (
        "target_not_found", "recoverable", "scan_area", True,
        ["scan_area", "retry_step"],
    ),
    "object_not_found": (
        "object_not_found", "recoverable", "scan_area", True,
        ["scan_area", "retry_step"],
    ),
    "precondition_failed": (
        "precondition_failed", "needs_replan", "full_replan", False,
        ["full_replan"],
    ),
    "execution_exception": (
        "execution_exception", "needs_human", "ask_human", False,
        ["ask_human"],
    ),
    "human_confirmation_required": (
        "human_confirmation_required", "needs_human", "ask_human", False,
        ["ask_human"],
    ),
    "ai2thor_action_failed": (
        "execution_exception", "needs_human", "ask_human", False,
        ["ask_human"],
    ),
    "step_timeout": (
        "execution_exception", "needs_human", "ask_human", False,
        ["ask_human"],
    ),
    "navigate_failed": (
        "object_not_reachable", "recoverable", "navigate_closer", True,
        ["navigate", "retry_step"],
    ),
    "unknown_skill": (
        "unknown_skill", "fatal", "ask_human", False,
        ["ask_human"],
    ),
}

# String-match fallbacks in failure_reason
_STRING_FALLBACKS: list[tuple[list[str], str]] = [
    (["not visible", "not_visible"], "object_not_visible"),
    (["not reachable", "not_reachable"], "object_not_reachable"),
    (["not graspable", "not_graspable"], "object_not_graspable"),
    (["not a receptacle", "not_receptacle", "not receptacle"], "target_not_receptacle"),
    (["not holding", "robot_not_holding"], "robot_not_holding_object"),
    (["not empty", "hand_not_empty"], "robot_hand_not_empty"),
    (["payload", "weight", "太重"], "payload_exceeded"),
    (["missing_inspection", "NOT been inspected", "未检查"], "missing_inspection"),
    (["not found", "not_found", "not exist", "does not exist"], "object_not_found"),
    (["precondition", "前置条件"], "precondition_failed"),
    (["human", "confirmation"], "human_confirmation_required"),
    (["timeout"], "execution_exception"),
    (["unknown skill"], "unknown_skill"),
]


class ErrorClassifier:
    """Classifies execution errors into standardized categories with recovery guidance."""

    def classify(
        self,
        failure_reason: str = "",
        error_type: str | None = None,
        failed_skill: str = "",
        step_args: dict[str, Any] | None = None,
        step_context: dict[str, Any] | None = None,
    ) -> ErrorClassification:
        """Classify an execution error and return structured classification.

        Args:
            failure_reason: Human-readable failure description (used as fallback).
            error_type: Machine-readable error type from executor (preferred).
            failed_skill: The skill that failed (e.g., 'grasp', 'navigate').
            step_args: The args dict from the failed step.
            step_context: Additional context (pre-conditions, state summary, etc.).

        Returns:
            ErrorClassification with category, severity, recovery_strategy, etc.
        """
        category = "unknown"
        severity = "needs_human"
        recovery_strategy = "ask_human"
        auto_recoverable = False
        recovery_actions: list[str] = ["ask_human"]
        human_question: str | None = None
        confidence = 0.5

        # 1. Exact error_type match
        if error_type and error_type in _CLASSIFICATION_TABLE:
            category, severity, recovery_strategy, auto_recoverable, recovery_actions = (
                _CLASSIFICATION_TABLE[error_type]
            )
            confidence = 0.9

        # 2. String-match fallback on failure_reason
        else:
            for patterns, cat in _STRING_FALLBACKS:
                if any(p in failure_reason for p in patterns):
                    if cat in _CLASSIFICATION_TABLE:
                        category, severity, recovery_strategy, auto_recoverable, recovery_actions = (
                            _CLASSIFICATION_TABLE[cat]
                        )
                        confidence = 0.6
                        break

        # 3. Context-sensitive overrides
        if failed_skill == "grasp" and recovery_strategy == "insert_pre_step":
            recovery_actions = ["inspect_object", "retry_step"]
        if error_type == "ai2thor_action_failed":
            auto_recoverable = False
        if severity == "needs_human":
            human_question = self._build_human_question(
                category, failed_skill, failure_reason, step_args
            )

        return ErrorClassification(
            category=category,
            severity=severity,
            recovery_strategy=recovery_strategy,
            recovery_actions=recovery_actions,
            auto_recoverable=auto_recoverable,
            human_question=human_question,
            confidence=confidence,
        )

    def _build_human_question(
        self,
        category: str,
        failed_skill: str,
        failure_reason: str,
        step_args: dict[str, Any] | None,
    ) -> str:
        questions = {
            "object_not_graspable": "物体不可抓取，是否跳过此步骤或更换目标？",
            "target_not_receptacle": "目标位置无法放置，请重新指定放置目标。",
            "payload_exceeded": "物体重量超出机器人在载限制，是否仍要尝试？",
            "execution_exception": f"执行 {failed_skill} 时发生异常：{failure_reason}，请人工确认如何处理。",
            "human_confirmation_required": "任务需要人类确认后才能继续。",
            "unknown_skill": f"未知技能 {failed_skill}，请检查任务计划。",
        }
        return questions.get(category, f"执行 {failed_skill} 失败：{failure_reason}，请人工介入处理。")
