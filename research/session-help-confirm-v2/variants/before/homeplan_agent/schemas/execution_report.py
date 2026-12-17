from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class StepExecutionResult(BaseModel):
    step_id: str
    skill: str
    args: dict[str, Any] = Field(default_factory=dict)

    success: bool = False
    status: Literal["SUCCESS", "FAILED", "HALT_FOR_HUMAN"] = "SUCCESS"

    preconditions_checked: list[dict[str, Any]] = Field(default_factory=list)
    expected_result_checked: dict[str, Any] | None = None

    pre_state_summary: dict[str, Any] = Field(default_factory=dict)
    post_state_summary: dict[str, Any] = Field(default_factory=dict)
    state_diff: dict[str, Any] = Field(default_factory=dict)

    error_type: str | None = None
    error_message: str | None = None
    recommended_recovery: list[dict[str, Any]] = Field(default_factory=list)


class ExecutionReport(BaseModel):
    task_id: str
    executor: Literal["symbolic"] = "symbolic"
    status: Literal["SUCCESS", "FAILED", "HALT_FOR_HUMAN"] = "FAILED"

    task_type: str | None = None
    goal: str | None = None

    success: bool = False
    goal_success: bool = False

    total_steps: int = 0
    executed_steps: int = 0

    failed_step_id: str | None = None
    failure_reason: str | None = None

    step_results: list[StepExecutionResult] = Field(default_factory=list)

    initial_state_summary: dict[str, Any] = Field(default_factory=dict)
    final_state_summary: dict[str, Any] = Field(default_factory=dict)

    recommended_recovery: list[dict[str, Any]] = Field(default_factory=list)
