from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


class AI2ThorLowLevelAction(BaseModel):
    action: str
    args: dict[str, Any] = Field(default_factory=dict)
    success: bool = False
    error_message: str | None = None


class AI2ThorStepResult(BaseModel):
    step_id: str
    skill: str
    args: dict[str, Any] = Field(default_factory=dict)
    success: bool = False
    status: Literal["SUCCESS", "FAILED", "HALT_FOR_HUMAN"] = "FAILED"
    low_level_actions: list[AI2ThorLowLevelAction] = Field(default_factory=list)
    error_type: str | None = None
    error_message: str | None = None
    graph_before_summary: dict[str, Any] = Field(default_factory=dict)
    graph_after_summary: dict[str, Any] = Field(default_factory=dict)


class AI2ThorExecutionReport(BaseModel):
    task_id: str
    simulator: Literal["ai2thor"] = "ai2thor"
    scene_id: str
    status: Literal["SUCCESS", "FAILED", "HALT_FOR_HUMAN"] = "FAILED"
    success: bool = False
    goal_success: bool = False
    goal_condition_success: float = 0.0
    total_steps: int = 0
    executed_steps: int = 0
    failed_step_id: str | None = None
    failure_reason: str | None = None
    failure_stage: str = ""
    step_results: list[AI2ThorStepResult] = Field(default_factory=list)
    validation_report: dict[str, Any] = Field(default_factory=dict)
    object_bindings: dict[str, str] = Field(default_factory=dict)
    final_scene_graph_path: str | None = None
    goal_check_report: dict[str, Any] = Field(default_factory=dict)
    execution_audit: dict[str, Any] = Field(default_factory=dict)
