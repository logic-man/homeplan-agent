from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field

from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.skill_schema import SkillSpec, RiskLevel
from homeplan_agent.schemas.safety_rule import SafetyRule
from homeplan_agent.schemas.task_graph import TaskGraph, TaskType


class RuntimeState(BaseModel):
    task_id: str
    user_command: str
    task_type: TaskType = "unknown"
    risk_level: RiskLevel = "low"
    scene: Optional[HomeScene] = None
    skill_library: dict[str, SkillSpec] = Field(default_factory=dict)
    safety_rules: list[SafetyRule] = Field(default_factory=list)
    affordance_report: dict = Field(default_factory=dict)
    task_graph: Optional[TaskGraph] = None
    validation_report: dict = Field(default_factory=dict)
    retry_count: int = 0
    max_retries: int = 2
    human_request: Optional[dict] = None
    final_output: Optional[dict] = None
