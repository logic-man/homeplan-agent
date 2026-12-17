from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

from homeplan_agent.schemas.skill_schema import RiskLevel

TaskType = Literal[
    "pick_and_place",
    "search",
    "tidy_up",
    "clean",
    "interact",
    "scene_qa",
    "unsafe_task",
    "unknown",
]


class TaskStep(BaseModel):
    step_id: str
    skill: str
    args: dict = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    expected_result: str = ""
    risk_level: RiskLevel = "low"


class TaskGraph(BaseModel):
    goal: str
    task_type: TaskType = "unknown"
    steps: list[TaskStep] = Field(default_factory=list)
