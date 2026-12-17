from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field

RiskLevel = Literal["low", "medium", "high"]


class SkillSpec(BaseModel):
    skill: str
    description: str
    required_args: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    risk_level: RiskLevel = "low"
