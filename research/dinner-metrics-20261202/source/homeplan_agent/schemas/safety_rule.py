from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field

from homeplan_agent.schemas.skill_schema import RiskLevel


class SafetyRule(BaseModel):
    rule_id: str
    name: str
    condition_type: str
    severity: RiskLevel = "medium"
    description: str
    required_skill: Optional[str] = None
    dangerous_categories: list[str] = Field(default_factory=list)
    threshold_m: Optional[float] = None
