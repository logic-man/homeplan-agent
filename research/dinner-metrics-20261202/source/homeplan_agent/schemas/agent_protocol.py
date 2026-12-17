from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field

AgentStatus = Literal[
    "SUCCESS",
    "RETRY",
    "HALT_FOR_HUMAN",
    "FAILED",
]


class AgentMessage(BaseModel):
    task_id: str = Field(default="", description="Unique task identifier")
    agent_id: str = Field(default="", description="Name of the agent producing this message")
    status: AgentStatus = Field(default="SUCCESS")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    current_context: str = Field(default="")
    task_type: Optional[str] = Field(default=None)
    risk_level: Optional[str] = Field(default=None)
    output_payload: dict = Field(default_factory=dict)
    errors: list[dict] = Field(default_factory=list)
    warnings: list[dict] = Field(default_factory=list)
    human_request: Optional[dict] = Field(default=None)
