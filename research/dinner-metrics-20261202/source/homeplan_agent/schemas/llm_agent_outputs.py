"""Pydantic schemas for LLM agent structured outputs.

Each LLM agent produces a typed output that is validated against these models.
This provides the "Schema负责结构约束" layer of the dual-validation architecture.
"""

from __future__ import annotations

from typing import Optional, Literal
from pydantic import BaseModel, Field, PrivateAttr, model_validator

from homeplan_agent.schemas.skill_schema import RiskLevel
from homeplan_agent.schemas.task_graph import TaskType


# ---- Router Agent ----

class MemoryManagementIntent(BaseModel):
    action: Literal["list", "revoke"]


class CapabilityProbe(BaseModel):
    reference: str = Field(description="Exact object reference present in the current instruction")
    capability: Literal["can_fill_with_liquid", "dirtyable", "openable", "pickupable", "toggleable"]


class CapabilityDiagnosis(BaseModel):
    probe: CapabilityProbe | None = None


class PreferenceTurnIntent(BaseModel):
    action: Literal["none", "list", "revoke", "remember", "apply"] = "none"
    standalone: bool = False


class RouterOutput(BaseModel):
    """LLM Router agent output: task classification and risk assessment."""

    task_type: TaskType = Field(
        description="Classified task type: pick_and_place, search, tidy_up, unsafe_task, unknown"
    )
    risk_level: RiskLevel = Field(
        description="Assessed risk level: low, medium, high"
    )
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning: str = Field(default="", description="LLM's reasoning for this classification")
    memory_request: Literal["none", "list", "revoke", "remember"] = "none"
    requests_physical_action: bool = False
    uses_personal_preference: bool = False
    requires_turn_context: bool | None = Field(default=None, description="理解当前指令是否需要引用之前的对话或任务结果")
    unsafe_outcome: bool = Field(default=False, description="The requested final state itself creates lasting danger.")
    requires_human: bool = Field(default=False)


# ---- Affordance Agent ----

class AffordanceObject(BaseModel):
    object_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    category: str = ""
    location: str = ""
    visible: bool = True
    reachable: bool = True
    graspable: bool = False
    fragile: bool = False
    contains_liquid: Optional[str | bool] = None
    estimated_weight_kg: Optional[float] = None
    receptacle: bool = False


class AffordanceCheck(BaseModel):
    check_type: str
    target: str = ""
    success: bool


class AffordanceOutput(BaseModel):
    """LLM Affordance agent output: resolved objects and affordance checks."""

    source_object: Optional[AffordanceObject] = Field(default=None)
    target_object: Optional[AffordanceObject] = Field(default=None)
    affordance_checks: list[AffordanceCheck] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning: str = Field(default="")
    requires_human: bool = Field(default=False)
    human_question: str = Field(default="")


# ---- Planner Agent ----

class LLMTaskStep(BaseModel):
    step_id: str
    skill: str
    args: dict = Field(default_factory=dict)
    preconditions: list[str] = Field(default_factory=list)
    expected_result: str = ""
    risk_level: RiskLevel = "low"


class PlannerOutput(BaseModel):
    """LLM Planner agent output: task graph with steps."""

    goal: str
    task_type: TaskType = "unknown"
    steps: list[LLMTaskStep] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning: str = Field(default="")


# ---- Safety Verifier Agent ----

class VerificationError(BaseModel):
    error_type: str
    step_id: str = ""
    message: str
    recommended_fix: Optional[dict] = Field(default=None)


class SafetyVerifierOutput(BaseModel):
    """LLM Safety Verifier agent output: validation results."""

    unsafe_outcome: bool = False
    status: str = Field(description="SUCCESS, RETRY, or HALT_FOR_HUMAN")
    success: bool
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    errors: list[VerificationError] = Field(default_factory=list)
    warnings: list[dict] = Field(default_factory=list)
    reasoning: str = Field(default="")


# ---- Plan Repair Agent ----

class PlanRepairOutput(BaseModel):
    """LLM Plan Repair agent output: repaired plan."""

    status: str = Field(description="SUCCESS, HALT_FOR_HUMAN, or FAILED")
    success: bool
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    repaired_steps: list[LLMTaskStep] = Field(default_factory=list)
    repairs_applied: list[str] = Field(default_factory=list)
    reasoning: str = Field(default="")


# ---- Human Agent ----

class HumanAgentOutput(BaseModel):
    """LLM Human Agent output: human-in-the-loop interaction request."""

    status: str = Field(default="HALT_FOR_HUMAN")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    question: str
    options: list[str] = Field(default_factory=list)
    reason: str = ""
    reasoning: str = Field(default="")


# ---- Execution Monitor Agent ----

class RecoveryRecommendation(BaseModel):
    skill: str = ""
    operation: str = ""
    reason: str = ""


class ExecutionMonitorOutput(BaseModel):
    """LLM Execution Monitor agent output: failure analysis and recovery."""

    status: str = Field(description="SUCCESS, RETRY, or HALT_FOR_HUMAN")
    success: bool
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    failure_analysis: str = Field(default="")
    recommended_recovery: list[RecoveryRecommendation] = Field(default_factory=list)
    reasoning: str = Field(default="")


# ---- Task Understanding Agent ----

class ParsedObject(BaseModel):
    name: str
    type: str = ""
    role: str = ""  # source, target, or search_target


class TaskUnderstandingOutput(BaseModel):
    """LLM Task Understanding agent output: parsed command semantics."""

    task_type: str = Field(default="unknown")
    goal: str = ""
    parsed_objects: list[ParsedObject] = Field(default_factory=list)
    parsed_actions: list[str] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning: str = Field(default="")


# ---- Error Classifier ----

class ErrorClassification(BaseModel):
    """Structured error classification from ErrorClassifier."""

    category: str = Field(description="Error category: object_not_visible, precondition_failed, etc.")
    severity: str = Field(description="recoverable, needs_replan, needs_human, fatal")
    recovery_strategy: str = Field(description="retry_step, insert_pre_step, scan_area, ask_human, etc.")
    recovery_actions: list[str] = Field(default_factory=list)
    auto_recoverable: bool = False
    human_question: str | None = None
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)


# ---- Scene Interpreter Agent ----

class SpatialRelationship(BaseModel):
    source_id: str
    target_id: str
    relation: str = ""  # on, inside, near, visible, reachable
    description: str = ""


class ObjectState(BaseModel):
    object_id: str
    state_summary: str = ""
    is_container: bool = False
    is_open: bool | None = None
    contains_liquid: bool | None = None
    fill_liquid: str | None = None

    @model_validator(mode="before")
    @classmethod
    def normalize_liquid_observation(cls, data):
        if not isinstance(data, dict):
            return data
        value = data.get("contains_liquid")
        if not isinstance(value, str):
            return data
        label = value.strip().lower()
        presence = {"yes": True, "true": True, "no": False, "false": False,
                    "empty": False, "unknown": None, "未知": None, "": None}
        if label in presence:
            return {**data, "contains_liquid": presence[label]}
        if label in {"water", "coffee", "wine", "清水", "咖啡", "葡萄酒"}:
            return {**data, "contains_liquid": True, "fill_liquid": data.get("fill_liquid") or label}
        return data


class TaskConstraint(BaseModel):
    constraint_type: str = ""  # safety, reachability, liquid, fragility, ambiguity
    description: str = ""
    affected_object_ids: list[str] = Field(default_factory=list)
    requires_human: bool = False


class SceneInterpreterOutput(BaseModel):
    """LLM Scene Interpreter agent output: semantic scene understanding."""

    spatial_relationships: list[SpatialRelationship] = Field(default_factory=list)
    object_states: list[ObjectState] = Field(default_factory=list)
    task_constraints: list[TaskConstraint] = Field(default_factory=list)
    ambiguity_notes: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    reasoning: str = Field(default="")


# ---- Object Grounding Agent ----

class GroundedObject(BaseModel):
    """A single grounded object selection with reasoning."""
    object_id: str
    name: str
    category: str = ""
    reasoning: str = ""


class GroundingChoice(BaseModel):
    label: str
    source_object_id: str | None = None
    target_object_id: str | None = None


class RequestedCondition(BaseModel):
    predicate: Literal["object_at_target", "object_closed", "object_opened", "not_holding", "keep_in_place", "keep_off", "keep_other_instances", "keep_other_objects", "object_clean", "object_filled_water", "object_empty_liquid"]
    object_id: str = ""
    target: str = ""


class OrderedGoalDecision(BaseModel):
    ordered: bool = Field(description="True only if the current user explicitly orders both changes on this object")
    final_predicate: str = ""
    evidence: str = Field(default="", description="Exact quote from the current request showing the order")


class DisposalCondition(BaseModel):
    """User-stated condition on this operation, never permission to execute it."""
    object_id: str
    liquid: Literal["water", "coffee", "wine"]


class ObjectGroundingOutput(BaseModel):
    """LLM Object Grounding agent output: selects source/target from full scene graph.

    The LLM receives ALL interactive objects from the scene graph plus the user
    command, and returns its best guess for which objects to interact with.
    When multiple valid candidates exist, they are listed in alternatives and
    needs_human is set to True so the orchestrator can ask the user to choose.
    """

    needs_prior_identity: bool = Field(default=False, description="本轮必须依靠上一轮操作才能确定物体身份；单靠当前可见状态无法确定。")
    disposal_conditions: list[DisposalCondition] = Field(default_factory=list)

    @property
    def state_only(self):
        predicates = {goal.predicate for goal in self.requested_conditions}
        return "object_at_target" not in predicates and bool(predicates & {
            "object_clean", "object_filled_water", "object_empty_liquid", "object_opened", "object_closed"
        })

    _confirmed: dict[str, str] = PrivateAttr(default_factory=dict)
    _no_candidates: bool = PrivateAttr(default=False)
    requested_conditions: list[RequestedCondition] = Field(default_factory=list)

    selected_source: GroundedObject | None = Field(
        default=None, description="Best source object to pick up / interact with"
    )
    selected_target: GroundedObject | None = Field(
        default=None, description="Best target receptacle / location to place at"
    )
    intermediate_objects: list[GroundedObject] = Field(
        default_factory=list,
        description="Objects that need intermediate actions (e.g. open fridge before grasping egg)"
    )
    alternative_sources: list[GroundedObject] = Field(default_factory=list)
    alternative_targets: list[GroundedObject] = Field(default_factory=list)
    ambiguity_notes: list[str] = Field(
        default_factory=list,
        description="Human-readable descriptions of why multiple candidates exist"
    )
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    needs_human: bool = Field(
        default=False,
        description="True if the LLM is unsure and needs human disambiguation"
    )
    human_question: str = Field(
        default="",
        description="Natural language question to ask the user for disambiguation"
    )
    human_options: list[GroundingChoice] = Field(default_factory=list)
    reasoning: str = Field(default="")


# ---- Re-Planning Context ----

class ReplanContext(BaseModel):
    """Context passed to the Planner for re-planning after execution failure.

    Contains everything the planner needs to understand what went wrong
    and what the human wants to do about it.
    """

    original_command: str = Field(default="", description="The original user command")
    previous_plan: dict = Field(default_factory=dict, description="The failed task_graph")
    failed_step_id: str = Field(default="", description="Which step failed")
    failed_skill: str = Field(default="", description="The skill that failed")
    error_type: str = Field(default="", description="Machine-readable error type")
    error_message: str = Field(default="", description="Human-readable error description")
    error_classification: ErrorClassification | None = Field(
        default=None, description="Structured error classification"
    )
    human_feedback: str = Field(
        default="", description="Human's response to a recovery question"
    )
    human_choice: str = Field(
        default="", description="Human's selected alternative (e.g., object ID)"
    )
    executed_step_count: int = Field(
        default=0, description="Number of steps that executed successfully before failure"
    )
