"""PlanningPreconditionGuard - enforces that Planner only runs with grounded context.

This is a hard architectural guard — Planner must NEVER receive raw user_command
without first going through the grounding pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class PlanningPreconditionError(RuntimeError):
    """Raised when planning preconditions are not met."""

    def __init__(self, reason: str, missing: list[str] | None = None):
        self.reason = reason
        self.missing = missing or []
        super().__init__(reason)


@dataclass
class PreconditionResult:
    """Result of precondition validation."""

    passed: bool
    reason: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


class PlanningPreconditionGuard:
    """Validates that all preconditions for planning are met.

    Required preconditions (in order):
    1. Scene graph must exist and be valid
    2. Task-relevant subgraph must be retrieved
    3. Scene grounding context must be built
    4. Planner input must reference grounded object IDs
    5. No unresolved ambiguities that block planning
    """

    # Minimum grounding confidence to proceed automatically
    MIN_GROUNDING_CONFIDENCE = 0.3

    @staticmethod
    def validate_before_planning(
        grounding_context: Any,  # SceneGroundingContext
        user_command: str,
    ) -> PreconditionResult:
        """Validate all planning preconditions.

        Args:
            grounding_context: The SceneGroundingContext from the grounding pipeline
            user_command: The original user command (for reference only)

        Returns:
            PreconditionResult with pass/fail status

        Raises:
            PlanningPreconditionError if a hard precondition is violated
        """
        from homeplan_agent.schemas.scene_grounding import SceneGroundingContext

        warnings: list[str] = []

        # 1. Grounding context must exist
        if grounding_context is None:
            raise PlanningPreconditionError(
                "No scene grounding context provided. "
                "Planner must receive grounded context, not raw user_command. "
                "Run the grounding pipeline first."
            )

        if not isinstance(grounding_context, SceneGroundingContext):
            raise PlanningPreconditionError(
                f"Invalid grounding context type: {type(grounding_context).__name__}. "
                "Expected SceneGroundingContext."
            )

        # 2. Subgraph must exist
        subgraph = grounding_context.subgraph
        if subgraph is None:
            raise PlanningPreconditionError("Grounding context has no subgraph.")

        # 3. At minimum, robot node must be present
        if subgraph.robot_node is None:
            warnings.append("No robot node in subgraph — robot state unknown.")

        # 4. No candidates at all → can't plan
        if (
            not subgraph.source_candidates
            and not subgraph.target_candidates
            and not subgraph.context_candidates
        ):
            raise PlanningPreconditionError(
                "No relevant candidates found in scene graph for this task. "
                "Cannot generate a grounded plan.",
                missing=["source_candidates", "target_candidates"],
            )

        # 5. Grounding confidence too low → ask human
        if subgraph.grounding_confidence < PlanningPreconditionGuard.MIN_GROUNDING_CONFIDENCE:
            warnings.append(
                f"Low grounding confidence ({subgraph.grounding_confidence:.2f}). "
                "Consider asking human for clarification."
            )

        # 6. Unresolved ambiguities
        if subgraph.ambiguity_flags:
            for flag in subgraph.ambiguity_flags:
                if "No source candidates" in flag or "No target candidates" in flag:
                    warnings.append(f"Critical ambiguity: {flag}")
                else:
                    warnings.append(f"Ambiguity: {flag}")

        # 7. Missing information
        if subgraph.missing_information:
            for info in subgraph.missing_information:
                warnings.append(f"Missing info: {info}")

        return PreconditionResult(
            passed=True,
            reason=f"Grounded on {len(subgraph.all_candidate_nodes)} nodes, "
                   f"{len(subgraph.relevant_edges)} edges. "
                   f"Confidence={subgraph.grounding_confidence:.2f}.",
            warnings=warnings,
            metadata={
                "source_count": len(subgraph.source_candidates),
                "target_count": len(subgraph.target_candidates),
                "context_count": len(subgraph.context_candidates),
                "safety_node_count": len(subgraph.safety_nodes),
                "ambiguity_count": len(subgraph.ambiguity_flags),
                "missing_info_count": len(subgraph.missing_information),
                "grounding_confidence": subgraph.grounding_confidence,
            },
        )

    @staticmethod
    def validate_planner_output_object_ids(
        planner_output: Any,  # PlannerOutput
        grounding_context: Any,  # SceneGroundingContext
    ) -> PreconditionResult:
        """Validate that all object_ids in the planner output come from the grounded subgraph."""
        from homeplan_agent.schemas.scene_grounding import SceneGroundingContext

        if not isinstance(grounding_context, SceneGroundingContext):
            return PreconditionResult(passed=False, reason="No grounding context for ID validation")

        valid_ids = grounding_context.subgraph.all_candidate_ids
        locations = {n.properties["location"] for n in grounding_context.subgraph.all_candidate_nodes
                     if isinstance(n.properties.get("location"), str) and n.properties["location"]}
        invalid_ids: list[str] = []

        for step in getattr(planner_output, "steps", []):
            args = getattr(step, "args", {}) or {}
            for key in ("object_id", "target"):
                if key in args:
                    val = args[key]
                    if isinstance(val, str) and val not in valid_ids and not (key == "target" and val in locations):
                        invalid_ids.append(f"{step.step_id}.args.{key}={val}")

        if invalid_ids:
            return PreconditionResult(
                passed=False,
                reason=f"Planner output contains object_ids not in grounded subgraph: {invalid_ids}",
            )

        return PreconditionResult(passed=True, reason="All object_ids validated against grounded subgraph.")
