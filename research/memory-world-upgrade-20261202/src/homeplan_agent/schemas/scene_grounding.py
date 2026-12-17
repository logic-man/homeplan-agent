"""Scene grounding schemas - Task-Relevant Subgraph Retrieval for embodied planning.

Grounded planning requires: build scene graph → task/object/geometric grounding →
map language to environment objects → Planner receives grounded context.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class RelevantNode(BaseModel):
    """A node in the task-relevant subgraph with relevance scoring."""

    node_id: str
    node_type: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)
    relevance_score: float = Field(default=0.0, description="Relevance score (higher = more relevant)")
    relevance_reasons: list[str] = Field(
        default_factory=list,
        description="Why this node was included (name_match, category_match, role_fit, visible, etc.)",
    )


class RelevantEdge(BaseModel):
    """An edge in the task-relevant subgraph."""

    source: str
    relation: str
    target: str
    properties: dict[str, Any] = Field(default_factory=dict)
    relevance_score: float = Field(default=0.0)


class TaskRelevantSubgraph(BaseModel):
    """The task-relevant subgraph extracted from the full scene graph.

    Contains only nodes and edges relevant to the current task, with:
    - Source candidates (objects/locations to interact with)
    - Target candidates (receptacles/goal locations)
    - Context candidates (spatial references, obstacles)
    - Robot context (always included)
    - Safety-relevant nodes (always included)
    - 1-hop spatial neighbors for each candidate
    """

    scene_id: str
    task_query: str
    task_type: str = Field(default="unknown")

    # Grounded candidates
    source_candidates: list[RelevantNode] = Field(default_factory=list)
    target_candidates: list[RelevantNode] = Field(default_factory=list)
    context_candidates: list[RelevantNode] = Field(default_factory=list)

    # Robot context (always included)
    robot_node: RelevantNode | None = None
    robot_edges: list[RelevantEdge] = Field(default_factory=list)

    # Safety-relevant nodes (always included)
    safety_nodes: list[RelevantNode] = Field(default_factory=list)

    # All relevant edges
    relevant_edges: list[RelevantEdge] = Field(default_factory=list)

    # Disambiguation info
    ambiguity_flags: list[str] = Field(
        default_factory=list,
        description="Warnings about ambiguous matches needing human clarification",
    )
    missing_information: list[str] = Field(
        default_factory=list,
        description="Unknown states that may affect planning",
    )
    grounding_confidence: float = Field(
        default=0.0,
        description="Overall confidence in the grounding (0-1)",
    )

    @property
    def all_candidate_ids(self) -> set[str]:
        """Set of all grounded node IDs that planner output must reference."""
        ids: set[str] = set()
        for node in self.source_candidates + self.target_candidates + self.context_candidates:
            ids.add(node.node_id)
        if self.robot_node:
            ids.add(self.robot_node.node_id)
        for node in self.safety_nodes:
            ids.add(node.node_id)
        return ids

    @property
    def all_candidate_nodes(self) -> list[RelevantNode]:
        """Flattened list of all candidate nodes."""
        seen: set[str] = set()
        result: list[RelevantNode] = []
        for node in (
            self.source_candidates
            + self.target_candidates
            + self.context_candidates
            + self.safety_nodes
            + ([self.robot_node] if self.robot_node else [])
        ):
            if node.node_id not in seen:
                seen.add(node.node_id)
                result.append(node)
        return result


class SceneGroundingContext(BaseModel):
    """Full scene grounding context passed to the Planner.

    This is the ONLY input the Planner should receive about the environment.
    Planner must refuse to run if this is not provided.
    """

    subgraph: TaskRelevantSubgraph

    # Structured summaries for prompt injection
    source_summary: str = Field(default="", description="Human-readable source candidate summary")
    target_summary: str = Field(default="", description="Human-readable target candidate summary")
    robot_summary: str = Field(default="", description="Human-readable robot state summary")
    safety_summary: str = Field(default="", description="Human-readable safety context summary")

    # Grounding metadata
    grounding_method: Literal["ai2thor_metadata", "cached", "hybrid_rule", "llm_driven"] = Field(
        default="hybrid_rule"
    )
    grounding_timestamp: str = Field(default="")

    # Enriched context (from Component 4: Grounding Context Completeness)
    skill_summary: str = Field(default="", description="Task-relevant skill library summary")
    safety_rule_summary: str = Field(default="", description="Applicable safety rule summary")
    memory_summary: str = Field(default="", description="Relevant memory / past experience summary")
    interpretation: dict | None = Field(default=None, description="Scene interpreter output as dict")

    def validate_object_id(self, object_id: str) -> bool:
        """Check if an object_id exists in the grounded subgraph."""
        return object_id in self.subgraph.all_candidate_ids
