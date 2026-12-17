"""Shared grounding pipeline used by both LLMHomePlanOrchestrator and GroundedPlanningOrchestrator."""

from __future__ import annotations

from typing import Any

from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.scene_graph.task_relevant_subgraph import TaskRelevantSubgraphRetriever
from homeplan_agent.scene_graph.scene_grounding_context import SceneGroundingContextBuilder
from homeplan_agent.runtime.planning_precondition import (
    PlanningPreconditionGuard,
    PlanningPreconditionError,
)
from homeplan_agent.schemas.scene_grounding import SceneGroundingContext


def run_grounding_pipeline(
    user_command: str,
    task_type: str,
    graph: HomeSceneGraph,
    precondition_guard: PlanningPreconditionGuard | None = None,
    skill_library: dict[str, Any] | None = None,
    safety_rules: list[Any] | None = None,
    memory_context: dict[str, Any] | None = None,
    scene_interpretation: dict[str, Any] | None = None,
    llm_client: Any | None = None,
) -> SceneGroundingContext:
    """Run the full grounding pipeline on a given scene graph.

    Returns SceneGroundingContext ready for Planner consumption.
    Raises PlanningPreconditionError if grounding fails critically.
    """
    guard = precondition_guard or PlanningPreconditionGuard()

    retriever = TaskRelevantSubgraphRetriever(graph, llm_client=llm_client)
    subgraph = retriever.retrieve(task_query=user_command, task_type=task_type)

    builder = SceneGroundingContextBuilder()
    grounding_context = builder.build(
        subgraph,
        grounding_method="hybrid_rule",
        skill_library=skill_library,
        safety_rules=safety_rules,
        memory_context=memory_context,
        scene_interpretation=scene_interpretation,
    )

    result = guard.validate_before_planning(grounding_context, user_command)
    if not result.passed:
        raise PlanningPreconditionError(result.reason)

    return grounding_context


def build_grounding_prompt_section(ctx: SceneGroundingContext) -> str:
    """Build the grounding section of the planner prompt from a SceneGroundingContext."""
    lines = [
        "### 接地候选物体（只能使用以下 object_id）",
        "",
        ctx.source_summary,
        "",
        ctx.target_summary,
        "",
        ctx.robot_summary,
        "",
        "### 安全上下文",
        ctx.safety_summary,
    ]

    # Enriched sections (from Component 4)
    if ctx.skill_summary:
        lines.append("")
        lines.append("### " + ctx.skill_summary)

    if ctx.safety_rule_summary:
        lines.append("")
        lines.append("### " + ctx.safety_rule_summary)

    if ctx.memory_summary:
        lines.append("")
        lines.append("### " + ctx.memory_summary)

    if ctx.interpretation:
        lines.append("")
        lines.append("### 场景语义解释")
        interp = ctx.interpretation
        if interp.get("object_states"):
            lines.append("物体状态:")
            for os in interp["object_states"]:
                lines.append(f"  - {os.get('object_id', '?')}: {os.get('state_summary', '')}")
        if interp.get("task_constraints"):
            lines.append("任务约束:")
            for tc in interp["task_constraints"]:
                flag = " [需人工]" if tc.get("requires_human") else ""
                lines.append(f"  - [{tc.get('constraint_type', '')}] {tc.get('description', '')}{flag}")
        if interp.get("spatial_relationships"):
            lines.append("空间关系:")
            for sr in interp["spatial_relationships"]:
                lines.append(f"  - {sr.get('source_id', '')} {sr.get('relation', '')} {sr.get('target_id', '')}")

    if ctx.subgraph.context_candidates:
        lines.append("")
        lines.append("### 空间上下文候选")
        for node in ctx.subgraph.context_candidates:
            lines.append(
                f"  - {node.node_id}: {node.name} "
                f"(类别={node.properties.get('category', '未知')})"
            )

    lines.append("")
    lines.append("### 接地约束（必须遵守）")
    lines.append("1. 所有 object_id 和 target_id 必须来自上述候选列表")
    lines.append("2. 不要编造不存在的物体ID")
    lines.append("3. 如果候选不足，必须在 reasoning 中说明")
    if ctx.subgraph.ambiguity_flags:
        lines.append("4. 以下歧义需要注意：")
        for flag in ctx.subgraph.ambiguity_flags:
            lines.append(f"   - {flag}")
    if ctx.subgraph.missing_information:
        lines.append("5. 以下信息未知，如需检查请在计划中添加 inspect_object 步骤：")
        for info in ctx.subgraph.missing_information:
            lines.append(f"   - {info}")

    return "\n".join(lines)
