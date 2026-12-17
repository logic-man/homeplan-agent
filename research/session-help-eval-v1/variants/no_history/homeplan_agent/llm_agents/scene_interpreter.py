"""LLM-driven Scene Interpreter agent that adds semantic understanding to grounding context."""

from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.llm_agent_outputs import (
    SceneInterpreterOutput,
)
from homeplan_agent.schemas.scene_grounding import SceneGroundingContext


def omit_unbound_spatial_hints(payload):
    """A relation without both endpoints asserts no usable spatial fact."""
    relations = payload.get("spatial_relationships")
    if not isinstance(relations, list):
        return payload
    bound = [r for r in relations if not (
        isinstance(r, dict) and (r.get("source_id") is None or r.get("target_id") is None)
    )]
    if len(bound) == len(relations):
        return payload
    notes = payload.get("ambiguity_notes", [])
    if not isinstance(notes, list):
        return payload
    return {**payload, "spatial_relationships": bound,
            "ambiguity_notes": [*notes, "部分空间关系缺少端点，位置关系仅以实际场景图为准。"]}


class LLMSceneInterpreterAgent(BaseLLMAgent):
    """LLM-driven agent that semantically interprets scene grounding context.

    Takes the SceneGroundingContext and produces structured:
    - Spatial relationships between candidates
    - Object state summarization (liquid, open, fragile, etc.)
    - Task-relevant constraints (safety, reachability, ambiguity)

    This enriches the Planner's input with structural understanding
    beyond the raw candidate lists.
    """

    def run(
        self,
        grounding_context: SceneGroundingContext | None = None,
        task_type: str = "",
        user_command: str = "",
        **kwargs,
    ) -> AgentMessage:
        self.agent_id = "llm_scene_interpreter"

        if grounding_context is None:
            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=0.0,
                current_context="No grounding context provided.",
                output_payload=SceneInterpreterOutput(reasoning="No grounding context.").model_dump(),
            )

        try:
            system_prompt = load_prompt("scene_interpreter")
            # Build a compact subgraph representation to avoid token limits
            compact = self._build_compact_subgraph(grounding_context)
            context_json = json.dumps(compact, ensure_ascii=False, default=str)

            user_prompt = (
                f"[agent=scene_interpreter]\n"
                f"## 用户指令\n{user_command}\n\n"
                f"## 任务类型\n{task_type}\n\n"
                f"## 接地子图 JSON (compact: top sources/targets, safety, robot)\n{context_json}"
            )
            output = self._request_output(SceneInterpreterOutput, system_prompt, user_prompt,
                                          recover_invalid=omit_unbound_spatial_hints)

            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=output.confidence,
                current_context=output.reasoning,
                output_payload=output.model_dump(),
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc

    @staticmethod
    def _build_compact_subgraph(ctx: SceneGroundingContext) -> dict:
        """Build a compact representation of the subgraph for LLM consumption.

        Limits to top-5 sources, top-3 targets, safety nodes, robot node,
        and edges connecting these nodes. This avoids token overflow for large scenes.
        """
        sub = ctx.subgraph
        top_sources = sorted(sub.source_candidates, key=lambda n: n.relevance_score, reverse=True)[:5]
        top_targets = sorted(sub.target_candidates, key=lambda n: n.relevance_score, reverse=True)[:3]
        safety = sub.safety_nodes
        robot = sub.robot_node

        node_ids: set[str] = set()
        node_ids.update(n.node_id for n in top_sources)
        node_ids.update(n.node_id for n in top_targets)
        for n in safety:
            node_ids.add(n.node_id)
        if robot:
            node_ids.add(robot.node_id)

        relevant_edges = [
            e for e in sub.relevant_edges
            if e.source in node_ids or e.target in node_ids
        ][:50]

        return {
            "scene_id": sub.scene_id,
            "task_query": sub.task_query,
            "task_type": sub.task_type,
            "source_candidates": [n.model_dump() for n in top_sources],
            "target_candidates": [n.model_dump() for n in top_targets],
            "safety_nodes": [n.model_dump() for n in safety],
            "robot_node": robot.model_dump() if robot else None,
            "relevant_edges": [e.model_dump() for e in relevant_edges],
            "ambiguity_flags": sub.ambiguity_flags[:5],
            "grounding_confidence": sub.grounding_confidence,
        }
