"""Tests for LLMSceneInterpreterAgent."""

from mock_client import MockLLMClient
from homeplan_agent.llm_agents.scene_interpreter import LLMSceneInterpreterAgent
from homeplan_agent.schemas.scene_grounding import (
    SceneGroundingContext,
    TaskRelevantSubgraph,
    RelevantNode,
)


def _make_minimal_grounding_context():
    """Build a minimal SceneGroundingContext with one source and one target."""
    subgraph = TaskRelevantSubgraph(
        scene_id="test_scene",
        task_query="把杯子放到水槽里",
        task_type="pick_and_place",
        source_candidates=[
            RelevantNode(
                node_id="cup_01",
                node_type="object",
                name="杯子",
                properties={
                    "category": "Mug",
                    "pickupable": True,
                    "visible": True,
                    "can_fill_with_liquid": True,
                    "contains_liquid": False,
                    "breakable": True,
                },
                relevance_score=12.0,
                relevance_reasons=["name_match", "visible"],
            ),
        ],
        target_candidates=[
            RelevantNode(
                node_id="sink_01",
                node_type="receptacle",
                name="水槽",
                properties={
                    "category": "SinkBasin",
                    "receptacle": True,
                    "visible": True,
                },
                relevance_score=9.0,
                relevance_reasons=["category_match", "receptacle"],
            ),
        ],
    )
    return SceneGroundingContext(
        subgraph=subgraph,
        source_summary="源: cup_01 杯子",
        target_summary="目标: sink_01 水槽",
        robot_summary="机器人: robot_001",
        safety_summary="无警告",
    )


def test_scene_interpreter_llm_path():
    """Test LLM path via mock client returns valid output."""
    client = MockLLMClient()
    agent = LLMSceneInterpreterAgent(client)
    ctx = _make_minimal_grounding_context()
    msg = agent.run(
        grounding_context=ctx,
        task_type="pick_and_place",
        user_command="把杯子放到水槽里",
    )
    assert msg.status == "SUCCESS"
    assert msg.confidence > 0
    payload = msg.output_payload
    assert "spatial_relationships" in payload
    assert "object_states" in payload
    assert "task_constraints" in payload


def test_scene_interpreter_none_context():
    """Test graceful handling of None grounding context."""
    client = MockLLMClient()
    agent = LLMSceneInterpreterAgent(client)
    msg = agent.run(
        grounding_context=None,
        task_type="pick_and_place",
        user_command="test",
    )
    assert msg.status == "SUCCESS"
    assert msg.confidence == 0.0


def test_scene_interpreter_reports_api_failure():
    import pytest
    from homeplan_agent.llm_agents.base import ModelStageError
    from homeplan_agent.llm.base_client import BaseLLMClient

    class FailingClient(BaseLLMClient):
        def chat(self, messages, temperature=0.3, max_tokens=2000, **kwargs):
            raise RuntimeError("forced failure")

        def chat_with_json(self, messages, temperature=0.2, max_tokens=2000, **kwargs):
            raise RuntimeError("forced failure")

    agent = LLMSceneInterpreterAgent(FailingClient())
    ctx = _make_minimal_grounding_context()
    with pytest.raises(ModelStageError, match="forced failure"):
        agent.run(grounding_context=ctx, task_type="pick_and_place", user_command="test")


def test_scene_interpreter_spatial_relationships():
    """Test that edges produce spatial relationships."""
    agent = LLMSceneInterpreterAgent(MockLLMClient())
    ctx = _make_minimal_grounding_context()
    # Add an edge
    from homeplan_agent.schemas.scene_grounding import RelevantEdge
    ctx.subgraph.relevant_edges.append(
        RelevantEdge(source="cup_01", relation="on", target="table_01", relevance_score=1.0)
    )
    msg = agent.run(
        grounding_context=ctx,
        task_type="pick_and_place",
        user_command="test",
    )
    payload = msg.output_payload
    assert len(payload["spatial_relationships"]) >= 1


def test_scene_interpreter_detects_safety_nodes():
    """Test that safety nodes generate constraints."""
    agent = LLMSceneInterpreterAgent(MockLLMClient())
    ctx = _make_minimal_grounding_context()
    ctx.subgraph.safety_nodes.append(
        RelevantNode(
            node_id="knife_01",
            node_type="object",
            name="刀",
            properties={"category": "Knife", "pickupable": True, "visible": True},
            relevance_score=5.0,
            relevance_reasons=["dangerous"],
        )
    )
    msg = agent.run(
        grounding_context=ctx,
        task_type="pick_and_place",
        user_command="test",
    )
    payload = msg.output_payload
    safety_constraints = [
        c for c in payload.get("task_constraints", []) if c["constraint_type"] == "safety"
    ]
    assert len(safety_constraints) >= 1
