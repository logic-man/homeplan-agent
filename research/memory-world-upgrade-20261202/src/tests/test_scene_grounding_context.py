"""Tests for SceneGroundingContextBuilder."""

from homeplan_agent.scene_graph.scene_grounding_context import SceneGroundingContextBuilder
from homeplan_agent.schemas.scene_grounding import SceneGroundingContext, TaskRelevantSubgraph, RelevantNode


def make_subgraph():
    """Build a minimal TaskRelevantSubgraph for testing."""
    robot = RelevantNode(
        node_id="robot_001", node_type="robot", name="Robot",
        aliases=["agent"], properties={"holding": None},
        relevance_score=100.0, relevance_reasons=["always_include(robot)"],
    )
    cup = RelevantNode(
        node_id="cup_01", node_type="object", name="白色杯子",
        aliases=["Mug"],
        properties={"category": "Mug", "pickupable": True, "visible": True},
        relevance_score=5.0, relevance_reasons=["name_match(杯子)"],
    )
    sink = RelevantNode(
        node_id="sink_01", node_type="receptacle", name="水槽",
        aliases=["SinkBasin"],
        properties={"category": "SinkBasin", "receptacle": True, "visible": True},
        relevance_score=4.0, relevance_reasons=["name_match(水槽)"],
    )
    return TaskRelevantSubgraph(
        scene_id="test_scene",
        task_query="把杯子放到水槽里",
        task_type="pick_and_place",
        source_candidates=[cup],
        target_candidates=[sink],
        context_candidates=[],
        robot_node=robot,
        robot_edges=[],
        safety_nodes=[],
        relevant_edges=[],
        ambiguity_flags=[],
        missing_information=[],
        grounding_confidence=0.9,
    )


class TestSceneGroundingContextBuilder:
    def test_build_returns_context(self):
        subgraph = make_subgraph()
        builder = SceneGroundingContextBuilder()
        ctx = builder.build(subgraph)

        assert isinstance(ctx, SceneGroundingContext)
        assert ctx.grounding_method == "hybrid_rule"
        assert ctx.grounding_timestamp != ""
        assert ctx.subgraph.scene_id == "test_scene"

    def test_validate_object_id_true(self):
        subgraph = make_subgraph()
        builder = SceneGroundingContextBuilder()
        ctx = builder.build(subgraph)

        assert ctx.validate_object_id("cup_01") is True
        assert ctx.validate_object_id("sink_01") is True
        assert ctx.validate_object_id("robot_001") is True

    def test_validate_object_id_false(self):
        subgraph = make_subgraph()
        builder = SceneGroundingContextBuilder()
        ctx = builder.build(subgraph)

        assert ctx.validate_object_id("nonexistent_99") is False

    def test_source_summary_has_cup(self):
        subgraph = make_subgraph()
        builder = SceneGroundingContextBuilder()
        ctx = builder.build(subgraph)

        assert "cup_01" in ctx.source_summary
        assert "白色杯子" in ctx.source_summary

    def test_target_summary_has_sink(self):
        subgraph = make_subgraph()
        builder = SceneGroundingContextBuilder()
        ctx = builder.build(subgraph)

        assert "sink_01" in ctx.target_summary
        assert "水槽" in ctx.target_summary

    def test_robot_summary(self):
        subgraph = make_subgraph()
        builder = SceneGroundingContextBuilder()
        ctx = builder.build(subgraph)

        assert "robot_001" in ctx.robot_summary

    def test_ambiguity_summary(self):
        subgraph = make_subgraph()
        subgraph.ambiguity_flags = ["Multiple source candidates (3)"]
        builder = SceneGroundingContextBuilder()
        ctx = builder.build(subgraph)

        assert "歧义警告" in ctx.safety_summary
        assert "Multiple source candidates" in ctx.safety_summary
