"""Tests for TaskRelevantSubgraphRetriever."""

from homeplan_agent.scene_graph.task_relevant_subgraph import TaskRelevantSubgraphRetriever
from homeplan_agent.scene_graph.scene_graph_schema import (
    HomeSceneGraph,
    SceneNode,
    SceneEdge,
)


def make_graph():
    """Build a small scene graph for testing."""
    robot = SceneNode(
        node_id="robot_001", node_type="robot", name="Robot",
        aliases=["agent"],
        properties={"holding": None, "available_skills": ["navigate", "grasp", "place"]},
    )
    cup = SceneNode(
        node_id="cup_01", node_type="object", name="白色杯子",
        aliases=["Mug", "Cup"],
        properties={
            "category": "Mug", "pickupable": True, "visible": True,
            "distance": 1.5, "receptacle": False,
        },
    )
    sink = SceneNode(
        node_id="sink_01", node_type="receptacle", name="水槽",
        aliases=["Sink", "SinkBasin"],
        properties={
            "category": "SinkBasin", "receptacle": True, "visible": True,
            "distance": 3.0, "pickupable": False,
        },
    )
    table = SceneNode(
        node_id="table_01", node_type="furniture", name="餐桌",
        aliases=["DiningTable"],
        properties={
            "category": "DiningTable", "receptacle": True, "visible": True,
            "distance": 2.0, "pickupable": False,
        },
    )
    knife = SceneNode(
        node_id="knife_01", node_type="object", name="刀",
        aliases=["Knife"],
        properties={
            "category": "Knife", "pickupable": True, "visible": True,
            "distance": 1.0,
        },
    )

    nodes = [robot, cup, sink, table, knife]
    edges = [
        SceneEdge(source="robot_001", relation="visible", target="cup_01"),
        SceneEdge(source="robot_001", relation="reachable", target="cup_01"),
        SceneEdge(source="robot_001", relation="graspable", target="cup_01"),
        SceneEdge(source="robot_001", relation="visible", target="sink_01"),
        SceneEdge(source="robot_001", relation="reachable", target="sink_01"),
        SceneEdge(source="robot_001", relation="visible", target="table_01"),
        SceneEdge(source="robot_001", relation="visible", target="knife_01"),
        SceneEdge(source="cup_01", relation="on", target="table_01"),
    ]

    return HomeSceneGraph(scene_id="test_scene", nodes=nodes, edges=edges)


class TestTaskRelevantSubgraphRetriever:
    def test_basic_retrieval(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(
            task_query="把杯子放到水槽里",
            task_type="pick_and_place",
        )
        assert subgraph.scene_id == "test_scene"
        assert subgraph.robot_node is not None
        assert subgraph.robot_node.node_id == "robot_001"
        assert len(subgraph.source_candidates) > 0
        assert len(subgraph.target_candidates) > 0
        assert subgraph.grounding_confidence > 0

    def test_source_candidates_include_cup(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(
            task_query="把杯子放到水槽里",
            task_type="pick_and_place",
        )
        source_ids = [n.node_id for n in subgraph.source_candidates]
        assert "cup_01" in source_ids

    def test_target_candidates_include_sink(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(
            task_query="把杯子放到水槽里",
            task_type="pick_and_place",
        )
        target_ids = [n.node_id for n in subgraph.target_candidates]
        assert "sink_01" in target_ids

    def test_safety_nodes_include_knife(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(
            task_query="把杯子放到水槽里",
            task_type="pick_and_place",
        )
        safety_ids = [n.node_id for n in subgraph.safety_nodes]
        assert "knife_01" in safety_ids

    def test_1hop_expansion(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(
            task_query="把杯子放到水槽里",
            task_type="pick_and_place",
        )
        all_ids = {n.node_id for n in subgraph.all_candidate_nodes}
        # table_01 should appear as 1-hop from cup_01 (on relation)
        assert "table_01" in all_ids

    def test_empty_query_returns_robot_only(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(task_query="", task_type="unknown")
        assert subgraph.robot_node is not None
        # With empty query, no keyword matches → only robot and safety nodes
        assert len(subgraph.source_candidates) == 0
        assert len(subgraph.target_candidates) == 0

    def test_chinese_to_ai2thor_mapping(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(
            task_query="拿水杯",
            task_type="pick_and_place",
        )
        # "水杯" maps to ["Mug", "Cup"] in CHINESE_TO_AI2THOR_TYPES
        source_ids = [n.node_id for n in subgraph.source_candidates]
        assert "cup_01" in source_ids

    def test_all_candidate_ids_property(self):
        graph = make_graph()
        retriever = TaskRelevantSubgraphRetriever(graph)
        subgraph = retriever.retrieve(
            task_query="把杯子放到水槽里",
            task_type="pick_and_place",
        )
        ids = subgraph.all_candidate_ids
        assert "robot_001" in ids
        assert "cup_01" in ids
        assert "sink_01" in ids
        assert "knife_01" in ids
