"""Test AI2ThorSceneGraphBuilder with mock metadata."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.simulators.ai2thor_scene_graph_builder import (
    AI2ThorSceneGraphBuilder,
    infer_node_type,
    _default_room,
    FURNITURE_TYPES,
)


def make_mock_controller_manager(metadata: dict):
    """Create a mock controller manager that returns the given metadata."""
    class MockEvent:
        def __init__(self, meta):
            self.metadata = meta

    class MockCM:
        def __init__(self):
            self.visibility_distance = 1.5
            self._event = MockEvent(metadata)

        def get_metadata(self):
            return self._event.metadata

    return MockCM()


def mock_metadata():
    return {
        "objects": [
            {
                "objectId": "Mug|-00.25|+00.90|+01.30",
                "name": "Mug",
                "objectType": "Mug",
                "visible": True,
                "distance": 0.8,
                "position": {"x": -0.25, "y": 0.90, "z": 1.30},
                "pickupable": True,
                "receptacle": False,
                "openable": False,
                "isOpen": False,
                "toggleable": False,
                "isToggled": False,
                "breakable": True,
                "isBroken": False,
                "dirtyable": False,
                "isDirty": False,
                "canFillWithLiquid": True,
                "isFilledWithLiquid": False,
                "isPickedUp": False,
                "mass": 0.5,
                "salientMaterials": ["Ceramic"],
                "parentReceptacles": ["CounterTop|-01.50|+00.90|+02.10"],
                "receptacleObjectIds": [],
            },
            {
                "objectId": "Sink|-01.50|+00.90|+02.10",
                "name": "Sink",
                "objectType": "Sink",
                "visible": True,
                "distance": 1.2,
                "position": {"x": -1.50, "y": 0.90, "z": 2.10},
                "pickupable": False,
                "receptacle": True,
                "openable": False,
                "isOpen": False,
                "toggleable": False,
                "isToggled": False,
                "breakable": False,
                "isBroken": False,
                "dirtyable": True,
                "isDirty": False,
                "canFillWithLiquid": False,
                "isFilledWithLiquid": False,
                "isPickedUp": False,
                "mass": 20.0,
                "salientMaterials": ["Metal"],
                "parentReceptacles": [],
                "receptacleObjectIds": [],
            },
            {
                "objectId": "CounterTop|-01.50|+00.90|+02.10",
                "name": "CounterTop",
                "objectType": "CounterTop",
                "visible": True,
                "distance": 1.3,
                "position": {"x": -1.50, "y": 0.90, "z": 2.10},
                "pickupable": False,
                "receptacle": True,
                "openable": False,
                "isOpen": False,
                "toggleable": False,
                "isToggled": False,
                "breakable": False,
                "isBroken": False,
                "dirtyable": True,
                "isDirty": False,
                "canFillWithLiquid": False,
                "isFilledWithLiquid": False,
                "isPickedUp": False,
                "mass": 100.0,
                "salientMaterials": ["Wood"],
                "parentReceptacles": [],
                "receptacleObjectIds": ["Mug|-00.25|+00.90|+01.30"],
            },
        ],
        "agent": {
            "position": {"x": 0, "y": 0.9, "z": 0},
            "rotation": {"x": 0, "y": 0, "z": 0},
            "cameraHorizon": 0,
        },
    }


class TestSceneGraphBuilder:

    def test_build_graph_has_required_nodes(self):
        """Built graph should have robot, room, and object nodes."""
        cm = make_mock_controller_manager(mock_metadata())
        builder = AI2ThorSceneGraphBuilder(cm)
        graph = builder.build("FloorPlan1")

        # Room node
        room = graph.get_node("room_kitchen")
        assert room is not None
        assert room.node_type == "room"
        assert room.name == "厨房"

        # Robot node
        robot = graph.get_robot_node()
        assert robot is not None
        assert robot.node_type == "robot"

        # Object nodes
        mug_node = graph.get_node("Mug|-00.25|+00.90|+01.30")
        assert mug_node is not None
        assert mug_node.properties["pickupable"] is True

        sink_node = graph.get_node("Sink|-01.50|+00.90|+02.10")
        assert sink_node is not None
        assert sink_node.properties["receptacle"] is True

        # CounterTop node
        ct_node = graph.get_node("CounterTop|-01.50|+00.90|+02.10")
        assert ct_node is not None
        assert ct_node.properties["receptacle"] is True

    def test_graph_contains_edges(self):
        """Built graph should have contains, visible, reachable, on edges."""
        cm = make_mock_controller_manager(mock_metadata())
        builder = AI2ThorSceneGraphBuilder(cm)
        graph = builder.build("FloorPlan1")

        # Room contains objects
        assert graph.has_edge("room_kitchen", "contains", "Mug|-00.25|+00.90|+01.30")
        assert graph.has_edge("room_kitchen", "contains", "Sink|-01.50|+00.90|+02.10")

        # Robot visible
        assert graph.has_edge("robot_001", "visible", "Mug|-00.25|+00.90|+01.30")

        # Robot reachable (mug is within 1.5m)
        reachable_edges = graph.get_edges(source="robot_001", relation="reachable")
        mug_reachable = any(e.target == "Mug|-00.25|+00.90|+01.30" for e in reachable_edges)
        assert mug_reachable

        # Graspable edge
        assert graph.has_edge("robot_001", "graspable", "Mug|-00.25|+00.90|+01.30")

        # Mug on CounterTop
        mug_parent_edges = graph.get_edges(
            source="Mug|-00.25|+00.90|+01.30", relation="on"
        )
        assert any(e.target == "CounterTop|-01.50|+00.90|+02.10" for e in mug_parent_edges)

    def test_serialization(self):
        """Graph should serialize and deserialize correctly."""
        cm = make_mock_controller_manager(mock_metadata())
        builder = AI2ThorSceneGraphBuilder(cm)
        graph = builder.build("FloorPlan1")

        data = graph.model_dump()
        rehydrated = HomeSceneGraph.model_validate(data)
        assert rehydrated.scene_id == "FloorPlan1"
        assert len(rehydrated.nodes) == len(graph.nodes)

    def test_infer_node_type(self):
        """infer_node_type should return correct types."""
        assert infer_node_type({"receptacle": True}) == "receptacle"
        assert infer_node_type({"pickupable": True, "receptacle": False}) == "object"
        assert infer_node_type({"objectType": "CoffeeTable", "receptacle": True}) == "receptacle"
        assert infer_node_type({"objectType": "Sofa", "receptacle": False, "pickupable": False}) == "furniture"
        assert infer_node_type({"objectType": "Basketball", "receptacle": False, "pickupable": True}) == "object"

    def test_default_room_floorplan1(self):
        """FloorPlan1 should map to kitchen."""
        room = _default_room("FloorPlan1")
        assert room["room_type"] == "kitchen"
        assert "厨房" in room["name"]

    def test_furniture_types_known(self):
        """FURNITURE_TYPES should contain expected types."""
        assert "DiningTable" in FURNITURE_TYPES
        assert "CoffeeTable" in FURNITURE_TYPES
        assert "Sofa" in FURNITURE_TYPES
        assert "Bed" in FURNITURE_TYPES
        assert "Sink" in FURNITURE_TYPES


def test_official_ithor_layout_ranges_and_unknown_names():
    for first, expected in [(1, "kitchen"), (201, "living_room"), (301, "bedroom"), (401, "bathroom")]:
        for number in range(first, first + 30):
            assert _default_room(f"FloorPlan{number}_physics")["room_type"] == expected
    for name in ["FloorPlan31", "FloorPlan101", "home_01", "42"]:
        assert _default_room(name)["room_type"] == "unknown"
