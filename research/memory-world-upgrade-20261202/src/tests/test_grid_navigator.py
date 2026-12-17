"""Navigation must follow reachable cells with physical actions, never teleport."""

from types import SimpleNamespace
import math
import pytest
from homeplan_agent.simulators.grid_navigator import GridNavigator


class FakeManager:
    grid_size = 0.25

    def __init__(self, reachable=None, blocked=False):
        self.position = {"x": 0.0, "y": 0.9, "z": 0.0}
        self.rotation = 0.0
        self.horizon = 0.0
        self.calls = []
        self.blocked = blocked
        self.reachable = (
            reachable
            if reachable is not None
            else [
                {"x": 0, "y": 0.9, "z": 0},
                {"x": 0, "y": 0.9, "z": 0.25},
                {"x": 0.25, "y": 0.9, "z": 0.25},
                {"x": 0.5, "y": 0.9, "z": 0.25},
                {"x": 0.5, "y": 0.9, "z": 0},
            ]
        )
        self.event = self._event()

    def _event(self, success=True, result=None):
        return SimpleNamespace(
            metadata={
                "lastActionSuccess": success,
                "actionReturn": result,
                "errorMessage": "" if success else "collision",
                "agent": {
                    "position": dict(self.position),
                    "rotation": {"y": self.rotation},
                    "cameraHorizon": self.horizon,
                    "isStanding": True,
                },
            }
        )

    def get_event(self):
        return self.event

    def step(self, action, **kwargs):
        self.calls.append((action, kwargs))
        if action.startswith("Teleport"):
            pytest.fail("Navigation must not teleport")
        result = None
        if action == "GetReachablePositions":
            result = self.reachable
        elif action == "GetInteractablePoses":
            result = [pose()]
        elif action in ("RotateLeft", "RotateRight"):
            self.rotation = (
                self.rotation
                + kwargs["degrees"] * (1 if action == "RotateRight" else -1)
            ) % 360
        elif action in ("LookDown", "LookUp"):
            self.horizon += kwargs["degrees"] * (1 if action == "LookDown" else -1)
        elif action == "MoveAhead":
            if self.blocked:
                self.event = self._event(False)
                return self.event
            step = kwargs["moveMagnitude"]
            self.position["x"] += math.sin(math.radians(self.rotation)) * step
            self.position["z"] += math.cos(math.radians(self.rotation)) * step
        self.event = self._event(result=result)
        return self.event


def pose(x=0.5, z=0, rotation=90):
    return {
        "x": x,
        "y": 0.9,
        "z": z,
        "rotation": rotation,
        "horizon": 0,
        "standing": True,
    }


def test_path_avoids_missing_cell_and_uses_small_actual_steps():
    cm = FakeManager()
    result = GridNavigator(cm).navigate("Apple|1", [pose()])
    assert result.success, result.error_message
    assert cm.position["x"] == pytest.approx(0.5, abs=0.01)
    assert cm.position["z"] == pytest.approx(0, abs=0.01)
    assert cm.rotation == pytest.approx(90)
    moves = [args for action, args in cm.calls if action == "MoveAhead"]
    assert len(moves) >= 20  # 1m detour around missing (0.25,0) cell
    assert all(args["moveMagnitude"] <= 0.05 for args in moves)
    assert any(action.startswith("Rotate") for action, _ in cm.calls)


def test_disconnected_target_never_moves_or_teleports():
    cm = FakeManager(
        reachable=[{"x": 0, "y": 0.9, "z": 0}, {"x": 0.5, "y": 0.9, "z": 0}]
    )
    result = GridNavigator(cm).navigate("Apple|1", [pose()])
    assert not result.success
    assert not any(a == "MoveAhead" for a, _ in cm.calls)


def test_collision_is_reported_without_teleport_fallback():
    cm = FakeManager(blocked=True)
    result = GridNavigator(cm).navigate("Apple|1", [pose()])
    assert not result.success
    assert "collision" in result.error_message
    assert not result.actions[-1].success


def test_closest_reachable_goal_pose_is_selected():
    cm = FakeManager()
    result = GridNavigator(cm).navigate(
        "Apple|1", [pose(), pose(x=0, z=0.25, rotation=0)]
    )
    assert result.success
    assert cm.position["x"] == pytest.approx(0)
    assert cm.position["z"] == pytest.approx(0.25)


def test_no_goal_poses_fails_closed():
    cm = FakeManager()
    result = GridNavigator(cm).navigate("Apple|1", [])
    assert not result.success


def test_execution_navigation_and_place_use_physical_actions():
    from homeplan_agent.simulators.ai2thor_skill_executor import (
        AI2ThorSkillExecutor,
        _BoundGraphResolver,
    )
    from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode

    cm = FakeManager()
    graph = HomeSceneGraph(
        scene_id="FloorPlan1",
        nodes=[
            SceneNode(
                node_id="Fridge|1",
                node_type="receptacle",
                name="fridge",
                properties={"receptacle": True},
            )
        ],
    )
    executor = AI2ThorSkillExecutor(cm, None, "FloorPlan1")
    executor.current_graph = graph
    executor.resolver = _BoundGraphResolver(graph)
    navigation = executor._exec_navigate("nav", {"target": "Fridge|1"})
    assert navigation.success, navigation.error_message
    placement = executor._exec_place(
        "place", {"object_id": "Apple|1", "target": "Fridge|1"}
    )
    assert placement.success, placement.error_message
    assert sum(action == "GetReachablePositions" for action, _ in cm.calls) == 2
    assert any(action == "MoveAhead" for action, _ in cm.calls)
    assert any(action == "PutObject" for action, _ in cm.calls)


def test_grid_keys_support_a_half_cell_shifted_spawn():
    points = [{"x": x, "y": 0.9, "z": 0.125} for x in (0.125, 0.375, 0.625)]
    cm = FakeManager(reachable=points)
    cm.position = dict(points[0])
    cm.event = cm._event()
    result = GridNavigator(cm).navigate(
        "Apple|1", [pose(x=0.625, z=0.125, rotation=90)]
    )
    assert result.success, result.error_message
    assert cm.position["x"] == pytest.approx(0.625, abs=0.005)
    assert cm.position["z"] == pytest.approx(0.125, abs=0.005)
