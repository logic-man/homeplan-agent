"""Test various symbolic execution failure scenarios."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from homeplan_agent.schemas.home_scene import HomeScene, HomeObject, Room, RobotState
from homeplan_agent.executors.symbolic_executor import SymbolicExecutor


def make_test_scene() -> HomeScene:
    robot = RobotState(
        robot_id="r1",
        location="living_room",
        holding=None,
        available_skills=["navigate", "grasp", "place", "inspect_object", "approach"],
        payload_limit_kg=5.0,
    )
    cup = HomeObject(
        object_id="cup_01",
        name="杯子",
        category="cup",
        location="living_room",
        visible=True,
        reachable=True,
        graspable=True,
        receptacle=False,
        contains_liquid=None,
        estimated_weight_kg=0.2,
    )
    hidden_obj = HomeObject(
        object_id="obj_hidden",
        name="隐藏盒子",
        category="box",
        location="kitchen",
        visible=False,
        reachable=True,
        graspable=True,
    )
    table = HomeObject(
        object_id="table_01",
        name="桌子",
        category="table",
        location="living_room",
        visible=True,
        reachable=True,
        graspable=False,
        receptacle=True,
    )
    sink = HomeObject(
        object_id="sink_01",
        name="水槽",
        category="sink",
        location="kitchen",
        visible=True,
        reachable=True,
        graspable=False,
        receptacle=True,
    )

    return HomeScene(
        home_id="test_home",
        robot=robot,
        rooms=[
            Room(room_id="living_room", name="客厅", objects=[cup, table]),
            Room(room_id="kitchen", name="厨房", objects=[hidden_obj, sink]),
        ],
        dynamic_entities=[],
    )


class TestSymbolicExecutorFailures:

    def test_place_without_grasp_fails(self):
        """place() without prior grasp should fail."""
        scene = make_test_scene()
        executor = SymbolicExecutor(scene)

        plan = {
            "task_id": "test_001",
            "user_command": "test",
            "task_type": "pick_and_place",
            "status": "SUCCESS",
            "task_graph": {
                "goal": "test",
                "task_type": "pick_and_place",
                "steps": [
                    {"step_id": "step_01", "skill": "navigate", "args": {"target": "cup_01", "location": "living_room"}, "preconditions": [], "expected_result": "到达 cup_01", "risk_level": "low"},
                    {"step_id": "step_02", "skill": "place", "args": {"object_id": "cup_01", "target": "sink_01"}, "preconditions": [], "expected_result": "将 cup_01 放置到 sink_01", "risk_level": "low"},
                ],
            },
            "final_skill_sequence": ["navigate", "place"],
        }

        report = executor.execute_plan(plan)

        assert report.success is False
        assert report.failed_step_id is not None
        assert report.failure_reason is not None
        assert "not holding" in report.failure_reason
        assert len(report.recommended_recovery) > 0

    def test_grasp_invisible_object_fails(self):
        """Grasping an invisible object should fail."""
        scene = make_test_scene()
        executor = SymbolicExecutor(scene)

        plan = {
            "task_id": "test_002",
            "user_command": "test",
            "task_type": "pick_and_place",
            "status": "SUCCESS",
            "task_graph": {
                "goal": "test",
                "task_type": "pick_and_place",
                "steps": [
                    {"step_id": "step_01", "skill": "navigate", "args": {"target": "obj_hidden", "location": "kitchen"}, "preconditions": [], "expected_result": "到达 obj_hidden", "risk_level": "low"},
                    {"step_id": "step_02", "skill": "grasp", "args": {"object_id": "obj_hidden"}, "preconditions": [], "expected_result": "抓取 obj_hidden", "risk_level": "low"},
                ],
            },
            "final_skill_sequence": ["navigate", "grasp"],
        }

        report = executor.execute_plan(plan)

        assert report.success is False
        assert report.failed_step_id in ("step_02", None)
        assert report.failure_reason is not None
        assert "not visible" in (report.failure_reason or "")

    def test_grasp_not_graspable_fails(self):
        """Grasping a non-graspable object should fail."""
        scene = make_test_scene()
        executor = SymbolicExecutor(scene)

        plan = {
            "task_id": "test_003",
            "user_command": "test",
            "task_type": "pick_and_place",
            "status": "SUCCESS",
            "task_graph": {
                "goal": "test",
                "task_type": "pick_and_place",
                "steps": [
                    {"step_id": "step_01", "skill": "navigate", "args": {"target": "table_01", "location": "living_room"}, "preconditions": [], "expected_result": "到达 table_01", "risk_level": "low"},
                    {"step_id": "step_02", "skill": "grasp", "args": {"object_id": "table_01"}, "preconditions": [], "expected_result": "抓取 table_01", "risk_level": "low"},
                ],
            },
            "final_skill_sequence": ["navigate", "grasp"],
        }

        report = executor.execute_plan(plan)

        assert report.success is False
        assert report.failed_step_id is not None
        assert report.failure_reason is not None
        assert "not graspable" in (report.failure_reason or "")

    def test_place_on_non_receptacle_fails(self):
        """Placing on a non-receptacle target should fail."""
        scene = make_test_scene()
        executor = SymbolicExecutor(scene)

        plan = {
            "task_id": "test_004",
            "user_command": "test",
            "task_type": "pick_and_place",
            "status": "SUCCESS",
            "task_graph": {
                "goal": "test",
                "task_type": "pick_and_place",
                "steps": [
                    {"step_id": "step_01", "skill": "navigate", "args": {"target": "cup_01", "location": "living_room"}, "preconditions": [], "expected_result": "到达 cup_01", "risk_level": "low"},
                    {"step_id": "step_02", "skill": "approach", "args": {"object_id": "cup_01"}, "preconditions": [], "expected_result": "靠近 cup_01", "risk_level": "low"},
                    {"step_id": "step_03", "skill": "grasp", "args": {"object_id": "cup_01"}, "preconditions": [], "expected_result": "抓取 cup_01", "risk_level": "low"},
                    {"step_id": "step_04", "skill": "navigate", "args": {"target": "cup_01", "location": "living_room"}, "preconditions": [], "expected_result": "到达 cup_01", "risk_level": "low"},
                    {"step_id": "step_05", "skill": "place", "args": {"object_id": "cup_01", "target": "cup_01"}, "preconditions": [], "expected_result": "将 cup_01 放置到 cup_01", "risk_level": "low"},
                ],
            },
            "final_skill_sequence": ["navigate", "approach", "grasp", "navigate", "place"],
        }

        report = executor.execute_plan(plan)

        assert report.success is False
        assert report.failed_step_id is not None
        assert report.failure_reason is not None
        assert "not a receptacle" in (report.failure_reason or "")
