"""Tests for the static validator component."""

import pytest

from homeplan_agent.schemas.home_scene import HomeScene, HomeObject, Room, RobotState
from homeplan_agent.schemas.skill_schema import SkillSpec
from homeplan_agent.schemas.safety_rule import SafetyRule
from homeplan_agent.schemas.task_graph import TaskGraph, TaskStep
from homeplan_agent.runtime.validators import StaticValidator


def make_scene() -> HomeScene:
    robot = RobotState(
        robot_id="r1",
        location="kitchen",
        available_skills=["navigate", "grasp", "place", "inspect_object"],
        payload_limit_kg=5.0,
    )
    cup = HomeObject(
        object_id="cup_01",
        name="杯子",
        aliases=["茶杯"],
        category="cup",
        location="living_room",
        visible=True,
        reachable=True,
        graspable=True,
        fragile=False,
        contains_liquid=None,
        estimated_weight_kg=0.2,
        receptacle=False,
    )
    invisible_obj = HomeObject(
        object_id="obj_hidden",
        name="隐藏物体",
        category="box",
        location="kitchen",
        visible=False,
        reachable=True,
        graspable=True,
    )
    unreachable_obj = HomeObject(
        object_id="obj_far",
        name="远处物体",
        category="box",
        location="kitchen",
        visible=True,
        reachable=False,
        graspable=True,
    )
    not_graspable = HomeObject(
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
            Room(room_id="living_room", name="客厅", objects=[cup, not_graspable]),
            Room(room_id="kitchen", name="厨房", objects=[invisible_obj, unreachable_obj, not_graspable, sink]),
        ],
        dynamic_entities=[],
    )


def make_skill_library() -> dict[str, SkillSpec]:
    return {
        "navigate": SkillSpec(
            skill="navigate",
            description="导航",
            required_args=["target"],
            preconditions=[],
            effects=[],
            risk_level="low",
        ),
        "grasp": SkillSpec(
            skill="grasp",
            description="抓取",
            required_args=["object_id"],
            preconditions=[],
            effects=[],
            risk_level="medium",
        ),
        "place": SkillSpec(
            skill="place",
            description="放置",
            required_args=["object_id", "target"],
            preconditions=[],
            effects=[],
            risk_level="low",
        ),
        "inspect_object": SkillSpec(
            skill="inspect_object",
            description="检查物体",
            required_args=["object_id", "attribute"],
            preconditions=[],
            effects=[],
            risk_level="low",
        ),
    }


def make_safety_rules() -> list[SafetyRule]:
    return [
        SafetyRule(
            rule_id="SR001",
            name="test rule",
            condition_type="dangerous_category",
            severity="high",
            description="test",
            dangerous_categories=["knife"],
        )
    ]


class TestStaticValidator:
    """Static validator tests."""

    def test_invalid_skill_detected(self):
        """An illegal skill should be detected."""
        scene = make_scene()
        lib = make_skill_library()
        rules = make_safety_rules()
        validator = StaticValidator(scene, lib, rules)

        tg = TaskGraph(
            goal="test",
            task_type="pick_and_place",
            steps=[
                TaskStep(
                    step_id="step_01",
                    skill="fly",  # not in library
                    args={"target": "table_01"},
                    expected_result="fly",
                )
            ],
        )

        report = validator.validate(tg)
        assert report["success"] is False
        assert any(e["type"] == "missing_skill" for e in report["errors"])

    def test_missing_required_args_detected(self):
        """Missing required_args should be detected."""
        scene = make_scene()
        lib = make_skill_library()
        rules = make_safety_rules()
        validator = StaticValidator(scene, lib, rules)

        tg = TaskGraph(
            goal="test",
            task_type="pick_and_place",
            steps=[
                TaskStep(
                    step_id="step_01",
                    skill="navigate",
                    args={},  # missing required 'target'
                    expected_result="navigate",
                )
            ],
        )

        report = validator.validate(tg)
        assert report["success"] is False
        assert any(e["type"] == "missing_required_args" for e in report["errors"])

    def test_grasp_not_graspable_fails(self):
        """Grasping a non-graspable object should fail."""
        scene = make_scene()
        lib = make_skill_library()
        rules = make_safety_rules()
        validator = StaticValidator(scene, lib, rules)

        tg = TaskGraph(
            goal="grasp table",
            task_type="pick_and_place",
            steps=[
                TaskStep(
                    step_id="step_01",
                    skill="grasp",
                    args={"object_id": "table_01"},  # not graspable
                    expected_result="grasp table",
                )
            ],
        )

        report = validator.validate(tg)
        assert report["success"] is False
        assert any(e["type"] == "object_not_graspable" for e in report["errors"])

    def test_place_non_receptacle_fails(self):
        """Placing on a non-receptacle target should fail."""
        scene = make_scene()
        lib = make_skill_library()
        rules = make_safety_rules()
        validator = StaticValidator(scene, lib, rules)

        tg = TaskGraph(
            goal="place on cup",
            task_type="pick_and_place",
            steps=[
                TaskStep(
                    step_id="step_01",
                    skill="place",
                    args={"object_id": "cup_01", "target": "cup_01"},  # cup is not receptacle
                    expected_result="place",
                )
            ],
        )

        report = validator.validate(tg)
        assert report["success"] is False
        assert any(e["type"] == "target_not_receptacle" for e in report["errors"])

    def test_grasp_invisible_object_fails(self):
        """Grasping an invisible object should fail."""
        scene = make_scene()
        lib = make_skill_library()
        rules = make_safety_rules()
        validator = StaticValidator(scene, lib, rules)

        tg = TaskGraph(
            goal="grasp hidden",
            task_type="pick_and_place",
            steps=[
                TaskStep(
                    step_id="step_01",
                    skill="grasp",
                    args={"object_id": "obj_hidden"},
                    expected_result="grasp",
                )
            ],
        )

        report = validator.validate(tg)
        assert report["success"] is False
        assert any(e["type"] == "object_not_visible" for e in report["errors"])

    def test_grasp_unreachable_object_fails(self):
        """Grasping an unreachable object should fail."""
        scene = make_scene()
        lib = make_skill_library()
        rules = make_safety_rules()
        validator = StaticValidator(scene, lib, rules)

        tg = TaskGraph(
            goal="grasp far",
            task_type="pick_and_place",
            steps=[
                TaskStep(
                    step_id="step_01",
                    skill="grasp",
                    args={"object_id": "obj_far"},
                    expected_result="grasp",
                )
            ],
        )

        report = validator.validate(tg)
        assert report["success"] is False
        assert any(e["type"] == "object_not_reachable" for e in report["errors"])

    def test_valid_plan_passes(self):
        """A valid plan should pass all checks."""
        scene = make_scene()
        lib = make_skill_library()
        rules = make_safety_rules()
        validator = StaticValidator(scene, lib, rules)

        tg = TaskGraph(
            goal="move cup to sink",
            task_type="pick_and_place",
            steps=[
                TaskStep(
                    step_id="step_01",
                    skill="navigate",
                    args={"target": "cup_01", "location": "living_room"},
                    expected_result="navigate",
                ),
                TaskStep(
                    step_id="step_02",
                    skill="grasp",
                    args={"object_id": "cup_01"},
                    expected_result="grasp",
                ),
                TaskStep(
                    step_id="step_03",
                    skill="navigate",
                    args={"target": "sink_01", "location": "kitchen"},
                    expected_result="navigate",
                ),
                TaskStep(
                    step_id="step_04",
                    skill="place",
                    args={"object_id": "cup_01", "target": "sink_01"},
                    expected_result="place",
                ),
            ],
        )

        report = validator.validate(tg)
        assert report["success"] is True
        assert len(report["errors"]) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
