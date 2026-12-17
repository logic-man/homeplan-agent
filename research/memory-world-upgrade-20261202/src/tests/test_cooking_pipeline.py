"""Native cooking state transitions and independent PDDL/observed goals."""

import pytest
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode
from homeplan_agent.schemas.task_graph import TaskGraph, TaskStep
from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator


def kitchen():
    records = [
        ("egg", "Egg", {"pickupable": True, "sliceable": True}),
        ("pan", "Pan", {"pickupable": True, "receptacle": True}),
        ("plate", "Plate", {"pickupable": True, "receptacle": True}),
        ("burner", "StoveBurner", {"receptacle": True}),
        (
            "knob",
            "StoveKnob",
            {"toggleable": True, "toggled": False, "controlled_objects": ["burner"]},
        ),
        ("counter", "CounterTop", {"receptacle": True}),
    ]
    return HomeSceneGraph(
        scene_id="FloorPlan1",
        nodes=[
            SceneNode(
                node_id="robot",
                node_type="robot",
                name="robot",
                properties={"holding": None},
            ),
            *[
                SceneNode(
                    node_id=i,
                    node_type="object",
                    name=i,
                    properties={
                        "category": cat,
                        "position": {"x": 1, "y": 1, "z": 1},
                        **props,
                    },
                )
                for i, cat, props in records
            ],
        ],
    )


def recipe():
    return [
        ("navigate", {"target": "pan"}),
        ("grasp", {"object_id": "pan"}),
        ("navigate", {"target": "burner"}),
        ("place", {"object_id": "pan", "target": "burner"}),
        ("navigate", {"target": "egg"}),
        ("grasp", {"object_id": "egg"}),
        ("navigate", {"target": "pan"}),
        ("place", {"object_id": "egg", "target": "pan"}),
        ("crack_egg", {"object_id": "egg", "target": "pan"}),
        ("navigate", {"target": "knob"}),
        ("toggle_on", {"object_id": "knob", "target": "burner"}),
        ("navigate", {"target": "pan"}),
        (
            "wait_until_cooked",
            {"object_id": "egg", "target": "pan", "heat_source": "burner"},
        ),
        ("navigate", {"target": "knob"}),
        ("toggle_off", {"object_id": "knob", "target": "burner"}),
    ]


def validate(actions):
    plan = TaskGraph(
        goal="fried egg proxy",
        task_type="interact",
        steps=[
            TaskStep(step_id=f"s{i}", skill=skill, args=args)
            for i, (skill, args) in enumerate(actions)
        ],
    )
    goals = [
        {"predicate": "object_cooked", "object": "egg"},
        {"predicate": "object_at_target", "object": "egg", "target": "pan"},
        {"predicate": "object_at_target", "object": "pan", "target": "burner"},
        {"predicate": "all_burners_off"},
        {"predicate": "not_holding"},
    ]
    return PDDLPlanValidator().validate_task_graph(
        plan, kitchen(), goal_conditions=goals
    )


def test_native_recipe_is_logically_valid_with_independent_goals():
    report = validate(recipe())
    assert report["success"], report["errors"]


def test_cooking_requires_cracked_egg():
    assert not validate([a for a in recipe() if a[0] != "crack_egg"])["success"]


def test_cooking_goal_requires_explicit_verification_step():
    assert not validate([a for a in recipe() if a[0] != "wait_until_cooked"])["success"]


def test_food_cannot_be_removed_with_burner_still_on():
    assert not validate(
        [a for a in recipe() if a[0] != "toggle_off"]
        + [("navigate", {"target": "egg"}), ("grasp", {"object_id": "egg"})]
    )["success"]


def test_heat_requires_cookware_and_food_in_place():
    assert not validate(
        [
            ("navigate", {"target": "knob"}),
            ("toggle_on", {"object_id": "knob", "target": "burner"}),
        ]
    )["success"]


def test_exact_native_crack_identity_does_not_rebind_to_other_egg():
    from homeplan_agent.simulators.object_identity import resolve_cracked_egg

    objects = [
        {"objectId": "Egg|1|EggCracked_0", "objectType": "EggCracked"},
        {"objectId": "Egg|2|EggCracked_0", "objectType": "EggCracked"},
    ]
    assert resolve_cracked_egg("Egg|1", objects) == "Egg|1|EggCracked_0"
    with pytest.raises(ValueError):
        resolve_cracked_egg("Egg|missing", objects)
    objects.append({"objectId": "Egg|1|EggCracked_1", "objectType": "EggCracked"})
    with pytest.raises(ValueError):
        resolve_cracked_egg("Egg|1", objects)


def test_observed_goal_uses_actual_cooked_flag_not_plan_prediction():
    from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker

    graph = kitchen()
    checker = GraphGoalChecker(graph)
    goal = [{"predicate": "object_cooked", "object": "egg"}]
    assert not checker.check_goal_conditions(goal)["task_success"]
    graph.get_node("egg").properties["cooked"] = True
    assert checker.check_goal_conditions(goal)["task_success"]


def test_wait_reads_native_cooked_state_and_never_calls_cook_setter():
    from types import SimpleNamespace
    from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor

    class Manager:
        def __init__(self):
            self.calls = []
            self.cooked = False

        def get_metadata(self):
            return {"objects": [{"objectId": "cracked", "isCooked": self.cooked}]}

        def step(self, action, **kwargs):
            self.calls.append(action)
            assert action == "Pass"
            self.cooked = True
            return SimpleNamespace(metadata={"lastActionSuccess": True})

    manager = Manager()
    executor = AI2ThorSkillExecutor(manager, None, "FloorPlan1")
    result = executor._exec_wait_until_cooked(
        "wait", {"object_id": "cracked", "max_passes": 2}
    )
    assert result.success and manager.calls == ["Pass"]


def test_wait_cannot_claim_cooking_success_when_observation_stays_raw():
    from types import SimpleNamespace
    from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor

    class Manager:
        def get_metadata(self):
            return {"objects": [{"objectId": "cracked", "isCooked": False}]}

        def step(self, action, **kwargs):
            assert action == "Pass"
            return SimpleNamespace(metadata={"lastActionSuccess": True})

    result = AI2ThorSkillExecutor(
        Manager(), None, "FloorPlan1"
    )._exec_wait_until_cooked("wait", {"object_id": "cracked", "max_passes": 2})
    assert not result.success and len(result.low_level_actions) == 2


def test_native_crack_updates_only_the_exact_execution_binding():
    from types import SimpleNamespace
    from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor

    class Manager:
        def get_metadata(self):
            return {
                "objects": [
                    {
                        "objectId": "Egg|1",
                        "objectType": "Egg",
                        "parentReceptacles": ["pan"],
                    }
                ]
            }

        def step(self, action, **kwargs):
            assert action == "BreakObject"
            return SimpleNamespace(
                metadata={
                    "lastActionSuccess": True,
                    "objects": [
                        {
                            "objectId": "Egg|1|EggCracked_0",
                            "objectType": "EggCracked",
                            "parentReceptacles": ["pan"],
                        }
                    ],
                }
            )

    executor = AI2ThorSkillExecutor(Manager(), None, "FloorPlan1")
    result = executor._exec_crack_egg("crack", {"object_id": "Egg|1", "target": "pan"})
    assert result.success
    assert (
        executor._runtime_references({"object_id": "Egg|1"})["object_id"]
        == "Egg|1|EggCracked_0"
    )


def test_scene_refresh_failure_cannot_be_reported_as_execution_success(monkeypatch):
    from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor
    from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorStepResult

    class Builder:
        def build(self, scene):
            return kitchen()

        def refresh_after_action(self, scene):
            raise RuntimeError("metadata unavailable")

    executor = AI2ThorSkillExecutor(object(), Builder(), "FloorPlan1")
    monkeypatch.setattr(
        executor,
        "execute_step",
        lambda s: AI2ThorStepResult(
            step_id=s["step_id"],
            skill=s["skill"],
            args=s["args"],
            success=True,
            status="SUCCESS",
        ),
    )
    task = TaskGraph(
        goal="navigate",
        task_type="interact",
        steps=[TaskStep(step_id="s", skill="navigate", args={"target": "egg"})],
    )
    report = executor.execute_plan({"task_graph": task.model_dump()})
    assert not report.success and not report.goal_success


def test_unknown_knob_state_is_not_evidence_of_safe_shutdown():
    from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker

    graph = kitchen()
    graph.get_node("knob").properties["toggled"] = None
    assert not GraphGoalChecker(graph).check_goal_conditions(
        [{"predicate": "all_burners_off"}]
    )["task_success"]
    task = TaskGraph(
        goal="inspect",
        task_type="interact",
        steps=[TaskStep(step_id="s", skill="navigate", args={"target": "pan"})],
    )
    result = PDDLPlanValidator().validate_task_graph(
        task, graph, goal_conditions=[{"predicate": "all_burners_off"}]
    )
    assert not result["success"]


def test_native_builder_preserves_unknown_switch_state():
    from homeplan_agent.simulators.ai2thor_scene_graph_builder import (
        AI2ThorSceneGraphBuilder,
    )

    node = AI2ThorSceneGraphBuilder(None)._object_to_node(
        {"objectId": "knob", "objectType": "StoveKnob", "toggleable": True}
    )
    assert node.properties["toggled"] is None
