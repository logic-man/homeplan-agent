"""Scene-dependent PDDL validation; no simulator or model service required."""

from pathlib import Path
from copy import deepcopy

import pytest

pytest.importorskip(
    "unified_planning", reason="Install the pddl extra to run PDDL validation tests"
)

from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
from homeplan_agent.scene_graph.scene_graph_schema import (
    HomeSceneGraph,
    SceneNode,
    SceneEdge,
)
from homeplan_agent.schemas.task_graph import TaskGraph, TaskStep
from homeplan_agent.schemas.safety_rule import SafetyRule


def scene():
    return HomeSceneGraph(
        scene_id="FloorPlan1",
        nodes=[
            SceneNode(
                node_id="robot_001",
                node_type="robot",
                name="robot",
                properties={"holding": None},
            ),
            SceneNode(
                node_id="room",
                node_type="room",
                name="kitchen",
                properties={"privacy_level": "shared"},
            ),
            SceneNode(
                node_id="Cup|1",
                node_type="object",
                name="cup",
                properties={
                    "pickupable": True,
                    "visible": True,
                    "contains_liquid": False,
                    "category": "Cup",
                    "position": {"x": 1, "z": 1},
                },
            ),
            SceneNode(
                node_id="Egg|1",
                node_type="object",
                name="egg",
                properties={
                    "pickupable": True,
                    "visible": False,
                    "position": {"x": 1, "z": 2},
                },
            ),
            SceneNode(
                node_id="Fridge|1",
                node_type="receptacle",
                name="fridge",
                properties={
                    "receptacle": True,
                    "openable": True,
                    "opened": False,
                    "position": {"x": 1, "z": 2},
                },
            ),
            SceneNode(
                node_id="Sink|1",
                node_type="receptacle",
                name="sink",
                properties={"receptacle": True, "position": {"x": 3, "z": 1}},
            ),
        ],
        edges=[SceneEdge(source="Egg|1", relation="inside", target="Fridge|1")],
    )


def plan(*actions):
    return TaskGraph(
        goal="test",
        task_type="pick_and_place",
        steps=[
            TaskStep(step_id=f"s{i}", skill=skill, args=args)
            for i, (skill, args) in enumerate(actions)
        ],
    )


def move(obj="Cup|1", target="Sink|1"):
    return [
        ("navigate", {"target": obj}),
        ("grasp", {"object_id": obj}),
        ("navigate", {"target": target}),
        ("place", {"object_id": obj, "target": target}),
    ]


def validate(actions, graph=None, **kwargs):
    return PDDLPlanValidator().validate_task_graph(
        plan(*actions), graph or scene(), **kwargs
    )


def test_valid_pick_place_exports_real_pddl(tmp_path):
    graph = scene()
    before = deepcopy(graph.model_dump())
    report = validate(move(), graph, artifact_dir=tmp_path)
    assert report["success"], report
    assert report["backend"] == "pddl"
    assert graph.model_dump() == before
    assert (tmp_path / "domain.pddl").exists()
    assert (tmp_path / "problem.pddl").exists()
    assert (tmp_path / "plan.pddl").read_text().count("\n") == 4


def test_place_without_holding_is_rejected():
    report = validate(
        [
            ("navigate", {"target": "Sink|1"}),
            ("place", {"object_id": "Cup|1", "target": "Sink|1"}),
        ]
    )
    assert not report["success"]
    assert report["errors"][0]["step_id"] == "s1"
    assert report["errors"][0]["type"] == "pddl_precondition_failed"


def test_closed_fridge_then_open_changes_sequence_validity():
    actions = move("Egg|1")
    assert not validate(actions)["success"]
    actions[:0] = [
        ("navigate", {"target": "Fridge|1"}),
        ("open", {"object_id": "Fridge|1"}),
    ]
    assert validate(actions)["success"]


def test_closing_fridge_again_blocks_grasp():
    actions = [
        ("navigate", {"target": "Fridge|1"}),
        ("open", {"object_id": "Fridge|1"}),
        ("close", {"object_id": "Fridge|1"}),
        *move("Egg|1"),
    ]
    assert not validate(actions)["success"]


def test_second_grasp_rejected_while_hand_occupied():
    actions = [
        *move()[:2],
        ("navigate", {"target": "Egg|1"}),
        ("grasp", {"object_id": "Egg|1"}),
    ]
    graph = scene()
    graph.get_node("Fridge|1").properties["opened"] = True
    assert not validate(actions, graph)["success"]


@pytest.mark.parametrize(
    "actions",
    [
        [("navigate", {"target": "missing"})],
        [("fly", {"target": "Cup|1"})],
        [("grasp", {})],
        [("ask_human", {"question": "continue?"})],
        [("tidy", {"area": "kitchen"})],
    ],
)
def test_unmodelled_or_invalid_actions_fail_closed(actions):
    assert not validate(actions)["success"]


def test_inspection_is_object_and_attribute_specific():
    graph = scene()
    graph.get_node("Cup|1").properties["contains_liquid"] = "unknown"
    rules = [
        SafetyRule(
            rule_id="liquid",
            name="liquid",
            condition_type="liquid_check",
            severity="medium",
            description="inspect",
            dangerous_categories=["cup"],
        )
    ]
    assert not validate(move(), graph, safety_rules=rules)["success"]
    actions = [
        ("navigate", {"target": "Cup|1"}),
        ("inspect_object", {"object_id": "Cup|1", "attribute": "broken"}),
        *move(),
    ]
    assert not validate(actions, graph, safety_rules=rules)["success"]
    actions[1][1]["attribute"] = "contains_liquid"
    assert validate(actions, graph, safety_rules=rules)["success"]


def test_scene_holding_is_used_for_replanning():
    graph = scene()
    graph.get_robot_node().properties["holding"] = "Cup|1"
    report = validate(move()[2:], graph)
    assert report["success"], report


def test_case_insensitive_hazard_policy_is_encoded_in_pddl():
    graph = scene()
    graph.get_node("Cup|1").properties["category"] = "Knife"
    rules = [
        SafetyRule(
            rule_id="danger",
            name="danger",
            condition_type="dangerous_category",
            severity="high",
            description="hazard",
            dangerous_categories=["knife"],
        )
    ]
    report = validate(move(), graph, safety_rules=rules)
    assert not report["success"]
    assert "(hazardous " in report["pddl"]["problem"]


def test_explicit_goal_checked_independently_of_sequence():
    good = [{"predicate": "object_at_target", "object": "Cup|1", "target": "Sink|1"}]
    assert validate(move(), goal_conditions=good)["success"]
    wrong = [{"predicate": "object_at_target", "object": "Cup|1", "target": "Fridge|1"}]
    report = validate(move(), goal_conditions=wrong)
    assert not report["success"]
    assert report["errors"][0]["type"] == "pddl_goal_not_reached"


def test_same_source_target_and_non_receptacle_rejected():
    assert not validate(move(target="Cup|1"))["success"]
    assert not validate(move(target="Egg|1"))["success"]


def test_missing_backend_or_malformed_domain_never_approves(monkeypatch):
    monkeypatch.setattr(PDDLPlanValidator, "_domain_text", lambda self: "(broken)")
    report = validate(move())
    assert not report["success"]
    assert report["status"] == "HALT_FOR_HUMAN"


def test_ai2thor_orchestrator_uses_pddl_instead_of_static_rules(monkeypatch):
    from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator
    from mock_client import MockLLMClient
    from homeplan_agent.schemas.home_scene import HomeScene
    from homeplan_agent.runtime.io_utils import load_json

    orch = LLMHomePlanOrchestrator(MockLLMClient(), scene_graph=scene())

    def static_check_must_not_run(*args, **kwargs):
        pytest.fail("AI2-THOR must use PDDL instead of the static validator")

    monkeypatch.setattr(
        orch.validator, "validate_task_graph", static_check_must_not_run
    )
    static_scene = HomeScene.model_validate(
        load_json(
            Path(__file__).resolve().parents[1]
            / "homeplan_agent/data/home_scene.sample.json"
        )
    )
    from homeplan_agent.schemas.skill_schema import SkillSpec

    skills = {
        s.skill: s
        for s in (
            SkillSpec.model_validate(v)
            for v in load_json(
                Path(__file__).resolve().parents[1]
                / "homeplan_agent/data/skill_library.sample.json"
            )
        )
    }
    assert orch._validate_task_graph(plan(*move()), static_scene, skills, [])["success"]
    invalid = plan(
        ("navigate", {"target": "Sink|1"}),
        ("place", {"object_id": "Cup|1", "target": "Sink|1"}),
    )
    assert not orch._validate_task_graph(invalid, static_scene, skills, [])["success"]


def test_executor_blocks_invalid_plan_before_controller_actions():
    from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor

    class Builder:
        def build(self, scene_id):
            return scene()

    class Controller:
        def __getattr__(self, name):
            pytest.fail(f"Actuator accessed before validation: {name}")

    executor = AI2ThorSkillExecutor(Controller(), Builder(), "FloorPlan1")
    invalid = plan(
        ("navigate", {"target": "Sink|1"}),
        ("place", {"object_id": "Cup|1", "target": "Sink|1"}),
    )
    report = executor.execute_plan(
        {"task_id": "invalid", "task_graph": invalid.model_dump()}
    )
    assert not report.success
    assert report.executed_steps == 0
    assert report.validation_report["backend"] == "pddl"


def test_current_containment_not_initial_containment_controls_grasp():
    graph = scene()
    graph.get_node("Sink|1").properties["pickupable"] = True
    actions = [*move(), ("grasp", {"object_id": "Sink|1"})]
    assert not validate(actions, graph)["success"]


def test_private_room_policy_propagates_to_contained_objects():
    graph = scene()
    graph.get_node("room").properties["privacy_level"] = "private"
    graph.edges.append(SceneEdge(source="room", relation="contains", target="Cup|1"))
    rule = SafetyRule(
        rule_id="private",
        name="private",
        condition_type="privacy",
        severity="high",
        description="private",
    )
    assert not validate(move(), graph, safety_rules=[rule])["success"]


def test_replan_never_marks_invalid_pddl_plan_successful(monkeypatch):
    from types import SimpleNamespace
    import homeplan_agent.runtime.llm_orchestrator as module
    from mock_client import MockLLMClient
    from homeplan_agent.runtime.io_utils import load_json
    from homeplan_agent.schemas.agent_protocol import AgentMessage
    from homeplan_agent.schemas.home_scene import HomeScene
    from homeplan_agent.schemas.skill_schema import SkillSpec

    root = Path(__file__).resolve().parents[1] / "homeplan_agent"
    orch = module.LLMHomePlanOrchestrator(MockLLMClient(), scene_graph=scene())
    orch._cached_scene = HomeScene.model_validate(
        load_json(root / "data/home_scene.sample.json")
    )
    orch._cached_skill_library = {
        s.skill: s
        for s in (
            SkillSpec.model_validate(v)
            for v in load_json(root / "data/skill_library.sample.json")
        )
    }
    orch._cached_safety_rules = []
    grounding = SimpleNamespace(
        subgraph=SimpleNamespace(source_candidates=[], target_candidates=[])
    )
    orch._availability_mgr = SimpleNamespace(
        ensure_scene_graph_ready=lambda *a, **kw: (scene(), {})
    )
    from homeplan_agent.schemas.llm_agent_outputs import ObjectGroundingOutput
    monkeypatch.setattr(orch, "_run_llm_object_grounding", lambda *a: ObjectGroundingOutput())
    monkeypatch.setattr(orch, "_build_grounding_context_from_llm", lambda *a: grounding)
    monkeypatch.setattr(module, "build_grounding_prompt_section", lambda *a: "context")
    invalid = plan(
        ("navigate", {"target": "Sink|1"}),
        ("place", {"object_id": "Cup|1", "target": "Sink|1"}),
    )
    monkeypatch.setattr(
        orch.planner,
        "run",
        lambda **kw: AgentMessage(
            agent_id="planner",
            status="SUCCESS",
            confidence=1,
            output_payload={"task_graph": invalid.model_dump()},
        ),
    )
    result = orch.run_replan(
        {"task_id": "replan", "task_type": "pick_and_place", "risk_level": "low"},
        {"original_command": "move cup", "error_type": "object_not_visible"},
    )
    assert result["status"] != "SUCCESS"
    assert result["halt_reason"] == "replan_validation_halt"
    assert not result["validation_report"]["success"]


def test_ai2thor_missing_scene_cannot_fall_back_to_static_approval():
    from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator
    from mock_client import MockLLMClient

    orch = LLMHomePlanOrchestrator(MockLLMClient(), ai2thor_controller=object())
    report = orch._validate_task_graph(plan(*move()), None, None, [])
    assert report["backend"] == "pddl"
    assert not report["success"]


def test_missing_backend_never_approves(monkeypatch):
    import builtins

    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name.startswith("unified_planning"):
            raise ImportError("backend intentionally unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    report = validate(move())
    assert not report["success"]
    assert report["status"] == "HALT_FOR_HUMAN"
    assert report["errors"][0]["type"] == "pddl_backend_error"


def test_closed_outer_container_blocks_opening_inner_container():
    graph = scene()
    graph.nodes.append(
        SceneNode(
            node_id="Cabinet|1",
            node_type="receptacle",
            name="cabinet",
            properties={
                "receptacle": True,
                "openable": True,
                "opened": False,
                "position": {"x": 0, "z": 0},
            },
        )
    )
    graph.edges.append(
        SceneEdge(source="Fridge|1", relation="inside", target="Cabinet|1")
    )
    actions = [
        ("navigate", {"target": "Fridge|1"}),
        ("open", {"object_id": "Fridge|1"}),
        *move("Egg|1"),
    ]
    assert not validate(actions, graph)["success"]
    actions[:0] = [
        ("navigate", {"target": "Cabinet|1"}),
        ("open", {"object_id": "Cabinet|1"}),
    ]
    assert validate(actions, graph)["success"]


def test_inconsistent_inventory_fails_closed():
    graph = scene()
    graph.get_node("Cup|1").properties["held"] = True
    report = validate(move(), graph)
    assert not report["success"]
    assert (
        "inventory" in report["errors"][0]["message"]
        or "holding state" in report["errors"][0]["message"]
    )


def test_executor_preserves_validated_object_bindings(monkeypatch):
    from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor
    from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorStepResult

    graph = scene()
    graph.get_node("Cup|1").name = "Mug"
    graph.nodes.append(
        SceneNode(
            node_id="Knife|2",
            node_type="object",
            name="Mug",
            properties={
                "category": "Knife",
                "visible": True,
                "pickupable": True,
                "distance": 0.1,
            },
        )
    )

    class Builder:
        def build(self, scene_id):
            return graph

        def refresh_after_action(self, scene_id):
            return graph

    executor = AI2ThorSkillExecutor(object(), Builder(), "FloorPlan1")
    seen = []

    def record(step):
        seen.append(step["args"])
        return AI2ThorStepResult(
            step_id=step["step_id"],
            skill=step["skill"],
            args=step["args"],
            success=True,
            status="SUCCESS",
        )

    monkeypatch.setattr(executor, "execute_step", record)
    task = plan(*move())
    executor.execute_plan(
        {
            "task_id": "binding",
            "task_graph": task.model_dump(),
            "affordance_report": {
                "source_object": {"object_id": "Cup|1", "name": "Mug"}
            },
        }
    )
    assert seen[1]["object_id"] == "Cup|1"


def test_unique_alias_is_bound_to_exact_id_before_execution():
    report = validate(move(obj="cup"))
    assert report["success"]
    assert report["bound_task_graph"]["steps"][1]["args"]["object_id"] == "Cup|1"


def test_bound_resolver_never_substitutes_a_disappeared_object():
    from homeplan_agent.simulators.ai2thor_skill_executor import _BoundGraphResolver

    graph = scene()
    graph.get_node("Cup|1").name = "Cup"
    resolver = _BoundGraphResolver(graph)
    assert resolver.resolve_node("Cup|missing") is None
    assert resolver.find_receptacle("Sink|missing") is None
    assert resolver.resolve_node("Cup|1").node_id == "Cup|1"


def test_preserve_constraints_use_user_selection_and_initial_coordinates():
    from homeplan_agent.runtime.goal_checker import bind_requested_conditions
    from homeplan_agent.schemas.llm_agent_outputs import ObjectGroundingOutput
    from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker

    graph = scene()
    selected = graph.get_node("Cup|1")
    other = graph.get_node("Egg|1")
    other.properties.update(category=selected.properties["category"], position={"x": 1, "y": 0, "z": 2})
    selection = ObjectGroundingOutput(
        selected_source={"object_id": selected.node_id, "name": selected.name},
        requested_conditions=[{"predicate": "keep_other_instances", "object_id": "$source"}],
    )
    goals = bind_requested_conditions(selection, graph)
    assert [g["object_id"] for g in goals] == [other.node_id]
    checker = GraphGoalChecker(graph)
    assert checker.check_goal_conditions(goals)["task_success"]
    other.properties["position"] = {"x": 1.1, "y": 0, "z": 2}
    assert not checker.check_goal_conditions(goals)["task_success"]


def test_moving_support_of_protected_object_is_rejected_before_execution():
    graph = scene()
    child = graph.get_node("Egg|1")
    child.properties.update(position={"x": 1, "y": 1, "z": 1}, parent_receptacles=["Cup|1"])
    graph.get_node("Cup|1").properties["receptacle"] = True
    condition = {"predicate": "keep_in_place", "object_id": child.node_id,
                 "position": child.properties["position"], "parents": ["Cup|1"]}
    report = validate(move(), graph, goal_conditions=[condition])
    assert not report["success"]
    assert "violates user requirement keep_in_place" in report["errors"][0]["message"]


def test_containment_cycle_blocks_affected_objects_only():
    graph = scene()
    graph.get_node("Egg|1").properties["parent_receptacles"] = ["Fridge|1"]
    graph.get_node("Fridge|1").properties["parent_receptacles"] = ["Egg|1"]
    valid = validate(move(), graph)
    assert valid["success"]
    warning = next(w for w in valid["warnings"] if w["type"] == "ambiguous_containment")
    assert warning["object_ids"] == ["Egg|1", "Fridge|1"]
    invalid = validate(move(target="Fridge|1"), graph)
    assert not invalid["success"]
    assert "Containment cycle affects required object" in invalid["errors"][0]["message"]
