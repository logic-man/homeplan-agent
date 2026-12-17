import hashlib
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from homeplan_agent import main
from homeplan_agent.runtime.embodied_executor import EmbodiedExecutor
from homeplan_agent.runtime.grounding_dialogue import ask_grounding
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode
from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorExecutionReport, AI2ThorStepResult
from homeplan_agent.schemas.llm_agent_outputs import ObjectGroundingOutput
from homeplan_agent.simulators import ai2thor_scene_graph_builder, ai2thor_skill_executor


def plan(target="island", navigation="navigate", *, prefix=False, approved_risk="low"):
    steps = []
    if prefix:
        steps.append({"step_id": "pick", "skill": "grasp", "args": {"object_id": "cup"}})
    navigation_field = "object_id" if navigation == "approach" else "target"
    steps.extend([
        {"step_id": "move", "skill": navigation, "args": {navigation_field: target}},
        {"step_id": "place", "skill": "place", "args": {"object_id": "cup", "target": target}},
    ])
    task_graph = {"goal": "收好杯子", "task_type": "pick_and_place", "steps": steps}
    return {
        "task_id": "trial", "status": "SUCCESS", "user_command": "收好杯子", "risk_level": approved_risk,
        "task_type": "pick_and_place", "task_graph": task_graph,
        "validation_report": {"rule_validation": {"success": True, "bound_task_graph": task_graph}},
    }


def fingerprint(graph):
    return hashlib.sha256(json.dumps(graph, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def test_fresh_pddl_binding_must_match_approval_before_dispatch(monkeypatch):
    graph = HomeSceneGraph(scene_id="kitchen")
    approved, changed = plan(), plan("drawer")
    monkeypatch.setattr(PDDLPlanValidator, "validate_task_graph",
                        lambda *_a, **_kw: {"success": True, "bound_task_graph": changed["task_graph"]})
    executor = ai2thor_skill_executor.AI2ThorSkillExecutor(
        None, SimpleNamespace(build=lambda _: graph), "kitchen")
    executor.approved_plan_sha256 = fingerprint(approved["task_graph"])

    def unexpected_dispatch(_step):
        pytest.fail("An action was dispatched after the plan binding changed")

    monkeypatch.setattr(executor, "execute_step", unexpected_dispatch)
    report = executor.execute_plan(approved)
    assert report.status == "HALT_FOR_HUMAN"
    assert report.executed_steps == 0
    assert report.step_results[0].error_type == "execution_approval_mismatch"


@pytest.mark.parametrize("new_target,mode,new_risk,expected_reviews", [
    ("island", "changed", "low", 1), ("drawer", "changed", "low", 2),
    ("island", "always", "low", 2), ("island", "changed", "medium", 2),
])
def test_navigation_recovery_reuses_only_covered_approval(monkeypatch, new_target, mode, new_risk, expected_reviews):
    graph = HomeSceneGraph(scene_id="kitchen")
    monkeypatch.setattr(ai2thor_scene_graph_builder, "AI2ThorSceneGraphBuilder",
                        lambda _: SimpleNamespace(build=lambda _scene: graph))
    reviews, executions = [], []

    def ask(question, choices, detail=""):
        assert "execute" in choices
        reviews.append(detail)
        return HumanReply("choice", "execute")

    def execute(result, **_kwargs):
        executions.append(result)
        if len(executions) == 1:
            return AI2ThorExecutionReport(
                task_id="trial", scene_id="kitchen", status="FAILED", executed_steps=2,
                failed_step_id="move", failure_reason="blocked path", step_results=[
                    AI2ThorStepResult(step_id="pick", skill="grasp", success=True, status="SUCCESS"),
                    AI2ThorStepResult(step_id="move", skill="navigate", status="FAILED", error_type="navigate_failed"),
                ])
        return AI2ThorExecutionReport(task_id="trial", scene_id="kitchen", status="SUCCESS", success=True,
                                     goal_success=True)

    monkeypatch.setattr(ai2thor_skill_executor, "AI2ThorSkillExecutor",
                        lambda *_: SimpleNamespace(execute_plan=execute, current_graph=graph))
    executor = EmbodiedExecutor(
        None, replan_callback=lambda *_: plan(new_target, navigation="approach", approved_risk=new_risk),
        human_dialogue=SimpleNamespace(ask=ask), require_plan_confirmation=True,
        replan_review=mode,
    )
    result, _ = executor.run_with_recovery(plan(prefix=True))
    assert result["status"] == "SUCCESS"
    assert len(executions) == 2
    assert len(reviews) == expected_reviews
    if expected_reviews == 1:
        assert result["execution_approvals"][-1]["mode"] == "reused_navigation"
    elif new_target == "drawer":
        assert all(word in reviews[-1] for word in ("变更", "island", "drawer"))


def test_grounding_choice_is_named_by_the_bound_scene_object():
    items = [{"object_id": key, "name": name} for key, name in
             (("egg_a", "冰箱旁的鸡蛋"), ("egg_b", "架子上的鸡蛋"))]
    graph = HomeSceneGraph(scene_id="kitchen", nodes=[
        SceneNode(node_id=obj["object_id"], name=obj["name"], node_type="object") for obj in items
    ])
    output = ObjectGroundingOutput(
        selected_source=items[0], alternative_sources=items[1:], needs_human=True,
        human_question="要选哪颗蛋？", human_options=[
            {"label": items[1]["name"], "source_object_id": "egg_a"},
            {"label": items[0]["name"], "source_object_id": "egg_b"},
        ],
    )

    def ask(_question, choices, detail=""):
        selected = next(key for key, label in choices.items() if items[0]["name"] in label)
        return HumanReply("choice", selected)

    resolved, _, _ = ask_grounding(SimpleNamespace(ask=ask), output, graph, "选蛋")
    assert resolved.selected_source.object_id == "egg_a"


@pytest.mark.parametrize("reason,reply_count", [("repair_failed", 1), ("high_risk_or_unsafe", 0)])
def test_planning_halt_offers_recovery_inside_the_same_task(tmp_path, monkeypatch, reason, reply_count):
    from homeplan_agent.runtime import llm_orchestrator

    prompts, commands = [], []

    class Orchestrator:
        def __init__(self, *_args, **_kwargs):
            pass

        def run(self, user_command, *_args, **_kwargs):
            commands.append(user_command)
            return {"task_id": "trial", "user_command": user_command, "status": "HALT_FOR_HUMAN",
                    "halt_reason": reason, "human_request": {"question": "请选一个杯子", "options": ["蓝色杯子"]}} if (
                        len(commands) == 1) else {"task_id": "trial", "status": "SUCCESS"}

    def ask_request(question, choices, *, detail="", interaction_type, **_metadata):
        prompts.append((question, interaction_type))
        selected = next(key for key, label in choices.items() if label == "蓝色杯子")
        return HumanReply("choice", selected)

    monkeypatch.setattr(llm_orchestrator, "LLMHomePlanOrchestrator", Orchestrator)
    result, _ = main._run_task(
        Namespace(task="整理杯子", execute_symbolic=False, use_ai2thor=False, semantic_mapper_model=""),
        None, None, None, SimpleNamespace(ask_request=ask_request), "", "", "",
        tmp_path / "plan.json", tmp_path / "execution.json", Path("."), recent_turns=[])
    assert len(prompts) == reply_count
    assert len(commands) == 1 + reply_count
    if reply_count:
        assert prompts == [("请选一个杯子", "recovery")]
        assert commands[-1].startswith("整理杯子")
        assert "蓝色杯子" in commands[-1]
        assert result["status"] == "SUCCESS"
