from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.io_utils import load_json
from homeplan_agent.runtime.plan_confirmation import plan_fingerprint
from homeplan_agent.runtime.task_session import run_session
from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorLowLevelAction, AI2ThorStepResult
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode


def kitchen():
    def node(identity, **props):
        return SceneNode(node_id=identity, node_type="object", name=identity, properties=props)

    return HomeSceneGraph(scene_id="kitchen", nodes=[
        SceneNode(node_id="robot_001", node_type="robot", name="robot", properties={"holding": "Cup|1"}),
        node("Cup|1", pickupable=True, held=True, category="Cup"),
        node("CounterTop|1", receptacle=True, category="CounterTop"),
        node("CounterTop|2", receptacle=True, category="CounterTop"),
        node("CounterTop|3", receptacle=True, category="CounterTop"),
    ])


def interrupted():
    return {"task_id": "t1", "user_command": "收好杯子", "task_type": "pick_and_place", "risk_level": "low",
            "task_graph": {"goal": "收好杯子", "steps": [
                {"step_id": "s1", "skill": "grasp", "args": {"object_id": "Cup|1"}},
                {"step_id": "s2", "skill": "place", "args": {"object_id": "Cup|1", "target": "CounterTop|1"}},
            ]},
            "affordance_report": {"source_object": {"object_id": "Cup|1"},
                                  "target_object": {"object_id": "CounterTop|1"},
                                  "requested_conditions": [{"predicate": "not_holding"}]}}


def test_recovery_only_exposes_concrete_candidates_that_pass_validation():
    from homeplan_agent.runtime.recovery_options import scene_recovery_options

    result = interrupted()
    tried = []

    def validate(graph, goals):
        tried.append((graph, goals))
        target = graph["steps"][-1]["args"]["target"]
        return {"success": target == "CounterTop|2", "bound_task_graph": graph}

    options = scene_recovery_options(result, kitchen(), result["task_graph"]["steps"][1:], validate)
    assert list(options) == ["destination:CounterTop|2"]
    candidate = options["destination:CounterTop|2"]["result"]
    assert [step["skill"] for step in candidate["task_graph"]["steps"]] == ["navigate", "place"]
    assert candidate["affordance_report"]["target_object"]["object_id"] == "CounterTop|2"
    assert any({"predicate": "not_holding"} in goals for _graph, goals in tried)
    assert result["affordance_report"]["target_object"]["object_id"] == "CounterTop|1"


def test_execution_audit_detects_unapproved_dispatch_even_when_goal_passes():
    from homeplan_agent.runtime.execution_audit import reconcile_execution

    plan = interrupted()["task_graph"]
    actual = {"step_id": "s1", "skill": "grasp", "args": {"object_id": "different"}, "object_bindings": {}}
    result = AI2ThorStepResult(step_id="s1", skill="grasp", args=actual["args"], success=True,
                              status="SUCCESS", graph_after_summary={"robot": {"holding": "different"}})
    audit = reconcile_execution(plan, plan_fingerprint(plan), [actual], [result], {"task_success": True})
    assert audit["plan_matches_approval"] is True
    assert audit["dispatch_consistent"] is False
    assert audit["consistent"] is False
    assert audit["steps"][0]["observed_after"] == {"robot": {"holding": "different"}}


def test_execution_audit_checks_native_action_bound_target():
    from homeplan_agent.runtime.execution_audit import reconcile_execution

    step = interrupted()["task_graph"]["steps"][1]
    plan = {"goal": "收好杯子", "steps": [step]}
    actual = {**step, "object_bindings": {}}
    result = AI2ThorStepResult(step_id="s2", skill="place", args=step["args"], success=True,
                              status="SUCCESS", low_level_actions=[
                                  AI2ThorLowLevelAction(action="PutObject", args={"objectId": "CounterTop|9"}, success=True),
                              ])
    audit = reconcile_execution(plan, plan_fingerprint(plan), [actual], [result], {"task_success": True})
    assert audit["dispatch_consistent"] is False
    assert audit["consistent"] is False


def test_native_target_mismatch_stops_before_the_next_dispatch(monkeypatch):
    from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
    from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor

    graph = kitchen()
    result = interrupted()
    monkeypatch.setattr(PDDLPlanValidator, "validate_task_graph",
                        lambda *_args, **_kwargs: {"success": True, "bound_task_graph": result["task_graph"]})
    executor = AI2ThorSkillExecutor(None, SimpleNamespace(build=lambda _: graph, refresh_after_action=lambda _: graph),
                                    "kitchen")
    executor.approved_plan_sha256 = plan_fingerprint(result["task_graph"])
    ids = []

    def dispatch(step):
        ids.append(step["step_id"])
        return AI2ThorStepResult(step_id=step["step_id"], skill=step["skill"], status="SUCCESS", success=True,
                                 low_level_actions=[AI2ThorLowLevelAction(
                                     action="PickupObject", args={"objectId": "unexpected"}, success=True)])

    monkeypatch.setattr(executor, "execute_step", dispatch)
    report = executor.execute_plan(result)
    assert ids == ["s1"]
    assert report.status == "HALT_FOR_HUMAN"


def test_resume_rechecks_observed_progress_and_never_restores_approval():
    from homeplan_agent.runtime.task_checkpoint import create_checkpoint, checkpoint_context

    result = interrupted()
    done = [result["task_graph"]["steps"][0]]
    checkpoint = create_checkpoint(result, kitchen(), done, result["task_graph"]["steps"][1:],
                                   [{"plan_sha256": "old"}], {"error_type": "navigation"}, ["保持抽屉关闭"])
    current = kitchen()
    context = checkpoint_context(checkpoint, current)
    assert context["successful_steps"] == done
    assert context["task_feedback"] == ["保持抽屉关闭"]
    assert context["historical_approvals"] == [{"plan_sha256": "old"}]
    assert context["requires_new_approval"]
    current.get_node("robot_001").properties["holding"] = None
    current.get_node("Cup|1").properties["held"] = False
    changed = checkpoint_context(checkpoint, current)
    assert changed["successful_steps"] == []
    assert changed["unverified_steps"] == done


def test_session_resume_reads_the_saved_checkpoint_and_preserves_original_command(tmp_path):
    prompts, each_turn = [], []
    checkpoint = {"task": {"user_command": "收好杯子"}, "scene_id": "kitchen", "verified_steps": []}

    def run_task(args, *_args, **_kwargs):
        each_turn.append(args)
        if len(each_turn) == 1:
            return {"status": "HALT_FOR_HUMAN", "task_checkpoint": checkpoint}, "已暂停"
        return {"status": "SUCCESS"}, "已完成"

    def ask(_question, choices, detail=""):
        prompts.append(choices)
        return HumanReply("choice", "resume" if len(prompts) == 1 else "end")

    run_session(run_task, Namespace(task="收好杯子"), None, None, None, SimpleNamespace(
        ask=ask, finish=lambda _: None), "", "", "", tmp_path/"plan.json", Path("."))
    assert "resume" in prompts[0]
    assert len(each_turn) == 2 and each_turn[-1].task == each_turn[0].task
    assert load_json(each_turn[-1].resume_checkpoint) == checkpoint
