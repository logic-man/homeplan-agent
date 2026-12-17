import json
import os
from types import SimpleNamespace

from homeplan_agent.runtime.studio_server import Studio
from homeplan_agent.runtime.studio_bridge import worker_identity
from homeplan_agent.runtime.cooking_human_memory import CookingHumanMemory
from homeplan_agent.runtime.failure_memory import PlanningRejected, planning_failure_report, repair_remembered_approach
from homeplan_agent.memory.memory_manager import MemoryManager


def invalid_place():
    graph = {"steps": [{"step_id": "s1", "skill": "place", "args": {"object_id": "apple", "target": "bowl"}}]}
    report = {"errors": [{"type": "pddl_precondition_failed", "step_id": "s1",
                          "message": "Preconditions [near(o0001)] of 1-th action instance place are not satisfied."}],
              "pddl": {"object_mapping": {"o0001": "bowl"}}}
    return graph, report


def test_failure_summary_survives_reload_and_matches_stage(tmp_path):
    path = tmp_path / "memory.json"
    scope = "FloorPlan1:base:42"
    bridge = CookingHumanMemory(path, "operator", scope)
    task, validation = invalid_place()
    exception = PlanningRejected("serving", task, validation)
    report = planning_failure_report(exception, "t1", "FloorPlan1")
    bridge.request_recovery("t1", report, {"stage": "serving"})
    reopened = CookingHumanMemory(path, "operator", scope)
    record = reopened.context("serving")["failure_patterns"][0]
    assert record["failure_stage"] == "serving"
    assert record["failed_step_id"] == "s1" and record["failed_step_skill"] == "place"
    assert record["error_category"] == "pddl_precondition_failed"
    assert record["failure_details"]["unsatisfied_preconditions"] == ["near(bowl)"]
    assert record["prevention_hint"]
    assert reopened.context("cooking")["failure_patterns"] == []
    assert CookingHumanMemory(path, "operator", "FloorPlan2:base:42").context("serving")["failure_patterns"] == []


def test_remembered_approach_never_replaces_task_steps():
    task, validation = invalid_place()
    memory = {"failure_patterns": [{"failed_step_skill": "place", "error_category": "pddl_precondition_failed",
               "failure_details": {"unsatisfied_preconditions": ["near(old_bowl)"]}}]}
    fixed = repair_remembered_approach(task, validation, memory)
    assert fixed["steps"][0]["skill"] == "navigate"
    assert fixed["steps"][0]["args"] == {"target": "bowl"}
    assert fixed["steps"][1] == task["steps"][0]
    assert repair_remembered_approach(task, validation, {}) is None


def test_reopened_studio_reads_the_same_live_worker(tmp_path):
    run_id = "a"*32
    folder = tmp_path/run_id
    folder.mkdir()
    (folder/"run-meta.json").write_text(json.dumps({"id":run_id,"status":"running","history":[],"turns":[]}),encoding="utf8")
    (folder/"events.jsonl").write_text(json.dumps({"kind":"observation","action":"PutObject",
       "position":{"x":1,"z":3},"inventory":[],"objects":77,"success":True})+"\n",encoding="utf8")
    pid = os.getpid()
    (tmp_path/"active-world.json").write_text(json.dumps({"id":run_id,"pid":pid,"identity":worker_identity(pid)}),encoding="utf8")
    first = Studio(runs=tmp_path)
    second = Studio(runs=tmp_path)
    assert first.state()["id"] == second.state()["id"] == run_id
    assert second.state()["action"] == "PutObject" and second.state()["busy"]
    assert not second.start("新任务")
