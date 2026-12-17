"""Human feedback remains explicit and task-scoped; memories are reused by user/scene."""

from homeplan_agent.runtime.cooking_human_memory import CookingHumanMemory
from homeplan_agent.schemas.ai2thor_execution_report import (
    AI2ThorExecutionReport,
    AI2ThorStepResult,
)


def failed_report():
    return AI2ThorExecutionReport(
        task_id="episode",
        scene_id="FloorPlan1",
        status="FAILED",
        failed_step_id="serve",
        failure_reason="No valid positions to place object found",
        step_results=[
            AI2ThorStepResult(
                step_id="serve", skill="place", error_type="ai2thor_action_failed"
            )
        ],
    )


def test_real_failure_generates_human_request_and_existing_failure_memory(tmp_path):
    bridge = CookingHumanMemory(tmp_path / "memory.json", "alice", "FloorPlan1:rich:42")
    request = bridge.request_recovery(
        "episode", failed_report(), {"original_goal": "serve eggs on plate"}
    )
    assert request["status"] == "HALT_FOR_HUMAN"
    assert request["human_request"]["interaction_type"] == "recovery"
    assert (
        len(bridge.manager.get_failure_patterns("alice", task_type=bridge.task_type))
        == 1
    )
    assert bridge.context()["failure_patterns"]


def test_temporary_goal_revision_is_not_silently_stored_as_permanent_preference(
    tmp_path,
):
    bridge = CookingHumanMemory(tmp_path / "memory.json", "alice", "FloorPlan1:rich:42")
    bridge.record_feedback("episode", "本次允许改成锅内出餐", scope="current_task")
    user = bridge.manager.get_user_memory("alice")
    assert len(user.human_feedback) == 1
    assert not user.preferences


def test_memory_context_isolated_by_user_and_scene(tmp_path):
    path = tmp_path / "memory.json"
    a = CookingHumanMemory(path, "alice", "scene-a")
    a.request_recovery("episode", failed_report(), {"original_goal": "serve"})
    assert (
        CookingHumanMemory(path, "bob", "scene-a").context()["failure_patterns"] == []
    )
    assert (
        CookingHumanMemory(path, "alice", "scene-b").context()["failure_patterns"] == []
    )


def test_approved_revision_does_not_record_original_success_template(tmp_path):
    bridge = CookingHumanMemory(tmp_path / "memory.json", "alice", "scene")
    report = failed_report()
    bridge.request_recovery("episode", report, {"original_goal": "plate"})
    report.success = True
    report.goal_success = True
    report.status = "SUCCESS"
    bridge.record_outcome(
        "episode", report, ["counter this time"], False, True, "counter"
    )
    context = bridge.context()
    assert not context.get("similar_plan")
    note = context["episode_reflections"][-1]
    assert note["original_goal_success"] is False
    assert note["effective_goal_success"] is True
