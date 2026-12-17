"""Persist task-scoped progress and recheck it against a freshly observed scene."""

from homeplan_agent.runtime.goal_checker import requested_conditions

_STATE_FIELDS = ("held", "parent_receptacles", "opened", "toggled", "dirty",
                 "contains_liquid", "fill_liquid", "cooked", "sliced", "broken", "position")
_REF_FIELDS = {"object_id", "object", "target", "heat_source"}


def _step_state(graph, step):
    objects = {}
    for field, identity in step.get("args", {}).items():
        if field not in _REF_FIELDS or not isinstance(identity, str):
            continue
        node = graph.get_node(identity)
        objects[identity] = (
            {key: node.properties[key] for key in _STATE_FIELDS if key in node.properties} if node else None
        )
    robot = graph.get_robot_node()
    holding = robot.properties.get("holding") if robot and step["skill"] in {"grasp", "place", "crack_egg"} else None
    return {"objects": objects, "holding": holding}


def create_checkpoint(result, graph, completed, remaining, approvals, failure, feedback, pending_feedback=False):
    task = {key: result[key] for key in ("task_id", "user_command", "task_type", "risk_level",
                                        "task_graph", "affordance_report", "grounding_context") if key in result}
    return {
        "version": 1, "scene_id": graph.scene_id, "task": task,
        "verified_steps": [{"step": step, "observed_state": _step_state(graph, step)} for step in completed],
        "remaining_steps": remaining,
        "constraints": requested_conditions(task.get("task_type", "unknown"), task.get("affordance_report") or {}),
        "historical_approvals": approvals, "failure": failure, "task_feedback": feedback,
        "pending_feedback": pending_feedback,
    }


def checkpoint_context(checkpoint, graph):
    if checkpoint.get("version") != 1 or checkpoint["scene_id"] != graph.scene_id:
        raise ValueError("检查点与当前 AI2-THOR 场景不匹配。")
    verified, unverified = [], []
    for entry in checkpoint["verified_steps"]:
        step = entry["step"]
        observed = _step_state(graph, step)
        matches = (bool(observed["objects"]) and all(state is not None for state in observed["objects"].values())
                   and observed == entry["observed_state"])
        (verified if matches else unverified).append(step)
    task = checkpoint["task"]
    failure = checkpoint["failure"]
    return {
        "original_command": task["user_command"], "previous_plan": task.get("task_graph") or {},
        "successful_steps": verified, "unverified_steps": unverified,
        "executed_step_count": len(verified), "remaining_steps": checkpoint["remaining_steps"],
        "failed_step_id": failure.get("step_id"), "failed_skill": failure.get("skill"),
        "error_type": failure.get("error_type"), "error_message": failure.get("error_message") or "用户继续暂停的任务。",
        "human_feedback": "\n".join(["用户要求从当前场景的已核验进度继续。", *checkpoint["task_feedback"]]),
        "task_feedback": checkpoint["task_feedback"],
        "historical_approvals": checkpoint["historical_approvals"], "requires_new_approval": True,
    }
