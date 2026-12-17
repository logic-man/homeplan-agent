"""Reconcile a validated action sequence, observed dispatches, and scene evidence."""

from homeplan_agent.runtime.plan_confirmation import plan_fingerprint

_NATIVE_OBJECT_ACTIONS = {
    "PickupObject": ("grasp", "object_id"), "PutObject": ("place", "target"),
    "OpenObject": ("open", "object_id"), "CloseObject": ("close", "object_id"),
    "CleanObject": ("clean_object", "object_id"), "FillObjectWithLiquid": ("fill_with_water", "object_id"),
    "EmptyLiquidFromObject": ("empty_liquid", "object_id"), "BreakObject": ("crack_egg", "object_id"),
    "ToggleObjectOn": ("toggle_on", "object_id"), "ToggleObjectOff": ("toggle_off", "object_id"),
}


def native_action_mismatches(skill, args, actions):
    mismatches = []
    for action in actions:
        if scope := _NATIVE_OBJECT_ACTIONS.get(action.action):
            expected_skill, arg = scope
            identity = action.args.get("objectId")
            if expected_skill != skill or not identity or identity != args.get(arg):
                mismatches.append({"action": action.action, "observed_object": identity,
                                   "expected_skill": expected_skill, "expected_object": args.get(arg)})
    return mismatches


def reconcile_execution(plan, approved_sha256, dispatches, results, goals, *, validation_passed=True,
                        goal_conditions=(), final_observation=None):
    bound_sha = plan_fingerprint(plan) if plan else None
    expected = plan.get("steps", [])
    checked = []
    for index, dispatched in enumerate(dispatches):
        planned = expected[index] if index < len(expected) else {}
        bindings = dispatched["object_bindings"]
        args = {
            key: bindings.get(value, value)
            if key in {"object", "object_id", "target", "heat_source"} and isinstance(value, str)
            else value
            for key, value in planned.get("args", {}).items()
        }
        observed = results[index] if index < len(results) else None
        actions = observed.low_level_actions if observed else []
        mismatches = native_action_mismatches(dispatched["skill"], args, actions)
        match = (bool(planned) and planned["step_id"] == dispatched["step_id"]
                 and planned["skill"] == dispatched["skill"] and args == dispatched["args"]
                 and observed is not None and observed.step_id == dispatched["step_id"] and not mismatches)
        identities = dispatched["args"].values()
        checked.append({
            "approved_step_id": planned.get("step_id"), "approved_skill": planned.get("skill"),
            "approved_args": planned.get("args"), "dispatched": dispatched, "matches": match,
            "step_success": observed.success if observed is not None else None,
            "observed_before": _action_witness(observed.graph_before_summary, identities) if observed else {},
            "observed_after": _action_witness(observed.graph_after_summary, identities) if observed else {},
            "simulator_actions": [action.model_dump() for action in actions],
            "native_action_mismatches": mismatches,
        })
    plan_match = bound_sha == approved_sha256 if approved_sha256 else None
    dispatch_consistent = len(dispatches) == len(results) and all(step["matches"] for step in checked)
    final_goal_verified = bool(goals.get("task_success"))
    return {
        "approved_sha256": approved_sha256, "bound_sha256": bound_sha,
        "plan_matches_approval": plan_match, "pddl_validated": validation_passed,
        "dispatch_consistent": dispatch_consistent, "steps": checked,
        "expected_step_count": len(expected), "dispatch_count": len(dispatches),
        "final_goal_verified": final_goal_verified, "goal_evidence": goals,
        "goal_conditions": list(goal_conditions),
        "observed_final_scene": _action_witness(
            final_observation or {},
            (goal[key] for goal in goal_conditions for key in ("object", "object_id", "target") if key in goal),
        ),
        "consistent": bool(validation_passed and plan_match is not False and dispatch_consistent
                           and len(expected) == len(dispatches) and all(step["step_success"] for step in checked)
                           and final_goal_verified),
    }


def _action_witness(summary, references):
    if not summary:
        return {}
    identities = {value for value in references if isinstance(value, str)}
    observations = {key: value for key, value in summary.get("key_objects", {}).items() if key in identities}
    witness = {key: summary[key] for key in ("scene_id", "robot") if key in summary}
    if observations:
        witness["objects"] = observations
    return witness
