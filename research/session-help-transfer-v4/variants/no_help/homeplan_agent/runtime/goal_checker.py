from __future__ import annotations

from typing import Any

from homeplan_agent.schemas.symbolic_state import SymbolicWorldState


def grounded_goal(task_type: str, affordance: dict) -> dict | None:
    """Express the resolved user request independently of planner-generated steps."""
    if task_type == "pick_and_place":
        source = (affordance.get("source_object") or {}).get("object_id")
        target = (affordance.get("target_object") or {}).get("object_id")
        if source and target:
            return {"predicate": "object_at_target", "object_id": source, "target": target}
    if task_type == "search":
        target = (affordance.get("search_target") or {}).get("object_id")
        if target:
            return {"predicate": "object_detected", "object_id": target}
    return None


def bind_requested_conditions(selection, graph):
    """Resolve role references after clarification; capture baselines only once."""
    roles = {"$source": selection.selected_source, "$target": selection.selected_target}
    def resolve(query):
        item = roles.get(query)
        identity = item.object_id if item else query
        node = graph.get_node(identity)
        if node is None:
            raise ValueError(f"任务条件引用了未绑定的场景对象：{query}")
        return node
    goals = []
    for condition in selection.requested_conditions:
        goal = {"predicate": condition.predicate}
        if condition.predicate != "not_holding":
            node = resolve(condition.object_id)
            goal["object_id"] = node.node_id
            if condition.predicate == "object_at_target":
                goal["target"] = resolve(condition.target).node_id
            if condition.predicate in {"keep_other_instances", "keep_other_objects"}:
                for other in graph.nodes:
                    if other.node_id == node.node_id:
                        continue
                    if condition.predicate == "keep_other_instances":
                        included = other.properties.get("category") == node.properties.get("category")
                    else:
                        included = other.properties.get("pickupable") is True or other.properties.get("moveable") is True
                    if included:
                        baseline = {"predicate": "keep_in_place", "object_id": other.node_id,
                                    "position": dict(other.properties.get("position") or {}),
                                    "parents": list(other.properties.get("parent_receptacles") or [])}
                        if baseline not in goals:
                            goals.append(baseline)
                continue
            if condition.predicate == "keep_in_place":
                goal["position"] = dict(node.properties.get("position") or {})
                goal["parents"] = list(node.properties.get("parent_receptacles") or [])
        if goal not in goals:
            goals.append(goal)
    return goals


def requested_conditions(task_type: str, affordance: dict) -> list[dict]:
    goals = list(affordance.get("requested_conditions") or [])
    primary = grounded_goal(task_type, affordance)
    if primary and primary not in goals:
        goals.append(primary)
    return goals


class GoalChecker:
    """Infers and checks goal achievement from final plans and symbolic world state."""

    def infer_goal_from_plan(self, final_plan: dict) -> dict[str, Any]:
        """Infer the goal type from the final plan structure."""
        task_graph = final_plan.get("task_graph", {})
        steps = task_graph.get("steps", [])
        task_type = final_plan.get("task_type", "")
        skill_seq = [s["skill"] for s in steps]

        requested = grounded_goal(task_type, final_plan.get("affordance_report") or {})
        if requested:
            return {**requested, "type": requested["predicate"]}

        # If the plan requires human confirmation
        if "ask_human" in skill_seq:
            return {"type": "human_confirmation_required"}

        # If last meaningful step is place -> object_at_target
        place_steps = [s for s in steps if s["skill"] == "place"]
        if place_steps:
            last_place = place_steps[-1]
            return {
                "type": "object_at_target",
                "object_id": last_place["args"].get("object_id"),
                "target": last_place["args"].get("target"),
            }

        # If the plan has detect_object but no place -> object_detected
        detect_steps = [s for s in steps if s["skill"] == "detect_object"]
        if detect_steps:
            last_detect = detect_steps[-1]
            return {
                "type": "object_detected",
                "object_id": last_detect["args"].get("object_id"),
            }

        # Fallback based on task_type
        if task_type == "pick_and_place":
            return {"type": "pick_and_place", "success": len(steps) > 0}
        if task_type == "search":
            return {"type": "search_completed"}

        return {"type": "unknown"}

    def check_goal(self, goal: dict[str, Any], state: SymbolicWorldState) -> dict[str, Any]:
        """Check if the specified goal is satisfied in the current world state."""
        goal_type = goal.get("type", "")

        if goal_type == "object_at_target":
            return self._check_object_at_target(goal, state)
        if goal_type == "object_detected":
            return self._check_object_detected(goal, state)
        if goal_type == "human_confirmation_required":
            return {"type": goal_type, "success": True, "message": "Human confirmation was requested."}

        return {
            "type": goal_type,
            "success": False,
            "message": f"Unknown goal type: {goal_type}",
        }

    def _check_object_at_target(self, goal: dict, state: SymbolicWorldState) -> dict:
        obj_id = goal.get("object_id", "")
        target = goal.get("target", "")
        obj = state.objects.get(obj_id)

        if obj is None:
            return {
                "type": "object_at_target",
                "success": False,
                "object_id": obj_id,
                "target": target,
                "message": f"Object {obj_id} not found in world state.",
            }

        success = obj.location == target or obj.parent_receptacle == target
        return {
            "type": "object_at_target",
            "success": success,
            "object_id": obj_id,
            "target": target,
            "current_location": obj.location,
            "current_parent": obj.parent_receptacle,
            "message": f"Object {obj_id} is at {target}" if success else f"Object {obj_id} is at {obj.location} (target: {target})",
        }

    def _check_object_detected(self, goal: dict, state: SymbolicWorldState) -> dict:
        obj_id = goal.get("object_id", "")
        obj = state.objects.get(obj_id)

        if obj is None:
            return {
                "type": "object_detected",
                "success": False,
                "object_id": obj_id,
                "message": f"Object {obj_id} not found in world state.",
            }

        success = obj.detected or obj.visible
        return {
            "type": "object_detected",
            "success": success,
            "object_id": obj_id,
            "detected": obj.detected,
            "visible": obj.visible,
            "message": f"Object {obj_id} detected" if success else f"Object {obj_id} not detected",
        }
