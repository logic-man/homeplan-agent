from __future__ import annotations

from typing import Any

from homeplan_agent.schemas.task_graph import TaskStep
from homeplan_agent.schemas.symbolic_state import SymbolicWorldState


class PreconditionChecker:
    """Checks preconditions for each skill step against the symbolic world state."""

    # Mapping from skill -> list of precondition check functions
    SKILL_PRECONDITIONS: dict[str, list[str]] = {
        "navigate": ["target_exists"],
        "scan_area": [],
        "detect_object": [],
        "inspect_object": ["object_exists", "object_visible"],
        "approach": ["object_exists", "object_reachable"],
        "grasp": [
            "object_exists",
            "object_visible",
            "object_reachable",
            "object_graspable",
            "robot_hand_empty",
            "payload_not_exceeded",
        ],
        "place": [
            "robot_holding_object",
            "target_exists",
            "target_reachable",
            "target_is_receptacle",
        ],
        "ask_human": [],
        "wait": [],
    }

    def check(self, step: TaskStep, state: SymbolicWorldState) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        preconditions = self.SKILL_PRECONDITIONS.get(step.skill, [])

        for pc in preconditions:
            check_fn = getattr(self, f"_check_{pc}", None)
            if check_fn is None:
                results.append({"name": pc, "success": True, "message": f"check_{pc} not implemented, skipping"})
                continue
            results.append(check_fn(step, state))

        # Additional inspection check for grasp on liquid containers
        if step.skill == "grasp":
            insp_result = self._check_inspection_done(step, state)
            if insp_result is not None:
                results.append(insp_result)

        return results

    # ---- Individual checks ----

    def _check_target_exists(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        target = step.args.get("target", "")
        obj = state.objects.get(target)
        room = state.rooms.get(target)
        exists = obj is not None or room is not None
        return {
            "name": "target_exists",
            "success": exists,
            "message": f"target {target} {'exists' if exists else 'does not exist'}",
        }

    def _check_object_exists(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        obj_id = step.args.get("object_id", "")
        obj = state.objects.get(obj_id)
        return {
            "name": "object_exists",
            "success": obj is not None,
            "message": f"{obj_id} {'exists' if obj else 'does not exist'}",
        }

    def _check_object_visible(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        obj_id = step.args.get("object_id", "")
        obj = state.objects.get(obj_id)
        if obj is None:
            return {"name": "object_visible", "success": False, "message": f"{obj_id} not found"}
        return {
            "name": "object_visible",
            "success": obj.visible,
            "message": f"{obj_id} is {'visible' if obj.visible else 'not visible'}",
        }

    def _check_object_reachable(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        obj_id = step.args.get("object_id", "")
        obj = state.objects.get(obj_id)
        if obj is None:
            return {"name": "object_reachable", "success": False, "message": f"{obj_id} not found"}
        return {
            "name": "object_reachable",
            "success": obj.reachable,
            "message": f"{obj_id} is {'reachable' if obj.reachable else 'not reachable'}",
        }

    def _check_object_graspable(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        obj_id = step.args.get("object_id", "")
        obj = state.objects.get(obj_id)
        if obj is None:
            return {"name": "object_graspable", "success": False, "message": f"{obj_id} not found"}
        return {
            "name": "object_graspable",
            "success": obj.graspable,
            "message": f"{obj_id} is {'graspable' if obj.graspable else 'not graspable'}",
        }

    def _check_robot_hand_empty(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        empty = state.robot.holding is None
        return {
            "name": "robot_hand_empty",
            "success": empty,
            "message": "robot hand is empty" if empty else f"robot is holding {state.robot.holding}",
        }

    def _check_robot_holding_object(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        obj_id = step.args.get("object_id", "")
        holding = state.robot.holding == obj_id
        return {
            "name": "robot_holding_object",
            "success": holding,
            "message": f"robot is holding {obj_id}" if holding else f"robot is not holding {obj_id} (holding: {state.robot.holding})",
        }

    def _check_target_reachable(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        target = step.args.get("target", "")
        obj = state.objects.get(target)
        if obj is None:
            return {"name": "target_reachable", "success": False, "message": f"target {target} not found"}
        return {
            "name": "target_reachable",
            "success": obj.reachable,
            "message": f"target {target} is {'reachable' if obj.reachable else 'not reachable'}",
        }

    def _check_target_is_receptacle(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        target = step.args.get("target", "")
        obj = state.objects.get(target)
        if obj is None:
            return {"name": "target_is_receptacle", "success": False, "message": f"target {target} not found"}
        return {
            "name": "target_is_receptacle",
            "success": obj.receptacle,
            "message": f"target {target} is {'a receptacle' if obj.receptacle else 'not a receptacle'}",
        }

    def _check_payload_not_exceeded(self, step: TaskStep, state: SymbolicWorldState) -> dict:
        obj_id = step.args.get("object_id", "")
        obj = state.objects.get(obj_id)
        if obj is None or obj.estimated_weight_kg is None:
            return {"name": "payload_not_exceeded", "success": True, "message": "weight unknown or object missing, skipping"}
        ok = obj.estimated_weight_kg <= state.robot.payload_limit_kg
        return {
            "name": "payload_not_exceeded",
            "success": ok,
            "message": f"payload ok ({obj.estimated_weight_kg} <= {state.robot.payload_limit_kg})" if ok else f"payload exceeded ({obj.estimated_weight_kg} > {state.robot.payload_limit_kg})",
        }

    def _check_inspection_done(self, step: TaskStep, state: SymbolicWorldState) -> dict | None:
        """Check that liquid containers have been inspected before grasp."""
        obj_id = step.args.get("object_id", "")
        obj = state.objects.get(obj_id)
        if obj is None:
            return None
        if obj.contains_liquid != "unknown":
            return None
        inspected = "contains_liquid" in obj.inspected_attributes
        return {
            "name": "inspection_done",
            "success": inspected,
            "message": f"{obj_id} {'has been inspected' if inspected else 'has NOT been inspected for liquid before grasp'}",
        }
