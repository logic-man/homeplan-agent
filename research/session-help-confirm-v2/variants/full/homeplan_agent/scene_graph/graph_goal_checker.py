"""Graph-based goal predicate checker."""

from __future__ import annotations

from typing import Any

from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.scene_graph.graph_resolver import GraphResolver


class GraphGoalChecker:
    """Checks goal predicates against a HomeSceneGraph."""

    def __init__(self, graph: HomeSceneGraph, resolver: GraphResolver | None = None):
        self.graph = graph
        self.resolver = resolver or GraphResolver(graph)

    def check_goal_conditions(self, goal_conditions: list[dict]) -> dict[str, Any]:
        satisfied: list[dict] = []
        unsatisfied: list[dict] = []

        for gc in goal_conditions:
            predicate = gc.get("predicate", "")
            check_fn = getattr(self, f"_check_{predicate}", None)
            if check_fn is None:
                unsatisfied.append({**gc, "error": f"Unknown predicate: {predicate}"})
                continue

            result = check_fn(gc)
            if result.get("success"):
                satisfied.append({**gc, "detail": result})
            else:
                unsatisfied.append({**gc, "detail": result})

        total = len(goal_conditions)
        satisfied_count = len(satisfied)
        task_success = len(unsatisfied) == 0 and total > 0
        goal_condition_success = satisfied_count / total if total > 0 else 0.0

        return {
            "task_success": task_success,
            "goal_condition_success": goal_condition_success,
            "satisfied_goals": satisfied,
            "unsatisfied_goals": unsatisfied,
        }

    # ---- Predicate checkers ----

    def _check_observed(self, goal, expected):
        identity = goal.get("object_id") or goal.get("object")
        node = self.resolver.resolve_node(identity)
        observed = {key: node.properties.get(key) if node else None for key in expected}
        return {"success": node is not None and observed == expected, "observed": observed}

    def _check_object_clean(self, goal):
        return self._check_observed(goal, {"dirtyable": True, "dirty": False})

    def _check_object_empty_liquid(self, goal):
        return self._check_observed(goal, {"can_fill_with_liquid": True, "contains_liquid": False})

    def _check_object_filled_water(self, goal):
        return self._check_observed(goal, {"can_fill_with_liquid": True, "contains_liquid": True, "fill_liquid": "water"})

    def _check_object_at_target(self, gc: dict) -> dict:
        obj_query = gc.get("object", gc.get("object_id", ""))
        target_query = gc.get("target", "")
        obj_node = self.resolver.resolve_node(obj_query)
        target_node = self.resolver.resolve_node(target_query)

        if obj_node is None:
            return {"success": False, "reason": f"Object '{obj_query}' not found"}
        if target_node is None:
            return {"success": False, "reason": f"Target '{target_query}' not found"}

        # Check: object on target
        if self.graph.has_edge(obj_node.node_id, "on", target_node.node_id):
            return {"success": True, "method": "on_edge"}
        # Check: object inside target
        if self.graph.has_edge(obj_node.node_id, "inside", target_node.node_id):
            return {"success": True, "method": "inside_edge"}
        # Check: parent_receptacles contains target
        parent_receptacles = obj_node.properties.get("parent_receptacles", [])
        if target_node.node_id in parent_receptacles:
            return {"success": True, "method": "parent_receptacles_property"}

        return {
            "success": False,
            "reason": f"Object '{obj_query}' is not at target '{target_query}'",
            "object_id": obj_node.node_id,
            "target_id": target_node.node_id,
        }

    def _check_inside(self, gc: dict) -> dict:
        obj_query = gc.get("object", gc.get("object_id", ""))
        target_query = gc.get("target", "")
        obj_node = self.resolver.resolve_node(obj_query)
        target_node = self.resolver.resolve_node(target_query)
        if obj_node is None or target_node is None:
            return {"success": False, "reason": "Object or target not found"}
        if self.graph.has_edge(obj_node.node_id, "inside", target_node.node_id):
            return {"success": True}
        return {
            "success": False,
            "reason": f"'{obj_node.name}' not inside '{target_node.name}'",
        }

    def _check_on(self, gc: dict) -> dict:
        obj_query = gc.get("object", gc.get("object_id", ""))
        target_query = gc.get("target", "")
        obj_node = self.resolver.resolve_node(obj_query)
        target_node = self.resolver.resolve_node(target_query)
        if obj_node is None or target_node is None:
            return {"success": False, "reason": "Object or target not found"}
        if self.graph.has_edge(obj_node.node_id, "on", target_node.node_id):
            return {"success": True}
        return {
            "success": False,
            "reason": f"'{obj_node.name}' not on '{target_node.name}'",
        }

    def _check_holding(self, gc: dict) -> dict:
        robot_id = gc.get("robot", "robot_001")
        obj_query = gc.get("object", gc.get("object_id", ""))
        obj_node = self.resolver.resolve_node(obj_query)
        if obj_node is None:
            return {"success": False, "reason": f"Object '{obj_query}' not found"}
        if self.graph.has_edge(robot_id, "holding", obj_node.node_id):
            return {"success": True}
        # Also check robot properties
        robot = self.graph.get_node(robot_id)
        if robot and robot.properties.get("holding") == obj_node.node_id:
            return {"success": True}
        return {"success": False, "reason": f"Robot not holding '{obj_node.name}'"}

    def _check_not_holding(self, gc: dict) -> dict:
        robot_id = gc.get("robot", "robot_001")
        holding_edges = self.graph.get_edges(source=robot_id, relation="holding")
        robot = self.graph.get_node(robot_id)
        holding_prop = robot.properties.get("holding") if robot else None

        if robot is None:
            return {"success": False, "reason": "Robot missing from scene graph"}
        if len(holding_edges) == 0 and holding_prop is None:
            return {"success": True}
        held_obj = holding_edges[0].target if holding_edges else holding_prop
        return {"success": False, "reason": f"Robot is still holding '{held_obj}'"}

    def _check_object_detected(self, gc: dict) -> dict:
        obj_query = gc.get("object", gc.get("object_id", ""))
        obj_node = self.resolver.resolve_node(obj_query)
        if obj_node is None:
            return {"success": False, "reason": f"Object '{obj_query}' not found"}
        visible = obj_node.properties.get("visible", False)
        detected = obj_node.properties.get("detected", False)
        if visible or detected:
            return {"success": True}
        return {"success": False, "reason": f"Object '{obj_node.name}' not detected"}

    def _check_object_visible(self, gc: dict) -> dict:
        obj_query = gc.get("object", gc.get("object_id", ""))
        obj_node = self.resolver.resolve_node(obj_query)
        if obj_node is None:
            return {"success": False, "reason": f"Object '{obj_query}' not found"}
        if obj_node.properties.get("visible", False):
            return {"success": True}
        return {"success": False, "reason": f"Object '{obj_node.name}' not visible"}

    def _check_object_opened(self, gc: dict) -> dict:
        obj_query = gc.get("object", gc.get("object_id", ""))
        obj_node = self.resolver.resolve_node(obj_query)
        if obj_node is None:
            return {"success": False, "reason": f"Object '{obj_query}' not found"}
        if obj_node.properties.get("opened", False):
            return {"success": True}
        return {"success": False, "reason": f"Object '{obj_node.name}' not opened"}

    def _check_object_closed(self, gc: dict) -> dict:
        obj_query = gc.get("object", gc.get("object_id", ""))
        obj_node = self.resolver.resolve_node(obj_query)
        if obj_node is None:
            return {"success": False, "reason": f"Object '{obj_query}' not found"}
        if not obj_node.properties.get("opened", True):
            return {"success": True}
        return {"success": False, "reason": f"Object '{obj_node.name}' is still open"}

    def _check_keep_off(self, gc: dict) -> dict:
        node = self.graph.get_node(gc["object_id"])
        toggled = node.properties.get("toggled") if node else None
        return {"success": toggled is False, "observed_toggled": toggled}

    def _check_keep_in_place(self, gc: dict) -> dict:
        from math import dist
        node = self.graph.get_node(gc["object_id"])
        if node is None:
            return {"success": False}
        pos = node.properties.get("position") or {}
        before = gc.get("position") or {}
        same_support = set(node.properties.get("parent_receptacles") or []) == set(gc.get("parents") or [])
        observed = all(k in pos and k in before for k in "xyz")
        distance = dist([pos[k] for k in "xyz"], [before[k] for k in "xyz"]) if observed else None
        return {"success": same_support and distance is not None and distance <= 0.02
                and not node.properties.get("held", False),
                "distance_m": distance, "same_support": same_support, "held": node.properties.get("held")}

    def _check_object_cooked(self, gc: dict) -> dict:
        node = self.resolver.resolve_node(gc.get("object", gc.get("object_id", "")))
        return {
            "success": bool(node and node.properties.get("cooked") is True),
            "reason": "Native isCooked must be true on the observed object.",
        }

    def _check_all_burners_off(self, gc: dict) -> dict:
        knobs = [
            n for n in self.graph.nodes if n.properties.get("category") == "StoveKnob"
        ]
        if not knobs or any("toggled" not in n.properties for n in knobs):
            return {"success": False, "reason": "Missing observed stove-knob state."}
        return {
            "success": all(n.properties["toggled"] is False for n in knobs),
            "reason": "Every stove knob must be observed off.",
        }

    def infer_goal_conditions(self, final_plan: dict) -> list[dict]:
        """Infer goal conditions from a final plan."""
        states = {}
        placements = {}
        containers = {}
        hand = None
        detected = None
        for step in final_plan.get("task_graph", {}).get("steps", []):
            skill = step["skill"]
            args = step.get("args", {})
            obj = args.get("object_id", "")
            if skill == "place":
                placements[obj] = {"predicate": "object_at_target", "object": obj, "target": args.get("target", "")}
                hand = {"predicate": "not_holding", "robot": "robot_001"}
            elif skill == "grasp":
                placements.pop(obj, None)
                hand = {"predicate": "holding", "robot": "robot_001", "object": obj}
            elif skill in {"open", "close"}:
                predicate = "object_opened" if skill == "open" else "object_closed"
                containers[obj] = {"predicate": predicate, "object": obj}
            elif skill in {"clean_object", "empty_liquid", "fill_with_water"}:
                predicate = {"clean_object": "object_clean", "empty_liquid": "object_empty_liquid",
                             "fill_with_water": "object_filled_water"}[skill]
                states[obj, "clean" if skill == "clean_object" else "contents"] = {"predicate": predicate, "object_id": obj}
            elif skill == "detect_object":
                detected = {"predicate": "object_detected", "object": obj or args.get("target", "")}

        conditions = [*placements.values(), *containers.values(), *states.values()]
        if hand:
            conditions.append(hand)
        if detected and (not conditions or final_plan.get("task_type") == "search"):
            conditions.append(detected)
        return [{"id": f"G{index}", **condition} for index, condition in enumerate(conditions, 1)]
