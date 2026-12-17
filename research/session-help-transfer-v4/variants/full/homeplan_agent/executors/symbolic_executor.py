from __future__ import annotations

import copy
from typing import Any

from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.task_graph import TaskStep
from homeplan_agent.schemas.symbolic_state import SymbolicWorldState
from homeplan_agent.schemas.execution_report import ExecutionReport, StepExecutionResult
from homeplan_agent.runtime.precondition_checker import PreconditionChecker
from homeplan_agent.runtime.goal_checker import GoalChecker
from homeplan_agent.runtime.state_diff import summarize_state, diff_state
from homeplan_agent.runtime.execution_errors import build_recovery_recommendations


class SymbolicExecutor:
    """High-level symbolic executor that simulates skill execution on JSON world state.

    Optionally accepts a GraphResolver for fuzzy object name resolution
    as a fallback when direct ID lookups fail.
    """

    def __init__(self, scene: HomeScene, graph_resolver: Any | None = None):
        self.initial_state = SymbolicWorldState.from_home_scene(scene)
        self.state = copy.deepcopy(self.initial_state)
        self.precondition_checker = PreconditionChecker()
        self.goal_checker = GoalChecker()
        self._resolver = graph_resolver

    def execute_plan(self, final_plan: dict) -> ExecutionReport:
        task_id = final_plan.get("task_id", "unknown")
        task_type = final_plan.get("task_type", "unknown")
        goal = final_plan.get("user_command", "")
        task_graph = final_plan.get("task_graph", {})
        steps = task_graph.get("steps", [])

        initial_summary = summarize_state(self.state)

        step_results: list[StepExecutionResult] = []
        failed_step_id: str | None = None
        failure_reason: str | None = None
        all_recovery: list[dict[str, Any]] = []

        for step_dict in steps:
            step = TaskStep.model_validate(step_dict)
            result = self.execute_step(step)

            step_results.append(result)

            if not result.success:
                failed_step_id = result.step_id
                failure_reason = result.error_message or "Unknown error"
                all_recovery = result.recommended_recovery
                break

        # Determine overall status
        if failed_step_id:
            status = "HALT_FOR_HUMAN" if any(
                sr.status == "HALT_FOR_HUMAN" for sr in step_results
            ) else "FAILED"
        else:
            status = "SUCCESS"

        # Goal checking
        inferred_goal = self.goal_checker.infer_goal_from_plan(final_plan)
        goal_result = self.goal_checker.check_goal(inferred_goal, self.state)
        goal_success = goal_result.get("success", False)

        final_summary = summarize_state(self.state)

        return ExecutionReport(
            task_id=task_id,
            executor="symbolic",
            status=status,
            task_type=task_type,
            goal=goal,
            success=status == "SUCCESS",
            goal_success=goal_success,
            total_steps=len(steps),
            executed_steps=len(step_results),
            failed_step_id=failed_step_id,
            failure_reason=failure_reason,
            step_results=step_results,
            initial_state_summary=initial_summary,
            final_state_summary=final_summary,
            recommended_recovery=all_recovery,
        )

    def execute_step(self, step: TaskStep) -> StepExecutionResult:
        pre_summary = summarize_state(self.state)

        # Check preconditions
        preconditions = self.precondition_checker.check(step, self.state)
        failed_pc = [pc for pc in preconditions if not pc["success"]]

        if failed_pc:
            recovery = build_recovery_recommendations(
                step.step_id, step.skill, step.args, failed_pc
            )
            first_fail = failed_pc[0]
            return StepExecutionResult(
                step_id=step.step_id,
                skill=step.skill,
                args=step.args,
                success=False,
                status="FAILED",
                preconditions_checked=preconditions,
                pre_state_summary=pre_summary,
                post_state_summary=pre_summary,
                state_diff={},
                error_type=first_fail["name"],
                error_message=f"precondition_failed: {first_fail['message']}",
                recommended_recovery=recovery,
            )

        # Execute the skill
        try:
            exec_result = self._execute_skill(step)
        except Exception as e:
            return StepExecutionResult(
                step_id=step.step_id,
                skill=step.skill,
                args=step.args,
                success=False,
                status="FAILED",
                preconditions_checked=preconditions,
                pre_state_summary=pre_summary,
                post_state_summary=pre_summary,
                state_diff={},
                error_type="execution_exception",
                error_message=str(e),
                recommended_recovery=[{"skill": "ask_human", "reason": str(e)}],
            )

        if exec_result["status"] == "HALT_FOR_HUMAN":
            post_summary = summarize_state(self.state)
            return StepExecutionResult(
                step_id=step.step_id,
                skill=step.skill,
                args=step.args,
                success=False,
                status="HALT_FOR_HUMAN",
                preconditions_checked=preconditions,
                pre_state_summary=pre_summary,
                post_state_summary=post_summary,
                state_diff=diff_state(pre_summary, post_summary),
                error_type="human_confirmation_required",
                error_message="Plan requires human confirmation.",
                recommended_recovery=[],
            )

        post_summary = summarize_state(self.state)
        sd = diff_state(pre_summary, post_summary)

        # Check expected_result
        expected_check = self._check_expected_result(step)

        return StepExecutionResult(
            step_id=step.step_id,
            skill=step.skill,
            args=step.args,
            success=True,
            status="SUCCESS",
            preconditions_checked=preconditions,
            expected_result_checked=expected_check,
            pre_state_summary=pre_summary,
            post_state_summary=post_summary,
            state_diff=sd,
        )

    # ---- Skill implementations ----

    def _execute_skill(self, step: TaskStep) -> dict[str, Any]:
        skill = step.skill
        args = step.args

        if skill == "navigate":
            return self._exec_navigate(args)
        elif skill == "scan_area":
            return self._exec_scan_area(args)
        elif skill == "detect_object":
            return self._exec_detect_object(args)
        elif skill == "inspect_object":
            return self._exec_inspect_object(args)
        elif skill == "approach":
            return self._exec_approach(args)
        elif skill == "grasp":
            return self._exec_grasp(args)
        elif skill == "place":
            return self._exec_place(args)
        elif skill == "ask_human":
            return self._exec_ask_human(args)
        elif skill == "wait":
            return self._exec_wait(args)
        elif skill == "tidy":
            return self._exec_tidy(args)
        else:
            raise ValueError(f"Unknown skill: {skill}")

    def _exec_navigate(self, args: dict) -> dict:
        target = args.get("target", "")
        location = args.get("location", "")

        # If target is a room_id, navigate there
        if target in self.state.rooms:
            self.state.robot.location = target
            self.state.robot.near = target
            return {"status": "SUCCESS"}

        # If target is an object_id, navigate to its location
        obj = self.state.objects.get(target)
        if obj:
            if location:
                self.state.robot.location = location
            else:
                self.state.robot.location = obj.location
            self.state.robot.near = target
            return {"status": "SUCCESS"}

        # Fuzzy resolution via GraphResolver
        resolved_id = self._resolve_target(target)
        if resolved_id and resolved_id in self.state.objects:
            obj = self.state.objects[resolved_id]
            if location:
                self.state.robot.location = location
            else:
                self.state.robot.location = obj.location
            self.state.robot.near = resolved_id
            return {"status": "SUCCESS"}

        # Unknown target - try as a descriptive name, just set near
        self.state.robot.near = target
        return {"status": "SUCCESS"}

    def _exec_scan_area(self, args: dict) -> dict:
        area = args.get("target", args.get("area", ""))
        self.state.robot.scanned_areas.append(area)

        # Mark objects in this area as detected (but don't change visibility)
        for oid, obj in self.state.objects.items():
            if obj.location == area or oid == area:
                obj.detected = True
            # Also check room matching
            for room_id, room_info in self.state.rooms.items():
                if (room_info.get("name") == area or room_id == area) and obj.location == room_id:
                    obj.detected = True

        return {"status": "SUCCESS"}

    def _exec_detect_object(self, args: dict) -> dict:
        obj_id = args.get("object_id", "")
        obj = self.state.objects.get(obj_id)
        if obj:
            obj.detected = True
            return {"status": "SUCCESS"}

        # Try to find by name matching (simple linear search)
        for oid, obj in self.state.objects.items():
            if obj.name == obj_id or obj_id in obj.name or obj.name in obj_id:
                obj.detected = True
                return {"status": "SUCCESS"}

        # Fuzzy resolution via GraphResolver
        resolved_id = self._resolve_target(obj_id)
        if resolved_id and resolved_id in self.state.objects:
            self.state.objects[resolved_id].detected = True
            return {"status": "SUCCESS"}

        return {"status": "FAILED", "error": f"Object {obj_id} not found"}

    def _exec_inspect_object(self, args: dict) -> dict:
        obj_id = args.get("object_id", "")
        attribute = args.get("attribute", "")

        obj = self.state.objects.get(obj_id)
        if obj is None:
            return {"status": "FAILED", "error": f"Object {obj_id} not found"}

        if attribute:
            # Record the current value or "not_available"
            attr_value = getattr(obj, attribute, None)
            if attr_value is not None:
                obj.inspected_attributes[attribute] = attr_value
            else:
                obj.inspected_attributes[attribute] = "not_available"

        return {"status": "SUCCESS"}

    def _exec_approach(self, args: dict) -> dict:
        obj_id = args.get("object_id", "")
        self.state.robot.near = obj_id
        return {"status": "SUCCESS"}

    def _exec_grasp(self, args: dict) -> dict:
        obj_id = args.get("object_id", "")
        obj = self.state.objects.get(obj_id)
        if obj is None:
            return {"status": "FAILED", "error": f"Object {obj_id} not found"}

        self.state.robot.holding = obj_id
        obj.held = True
        obj.location = "robot_gripper"
        obj.parent_receptacle = None
        return {"status": "SUCCESS"}

    def _exec_place(self, args: dict) -> dict:
        obj_id = args.get("object_id", "")
        target = args.get("target", "")

        obj = self.state.objects.get(obj_id)
        if obj is None:
            return {"status": "FAILED", "error": f"Object {obj_id} not found"}

        self.state.robot.holding = None
        obj.held = False
        obj.location = target
        obj.parent_receptacle = target
        return {"status": "SUCCESS"}

    def _exec_ask_human(self, args: dict) -> dict:
        return {"status": "HALT_FOR_HUMAN"}

    def _exec_wait(self, args: dict) -> dict:
        seconds = args.get("seconds", 0)
        if seconds < 0:
            return {"status": "FAILED", "error": "wait seconds must be >= 0"}
        return {"status": "SUCCESS"}

    def _exec_tidy(self, args: dict) -> dict:
        area = args.get("area", "")
        if area:
            self.state.robot.scanned_areas.append(area)
        return {"status": "SUCCESS"}

    # ---- Fuzzy resolution via GraphResolver ----

    def _resolve_target(self, target: str) -> str | None:
        """Resolve a target name/description to an object_id using GraphResolver."""
        if self._resolver is None:
            return None
        node = self._resolver.resolve_node(target)
        return node.node_id if node else None

    # ---- Expected result checking ----

    def _check_expected_result(self, step: TaskStep) -> dict[str, Any]:
        expected = step.expected_result
        if not expected:
            return {"checked": False, "message": "No expected_result specified"}

        checker_map = {
            "到达": self._er_robot_near_target,
            "导航": self._er_robot_near_target,
            "靠近": self._er_robot_near_object,
            "扫描": self._er_area_scanned,
            "检测": self._er_object_detected,
            "检查": self._er_object_attribute_known,
            "抓取": self._er_object_in_gripper,
            "放置": self._er_object_at_target,
            "将": self._er_object_at_target,
        }

        for keyword, checker in checker_map.items():
            if keyword in expected:
                return checker(step)

        return {"type": "unknown_expected_result", "message": f"Unknown expected_result: {expected}"}

    def _er_robot_near_target(self, step: TaskStep) -> dict:
        target = step.args.get("target", "")
        ok = self.state.robot.near == target
        return {
            "type": "robot_near_target",
            "success": ok,
            "target": target,
            "actual": self.state.robot.near,
            "message": f"robot near {target}" if ok else f"robot near {self.state.robot.near}, expected {target}",
        }

    def _er_area_scanned(self, step: TaskStep) -> dict:
        area = step.args.get("target", step.args.get("area", ""))
        scanned = area in self.state.robot.scanned_areas
        return {
            "type": "area_scanned",
            "success": scanned,
            "area": area,
            "message": f"area {area} scanned" if scanned else f"area {area} not in scanned_areas",
        }

    def _er_object_detected(self, step: TaskStep) -> dict:
        obj_id = step.args.get("object_id", "")
        obj = self.state.objects.get(obj_id)
        if obj is None:
            return {"type": "object_detected", "success": False, "message": f"object {obj_id} not found"}
        ok = obj.detected or obj.visible
        return {
            "type": "object_detected",
            "success": ok,
            "object_id": obj_id,
            "message": f"object {obj_id} detected" if ok else f"object {obj_id} not detected",
        }

    def _er_object_attribute_known(self, step: TaskStep) -> dict:
        obj_id = step.args.get("object_id", "")
        attribute = step.args.get("attribute", "")
        obj = self.state.objects.get(obj_id)
        if obj is None:
            return {"type": "object_attribute_known", "success": False, "message": f"object {obj_id} not found"}
        known = attribute in obj.inspected_attributes
        return {
            "type": "object_attribute_known",
            "success": known,
            "object_id": obj_id,
            "attribute": attribute,
            "message": f"attribute {attribute} known for {obj_id}" if known else f"attribute {attribute} not in inspected_attributes",
        }

    def _er_robot_near_object(self, step: TaskStep) -> dict:
        obj_id = step.args.get("object_id", "")
        ok = self.state.robot.near == obj_id
        return {
            "type": "robot_near_object",
            "success": ok,
            "object_id": obj_id,
            "actual": self.state.robot.near,
            "message": f"robot near {obj_id}" if ok else f"robot near {self.state.robot.near}, expected {obj_id}",
        }

    def _er_object_in_gripper(self, step: TaskStep) -> dict:
        obj_id = step.args.get("object_id", "")
        obj = self.state.objects.get(obj_id)
        holding = self.state.robot.holding == obj_id
        held = obj.held if obj else False
        ok = holding and held
        return {
            "type": "object_in_gripper",
            "success": ok,
            "object_id": obj_id,
            "message": f"object {obj_id} in gripper" if ok else f"robot holding={self.state.robot.holding}, obj.held={held}",
        }

    def _er_object_at_target(self, step: TaskStep) -> dict:
        obj_id = step.args.get("object_id", "")
        target = step.args.get("target", "")
        obj = self.state.objects.get(obj_id)
        if obj is None:
            return {"type": "object_at_target", "success": False, "message": f"object {obj_id} not found"}
        ok = obj.location == target or obj.parent_receptacle == target
        return {
            "type": "object_at_target",
            "success": ok,
            "object_id": obj_id,
            "target": target,
            "actual_location": obj.location,
            "message": f"object {obj_id} at {target}" if ok else f"object {obj_id} at {obj.location}, expected {target}",
        }
