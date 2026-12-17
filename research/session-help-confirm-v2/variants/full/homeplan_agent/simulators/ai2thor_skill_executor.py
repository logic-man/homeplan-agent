"""Maps high-level skills to AI2-THOR actions and executes them."""

from __future__ import annotations


from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.scene_graph.graph_resolver import GraphResolver
from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker
from homeplan_agent.scene_graph.graph_diff import graph_summary
from homeplan_agent.runtime.execution_audit import native_action_mismatches, reconcile_execution
from homeplan_agent.schemas.ai2thor_execution_report import (
    AI2ThorExecutionReport,
    AI2ThorStepResult,
    AI2ThorLowLevelAction,
)
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from homeplan_agent.simulators.ai2thor_scene_graph_builder import (
    AI2ThorSceneGraphBuilder,
)


class _BoundGraphResolver(GraphResolver):
    """Execute validated IDs only; disappearance must never select another object."""

    def resolve_node(self, query, node_types=None, **kwargs):
        node = self.graph.get_node(query)
        return (
            node if node and (not node_types or node.node_type in node_types) else None
        )

    def find_receptacle(self, query):
        node = self.resolve_node(query)
        return node if node and node.properties.get("receptacle", False) else None


class AI2ThorSkillExecutor:
    """Executes a skill plan against AI2-THOR, refreshing the scene graph after each step."""

    def __init__(
        self,
        controller_manager: AI2ThorControllerManager,
        graph_builder: AI2ThorSceneGraphBuilder,
        scene_id: str,
    ):
        self.cm = controller_manager
        self.builder = graph_builder
        self.scene_id = scene_id
        self.current_graph: HomeSceneGraph | None = None
        self.resolver: GraphResolver | None = None
        self.object_bindings: dict[str, str] = {}
        self.discard_permissions = {}
        self.approved_plan_sha256: str | None = None
        self.on_step = None
        self.stop_requested = None

    def execute_plan(
        self,
        final_plan: dict,
        goal_conditions: list[dict] | None = None,
        skill_library: dict | None = None,
        safety_rules: list | None = None,
    ) -> AI2ThorExecutionReport:
        self.object_bindings = {}
        task_id = final_plan.get("task_id", "unknown")
        task_graph = final_plan.get("task_graph", {})
        steps = task_graph.get("steps", [])

        # Build initial graph
        self.current_graph = self.builder.build(self.scene_id)
        self.resolver = _BoundGraphResolver(self.current_graph)

        # Validate against this freshly observed graph before any actuator call.
        from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
        from homeplan_agent.schemas.task_graph import TaskGraph

        from homeplan_agent.runtime.goal_checker import requested_conditions
        requested = requested_conditions(final_plan.get("task_type", ""), final_plan.get("affordance_report") or {})
        required = list(goal_conditions or [])
        required.extend(goal for goal in requested if goal not in required)
        invariants = [goal for goal in required if goal["predicate"] in {"keep_in_place", "keep_off"}]
        validation = PDDLPlanValidator().validate_task_graph(
            TaskGraph.model_validate(task_graph),
            self.current_graph,
            skill_library=skill_library,
            safety_rules=safety_rules,
            goal_conditions=required or goal_conditions,
        )
        if not validation["success"]:
            error = validation["errors"][0]
            return AI2ThorExecutionReport(
                task_id=task_id,
                scene_id=self.scene_id,
                status="HALT_FOR_HUMAN"
                if validation["status"] == "HALT_FOR_HUMAN"
                else "FAILED",
                total_steps=len(steps),
                executed_steps=0,
                failed_step_id=error.get("step_id"),
                failure_reason=error["message"],
                validation_report=validation,
                execution_audit=reconcile_execution(task_graph, self.approved_plan_sha256, [], [], {},
                                                    validation_passed=False),
                step_results=[
                    AI2ThorStepResult(
                        step_id=error.get("step_id") or "pddl-preflight",
                        skill="validate_plan",
                        error_type="pddl_validation_failed",
                        error_message=error["message"],
                    )
                ],
            )

        # Execute exactly the object bindings checked by the PDDL engine.
        task_graph = validation["bound_task_graph"]
        if self.approved_plan_sha256 is not None:
            from homeplan_agent.runtime.plan_confirmation import plan_fingerprint

            observed = plan_fingerprint(task_graph)
            validation["execution_approval"] = {
                "approved_sha256": self.approved_plan_sha256, "observed_sha256": observed,
                "matches": observed == self.approved_plan_sha256,
            }
            if observed != self.approved_plan_sha256:
                message = "执行前场景复核改变了计划绑定，需重新确认。"
                return AI2ThorExecutionReport(
                    task_id=task_id, scene_id=self.scene_id, status="HALT_FOR_HUMAN",
                    total_steps=len(steps), executed_steps=0, failure_reason=message,
                    failed_step_id="approval-preflight",
                    execution_audit=reconcile_execution(task_graph, self.approved_plan_sha256, [], [], {}),
                    validation_report=validation, step_results=[AI2ThorStepResult(
                        step_id="approval-preflight", skill="validate_plan",
                        status="HALT_FOR_HUMAN", error_type="execution_approval_mismatch",
                        error_message=message,
                    )],
                )
        steps = task_graph["steps"]
        final_plan = {**final_plan, "task_graph": task_graph}

        step_results: list[AI2ThorStepResult] = []
        dispatches = []
        failed_step_id: str | None = None
        failure_reason: str | None = None

        scene_refresh_failed = False
        cancelled = False
        verified_boundaries = 0
        breach = None
        for index, step_dict in enumerate(steps, 1):
            if self.stop_requested and self.stop_requested():
                cancelled = True
                failure_reason = "用户已停止任务，后续动作未执行。"
                break
            if self.on_step is not None:
                self.on_step(index, len(steps), step_dict["skill"])
            step_dict = {
                **step_dict,
                "args": self._runtime_references(step_dict.get("args", {})),
            }
            graph_before = graph_summary(self.current_graph)
            # Bound IDs must survive scene refreshes without fuzzy re-resolution.
            dispatches.append({"step_id": step_dict["step_id"], "skill": step_dict["skill"],
                               "args": dict(step_dict["args"]), "object_bindings": dict(self.object_bindings)})
            result = self.execute_step(step_dict)

            # Refresh graph after step
            try:
                self.current_graph = self.builder.refresh_after_action(self.scene_id)
                self.resolver = _BoundGraphResolver(self.current_graph)
            except Exception as exc:
                scene_refresh_failed = True
                result.success = False
                result.status = "HALT_FOR_HUMAN" if invariants else "FAILED"
                result.error_type = "scene_refresh_failed"
                result.error_message = (
                    f"Cannot verify physical state after action: {exc}"
                )

            if invariants and not scene_refresh_failed:
                observed = GraphGoalChecker(self.current_graph).check_goal_conditions(invariants)
                if observed["task_success"]:
                    verified_boundaries += 1
                else:
                    breach = {"after_step": result.step_id, "conditions": observed["unsatisfied_goals"]}
                    details = "、".join(
                        f"{g['object_id']}（{'保持原位' if g['predicate'] == 'keep_in_place' else '保持关闭'}）"
                        for g in breach["conditions"]
                    )
                    result.success = False
                    result.status = "HALT_FOR_HUMAN"
                    result.error_type = "trajectory_constraint_violated"
                    result.error_message = f"执行后观察到全程约束未满足：{details}。已暂停后续动作。"
            result.graph_before_summary = graph_before
            result.graph_after_summary = graph_summary(self.current_graph)
            if (result.step_id != step_dict["step_id"] or native_action_mismatches(
                    step_dict["skill"], step_dict["args"], result.low_level_actions)):
                result.success = False
                result.status = "HALT_FOR_HUMAN"
                result.error_type = "execution_audit_mismatch"
                result.error_message = "执行回执与获准派发的动作记录不一致。"

            step_results.append(result)

            if not result.success:
                failed_step_id = result.step_id
                failure_reason = result.error_message or "Unknown error"
                break

        # Infer goal conditions if not provided
        if goal_conditions is None:
            checker = GraphGoalChecker(self.current_graph, self.resolver)
            goal_conditions = checker.infer_goal_conditions(final_plan)
            for requested_goal in requested:
                # Count the independently grounded goal once when the plan implies it too.
                goal_conditions = [g for g in goal_conditions if not (
                    g["predicate"] == requested_goal["predicate"]
                    and g.get("object", g.get("object_id")) == requested_goal.get("object_id")
                    and g.get("target") == requested_goal.get("target")
                )]
                goal_conditions.append(requested_goal)

        else:
            goal_conditions = required

        # Check goals
        goal_checker = GraphGoalChecker(self.current_graph, self.resolver)
        goal_conditions = [self._runtime_references(goal) for goal in goal_conditions]
        goal_report = (
            {"task_success": False, "reason": "Fresh scene metadata unavailable."}
            if scene_refresh_failed
            else goal_checker.check_goal_conditions(goal_conditions)
        )

        if invariants:
            goal_report["trajectory"] = {
                "conditions": invariants, "verified_skill_boundaries": verified_boundaries,
                "breach": breach, "observation_failed": scene_refresh_failed,
            }
            if breach:
                goal_report["task_success"] = False

        all_success = all(r.success for r in step_results)
        status = "SUCCESS" if all_success else step_results[-1].status
        if cancelled or (not all_success and self.stop_requested and self.stop_requested()):
            all_success = False
            status = "HALT_FOR_HUMAN"
            failure_reason = "用户已停止任务，后续动作未执行。"

        audit = reconcile_execution(
            task_graph, self.approved_plan_sha256, dispatches, step_results, goal_report,
            goal_conditions=goal_conditions,
            final_observation=None if scene_refresh_failed else graph_summary(self.current_graph),
        )
        if not audit["dispatch_consistent"]:
            status, all_success = "HALT_FOR_HUMAN", False
            failure_reason = "执行回执与获准派发的动作记录不一致。"

        return AI2ThorExecutionReport(
            task_id=task_id,
            simulator="ai2thor",
            scene_id=self.scene_id,
            status=status,
            success=all_success,
            goal_success=goal_report.get("task_success", False),
            goal_condition_success=goal_report.get("goal_condition_success", 0.0),
            total_steps=len(steps),
            executed_steps=len(step_results),
            failed_step_id=failed_step_id,
            failure_reason=failure_reason,
            step_results=step_results,
            goal_check_report=goal_report,
            validation_report=validation,
            object_bindings=dict(self.object_bindings),
            execution_audit=audit,
        )

    def _runtime_references(self, values: dict) -> dict:
        return {
            key: self.object_bindings.get(value, value)
            if key in {"object", "object_id", "target", "heat_source"}
            and isinstance(value, str)
            else value
            for key, value in values.items()
        }

    def execute_step(self, step: dict) -> AI2ThorStepResult:
        skill = step.get("skill", "")
        args = step.get("args", {})
        step_id = step.get("step_id", "")

        handler = getattr(self, f"_exec_{skill}", None)
        if handler is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill=skill,
                args=args,
                success=False,
                status="FAILED",
                error_type="unknown_skill",
                error_message=f"Unknown skill: {skill}",
            )

        try:
            return handler(step_id, args)
        except Exception as e:
            return AI2ThorStepResult(
                step_id=step_id,
                skill=skill,
                args=args,
                success=False,
                status="FAILED",
                error_type="execution_exception",
                error_message=str(e),
            )

    # ---- Skill implementations ----

    def _exec_navigate(self, step_id: str, args: dict) -> AI2ThorStepResult:
        target = args.get("target", "")
        node = self.resolver.resolve_node(target) if target else None
        if node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="navigate",
                args=args,
                error_type="target_not_found",
                error_message=f"Navigate target {target!r} is not in the current scene.",
            )
        return self._navigate_with_poses(step_id, args, node.node_id)

    def _navigate_with_poses(
        self,
        step_id: str,
        args: dict,
        obj_id: str,
        fallback_error: str | None = None,
        poses: list | None = None,
    ) -> AI2ThorStepResult:
        """Walk a reachable-grid route; failures never fall back to teleporting."""
        from homeplan_agent.simulators.grid_navigator import GridNavigator

        outcome = GridNavigator(self.cm).navigate(obj_id, poses)
        return AI2ThorStepResult(
            step_id=step_id,
            skill="navigate",
            args=args,
            success=outcome.success,
            status="SUCCESS" if outcome.success else "FAILED",
            error_type=None if outcome.success else "navigate_failed",
            error_message=outcome.error_message,
            low_level_actions=outcome.actions,
        )

    def _exec_scan_area(self, step_id: str, args: dict) -> AI2ThorStepResult:
        low_actions = []
        all_ok = True
        for _ in range(4):
            try:
                event = self.cm.step(action="RotateRight")
                ok = event.metadata.get("lastActionSuccess", True)
                low_actions.append(
                    AI2ThorLowLevelAction(
                        action="RotateRight",
                        args={},
                        success=ok,
                    )
                )
                if not ok:
                    all_ok = False
            except Exception as e:
                low_actions.append(
                    AI2ThorLowLevelAction(
                        action="RotateRight",
                        args={},
                        success=False,
                        error_message=str(e),
                    )
                )
                all_ok = False

        return AI2ThorStepResult(
            step_id=step_id,
            skill="scan_area",
            args=args,
            success=all_ok,
            status="SUCCESS" if all_ok else "FAILED",
            low_level_actions=low_actions,
            error_type=None if all_ok else "rotate_failed",
            error_message=None if all_ok else "One or more RotateRight actions failed",
        )

    def _exec_detect_object(self, step_id: str, args: dict) -> AI2ThorStepResult:
        target = args.get("object_id", args.get("target", ""))
        node = self.resolver.resolve_node(target)
        if node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="detect_object",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_found",
                error_message=f"Object '{target}' not in scene graph",
            )
        visible = node.properties.get("visible", False)
        if not visible:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="detect_object",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_visible",
                error_message=f"Object '{node.name}' exists but is not visible",
            )
        return AI2ThorStepResult(
            step_id=step_id,
            skill="detect_object",
            args=args,
            success=True,
            status="SUCCESS",
        )

    def _exec_inspect_object(self, step_id: str, args: dict) -> AI2ThorStepResult:
        obj_id = args.get("object_id", "")
        attribute = args.get("attribute", "")
        node = self.resolver.resolve_node(obj_id)
        if node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="inspect_object",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_found",
                error_message=f"Object '{obj_id}' not found",
            )
        attr_map = {
            "contains_liquid": "contains_liquid",
            "opened": "opened",
            "toggled": "toggled",
            "dirty": "dirty",
            "broken": "broken",
            "visible": "visible",
            "reachable": "reachable",
        }
        prop_key = attr_map.get(attribute, attribute)
        value = node.properties.get(prop_key, "not_available")
        # Record inspection in the scene graph and return the value
        self.current_graph.update_node_property(obj_id, f"inspected_{prop_key}", value)
        return AI2ThorStepResult(
            step_id=step_id,
            skill="inspect_object",
            args=args,
            success=True,
            status="SUCCESS",
            low_level_actions=[
                AI2ThorLowLevelAction(
                    action="InspectProperty",
                    args={"objectId": obj_id, "attribute": attribute},
                    success=True,
                )
            ],
        )

    def _exec_approach(self, step_id: str, args: dict) -> AI2ThorStepResult:
        obj_id = args.get("object_id", "")
        node = self.resolver.resolve_node(obj_id)
        if node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="approach",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_found",
                error_message=f"Object '{obj_id}' not found",
            )
        # In AI2-THOR, approach ≈ navigate to object
        return self._exec_navigate(step_id, {"target": obj_id})

    def _exec_grasp(self, step_id: str, args: dict) -> AI2ThorStepResult:
        obj_id = args.get("object_id", "")
        node = self.resolver.resolve_node(obj_id)
        if node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="grasp",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_found",
                error_message=f"Grasp target '{obj_id}' not found",
            )

        # Check if already holding
        robot = self.current_graph.get_robot_node()
        if robot and robot.properties.get("holding"):
            return AI2ThorStepResult(
                step_id=step_id,
                skill="grasp",
                args=args,
                success=False,
                status="FAILED",
                error_type="robot_hand_not_empty",
                error_message=f"Robot is already holding {robot.properties['holding']}",
            )

        if not node.properties.get("pickupable", False):
            return AI2ThorStepResult(
                step_id=step_id,
                skill="grasp",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_pickupable",
                error_message=f"Object '{node.name}' is not pickupable",
            )

        if not node.properties.get("visible", False):
            return AI2ThorStepResult(
                step_id=step_id,
                skill="grasp",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_visible",
                error_message=f"Object '{node.name}' is not visible",
            )

        try:
            event = self.cm.step(
                action="PickupObject",
                objectId=node.node_id,
                forceAction=False,
            )
            success = event.metadata.get("lastActionSuccess", False)
            error_msg = event.metadata.get("errorMessage", "") if not success else None
        except Exception as e:
            success = False
            error_msg = str(e)

        low = AI2ThorLowLevelAction(
            action="PickupObject",
            args={"objectId": node.node_id},
            success=success,
            error_message=error_msg,
        )

        if not success:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="grasp",
                args=args,
                success=False,
                status="FAILED",
                error_type="ai2thor_action_failed",
                error_message=error_msg or "PickupObject failed",
                low_level_actions=[low],
            )

        return AI2ThorStepResult(
            step_id=step_id,
            skill="grasp",
            args=args,
            success=True,
            status="SUCCESS",
            low_level_actions=[low],
        )

    def _exec_place(self, step_id: str, args: dict) -> AI2ThorStepResult:
        target = args.get("target", "")
        target_node = self.resolver.find_receptacle(target)
        if target_node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="place",
                args=args,
                error_type="target_not_receptacle",
                error_message=f"Place target {target!r} is missing or is not a receptacle.",
            )

        # Opening a door changes interactable poses and free cells. Re-plan the
        # local walk using the latest simulator state rather than repositioning.
        navigation = self._navigate_with_poses(
            step_id, {"target": target}, target_node.node_id
        )
        low_level_actions = list(navigation.low_level_actions)
        if not navigation.success:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="place",
                args=args,
                error_type="navigate_failed",
                error_message=navigation.error_message,
                low_level_actions=low_level_actions,
            )

        # Preserve the existing normal-placement then force-placement policy,
        # and retain both attempts in the report rather than hiding a failure.
        last_error = ""
        for force in (False, True):
            command = {
                "objectId": target_node.node_id,
                "forceAction": force,
                "placeStationary": True,
            }
            try:
                event = self.cm.step(action="PutObject", **command)
                success = bool(event.metadata.get("lastActionSuccess", False))
                last_error = event.metadata.get("errorMessage", "")
            except Exception as exc:
                success, last_error = False, str(exc)
            low_level_actions.append(
                AI2ThorLowLevelAction(
                    action="PutObject",
                    args=command,
                    success=success,
                    error_message=None if success else last_error,
                )
            )
            if success:
                return AI2ThorStepResult(
                    step_id=step_id,
                    skill="place",
                    args=args,
                    success=True,
                    status="SUCCESS",
                    low_level_actions=low_level_actions,
                )
        return AI2ThorStepResult(
            step_id=step_id,
            skill="place",
            args=args,
            error_type="ai2thor_action_failed",
            error_message=last_error or "PutObject failed",
            low_level_actions=low_level_actions,
        )

    def _change_object_state(self, step_id, args, skill, action, capability, expected, **params):
        identity = args.get("object_id")
        def observe(metadata):
            return next((o for o in metadata["objects"] if o["objectId"] == identity), {})
        before = observe(self.cm.get_metadata())
        actions = []
        error = None
        if not before.get(capability) or before.get("isBroken"):
            error = f"{identity}: missing {capability} or object is broken"
        elif not all(before.get(k) == v for k, v in expected.items()):
            if action == "EmptyLiquidFromObject" and (
                    not before.get("fillLiquid") or self.discard_permissions.get(step_id) != (identity, before["fillLiquid"])):
                return AI2ThorStepResult(step_id=step_id, skill=skill, args=args, status="HALT_FOR_HUMAN",
                                         error_type="discard_not_authorized", error_message="当前液体与获准倒出的内容不一致，已保留原液。")
            if action == "FillObjectWithLiquid" and before.get("isFilledWithLiquid") is not False:
                error = "The container must be empty before filling with water."
            else:
                kwargs = dict(objectId=identity, forceAction=False, **params)
                event = self.cm.step(action=action, **kwargs)
                after = observe(event.metadata)
                ok = bool(event.metadata["lastActionSuccess"])
                actions.append(AI2ThorLowLevelAction(action=action, args=kwargs, success=ok,
                               error_message=event.metadata.get("errorMessage") or None))
                if not ok or not all(after.get(k) == v for k, v in expected.items()):
                    error = event.metadata.get("errorMessage") or f"{action}: expected state was not observed"
        return AI2ThorStepResult(step_id=step_id, skill=skill, args=args, success=error is None,
                                 status="FAILED" if error else "SUCCESS", low_level_actions=actions,
                                 error_message=error, error_type="ai2thor_action_failed" if error else None)

    def _exec_clean_object(self, step_id, args):
        return self._change_object_state(step_id, args, "clean_object", "CleanObject",
                                         "dirtyable", {"isDirty": False})

    def _exec_empty_liquid(self, step_id, args):
        return self._change_object_state(step_id, args, "empty_liquid", "EmptyLiquidFromObject",
                                         "canFillWithLiquid", {"isFilledWithLiquid": False})

    def _exec_fill_with_water(self, step_id, args):
        return self._change_object_state(step_id, args, "fill_with_water", "FillObjectWithLiquid",
                                         "canFillWithLiquid", {"isFilledWithLiquid": True, "fillLiquid": "water"},
                                         fillLiquid="water")

    def _exec_open(self, step_id: str, args: dict) -> AI2ThorStepResult:
        obj_id = args.get("object_id", "")
        node = self.resolver.resolve_node(obj_id)
        if node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="open",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_found",
                error_message=f"Object '{obj_id}' not found",
            )
        try:
            event = self.cm.step(
                action="OpenObject", objectId=node.node_id, openness=1.0
            )
            success = event.metadata.get("lastActionSuccess", False)
            error_msg = event.metadata.get("errorMessage", "") if not success else None
        except Exception as e:
            success = False
            error_msg = str(e)

        low = AI2ThorLowLevelAction(
            action="OpenObject",
            args={"objectId": node.node_id},
            success=success,
            error_message=error_msg,
        )
        return AI2ThorStepResult(
            step_id=step_id,
            skill="open",
            args=args,
            success=success,
            status="SUCCESS" if success else "FAILED",
            low_level_actions=[low],
            error_type=None if success else "ai2thor_action_failed",
            error_message=error_msg,
        )

    def _exec_close(self, step_id: str, args: dict) -> AI2ThorStepResult:
        obj_id = args.get("object_id", "")
        node = self.resolver.resolve_node(obj_id)
        if node is None:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="close",
                args=args,
                success=False,
                status="FAILED",
                error_type="object_not_found",
                error_message=f"Object '{obj_id}' not found",
            )
        try:
            event = self.cm.step(action="CloseObject", objectId=node.node_id)
            success = event.metadata.get("lastActionSuccess", False)
            error_msg = event.metadata.get("errorMessage", "") if not success else None
        except Exception as e:
            success = False
            error_msg = str(e)

        low = AI2ThorLowLevelAction(
            action="CloseObject",
            args={"objectId": node.node_id},
            success=success,
            error_message=error_msg,
        )
        return AI2ThorStepResult(
            step_id=step_id,
            skill="close",
            args=args,
            success=success,
            status="SUCCESS" if success else "FAILED",
            low_level_actions=[low],
            error_type=None if success else "ai2thor_action_failed",
            error_message=error_msg,
        )

    def _exec_ask_human(self, step_id: str, args: dict) -> AI2ThorStepResult:
        return AI2ThorStepResult(
            step_id=step_id,
            skill="ask_human",
            args=args,
            success=False,
            status="HALT_FOR_HUMAN",
            error_type="human_confirmation_required",
            error_message="Plan requires human confirmation.",
        )

    def _exec_wait(self, step_id: str, args: dict) -> AI2ThorStepResult:
        return AI2ThorStepResult(
            step_id=step_id, skill="wait", args=args, success=True, status="SUCCESS"
        )

    def _exec_tidy(self, step_id: str, args: dict) -> AI2ThorStepResult:
        target = args.get("target", "")
        if not target:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="tidy",
                args=args,
                success=False,
                status="FAILED",
                error_type="missing_target",
                error_message="No target specified for tidy",
            )
        # Tidy: navigate to the target area and scan
        nav_result = self._exec_navigate(f"{step_id}_nav", {"target": target})
        if not nav_result.success:
            return AI2ThorStepResult(
                step_id=step_id,
                skill="tidy",
                args=args,
                success=False,
                status="FAILED",
                error_type="navigate_failed",
                error_message=f"Cannot navigate to tidy target '{target}': {nav_result.error_message}",
                low_level_actions=nav_result.low_level_actions,
            )
        scan_result = self._exec_scan_area(f"{step_id}_scan", {})
        return AI2ThorStepResult(
            step_id=step_id,
            skill="tidy",
            args=args,
            success=scan_result.success,
            status="SUCCESS" if scan_result.success else "FAILED",
            low_level_actions=nav_result.low_level_actions
            + scan_result.low_level_actions,
            error_type=scan_result.error_type,
            error_message=scan_result.error_message,
        )

    def _exec_crack_egg(self, step_id: str, args: dict) -> AI2ThorStepResult:
        from homeplan_agent.simulators.object_identity import resolve_cracked_egg

        original = args["object_id"]
        target = args["target"]
        current = next(
            (o for o in self.cm.get_metadata()["objects"] if o["objectId"] == original),
            None,
        )
        if (
            current is None
            or current["objectType"] != "Egg"
            or target not in (current.get("parentReceptacles") or [])
        ):
            return AI2ThorStepResult(
                step_id=step_id,
                skill="crack_egg",
                args=args,
                error_type="precondition_failed",
                error_message="Observed raw egg is not in the bound pan.",
            )
        event = self.cm.step(action="BreakObject", objectId=original, forceAction=True)
        success = bool(event.metadata.get("lastActionSuccess"))
        low = AI2ThorLowLevelAction(
            action="BreakObject",
            args={"objectId": original, "forceAction": True},
            success=success,
            error_message=event.metadata.get("errorMessage") or None,
        )
        error = event.metadata.get("errorMessage")
        if success:
            try:
                replacement = resolve_cracked_egg(original, event.metadata["objects"])
                self.object_bindings[original] = replacement
                obj = next(
                    o for o in event.metadata["objects"] if o["objectId"] == replacement
                )
                if target not in (obj.get("parentReceptacles") or []):
                    raise ValueError("Native cracked egg left the selected pan.")
            except ValueError as exc:
                success, error = False, str(exc)
        return AI2ThorStepResult(
            step_id=step_id,
            skill="crack_egg",
            args=args,
            success=success,
            status="SUCCESS" if success else "FAILED",
            low_level_actions=[low],
            error_type=None if success else "native_transformation_failed",
            error_message=error or None,
        )

    def _toggle_cooking_knob(
        self, step_id: str, args: dict, enabled: bool
    ) -> AI2ThorStepResult:
        action = "ToggleObjectOn" if enabled else "ToggleObjectOff"
        event = self.cm.step(
            action=action, objectId=args["object_id"], forceAction=True
        )
        success = bool(event.metadata.get("lastActionSuccess"))
        error = event.metadata.get("errorMessage") or None
        return AI2ThorStepResult(
            step_id=step_id,
            skill="toggle_on" if enabled else "toggle_off",
            args=args,
            success=success,
            status="SUCCESS" if success else "FAILED",
            low_level_actions=[
                AI2ThorLowLevelAction(
                    action=action,
                    args={"objectId": args["object_id"], "forceAction": True},
                    success=success,
                    error_message=error,
                )
            ],
            error_type=None if success else "ai2thor_action_failed",
            error_message=error,
        )

    def _exec_toggle_on(self, step_id: str, args: dict) -> AI2ThorStepResult:
        return self._toggle_cooking_knob(step_id, args, True)

    def _exec_toggle_off(self, step_id: str, args: dict) -> AI2ThorStepResult:
        return self._toggle_cooking_knob(step_id, args, False)

    def _exec_wait_until_cooked(self, step_id: str, args: dict) -> AI2ThorStepResult:
        actions = []
        limit = max(1, min(120, int(args.get("max_passes", 60))))
        for attempt in range(limit + 1):
            objects = self.cm.get_metadata()["objects"]
            obj = next((o for o in objects if o["objectId"] == args["object_id"]), None)
            if obj is None:
                break
            if obj.get("isCooked") is True:
                return AI2ThorStepResult(
                    step_id=step_id,
                    skill="wait_until_cooked",
                    args=args,
                    success=True,
                    status="SUCCESS",
                    low_level_actions=actions,
                )
            if attempt == limit:
                break
            event = self.cm.step(action="Pass")
            ok = bool(event.metadata.get("lastActionSuccess"))
            actions.append(
                AI2ThorLowLevelAction(
                    action="Pass",
                    success=ok,
                    error_message=event.metadata.get("errorMessage") or None,
                )
            )
            if not ok:
                break
        return AI2ThorStepResult(
            step_id=step_id,
            skill="wait_until_cooked",
            args=args,
            error_type="cooking_not_observed",
            error_message="Native isCooked never became true; no CookObject setter was used.",
            low_level_actions=actions,
        )
