"""EmbodiedExecutor — encapsulates AI2-THOR execution and recovery loop.

Extracted from main.py to decouple execution/re-planning logic from the CLI layer.
The CLI layer (main.py) now only wires dependencies and calls run_with_recovery().
"""

from __future__ import annotations

import sys
from typing import Any, Callable

from homeplan_agent.runtime.error_classifier import ErrorClassifier
from homeplan_agent.runtime.goal_checker import requested_conditions
from homeplan_agent.runtime.human_dialogue import ask_human, recover_planning
from homeplan_agent.runtime.plan_confirmation import (
    can_reuse_navigation_approval, confirm_liquid_disposals, confirm_plan, plan_fingerprint,
)
from homeplan_agent.runtime.recovery_options import scene_recovery_options
from homeplan_agent.runtime.task_checkpoint import checkpoint_context, create_checkpoint


class EmbodiedExecutor:
    """Executes a plan in AI2-THOR with a closed-loop recovery mechanism.

    Responsibilities:
    - Build scene graph before execution / re-execution
    - Execute the plan step-by-step via AI2ThorSkillExecutor
    - On failure: classify error, optionally ask human, then replan
    - Loop up to max_replan times
    - Return final result and execution report

    The orchestrator is injected via a replan_callback so this class stays
    decoupled from any specific orchestrator implementation.
    """

    def __init__(
        self,
        ai2thor_controller: Any,
        scene_id: str = "FloorPlan1",
        max_replan: int = 2,
        replan_callback: Callable | None = None,
        memory_updater: Any | None = None,
        home_id: str = "",
        human_dialogue=None,
        require_plan_confirmation: bool = False,
        replan_review: str = "changed",
    ):
        if require_plan_confirmation and human_dialogue is None:
            raise ValueError("Plan confirmation requires a human dialogue transport")
        self._human_dialogue = human_dialogue
        self._require_plan_confirmation = require_plan_confirmation
        self.replan_review = replan_review
        self._controller = ai2thor_controller
        self._scene_id = scene_id
        self._max_replan = max_replan
        self._error_classifier = ErrorClassifier()
        # replan_callback(dict result, dict replan_context, str scene_path, str skills_path, str safety_path) -> dict
        self._replan_callback = replan_callback
        # 记忆更新器: 动作结束/主动复查时更新场景物体状态, 任务结束回写经验
        self._memory_updater = memory_updater
        # 家庭标识: 记忆场景桶统一键 (规划阶段与执行阶段场景图可能用不同 scene_id)
        self._home_id = home_id

    @property
    def memory_scene_key(self) -> str:
        """场景记忆桶键: 优先 home_id (与规划阶段一致), 否则用 AI2-THOR scene_id。"""
        return self._home_id or self._scene_id

    def run_with_recovery(
        self,
        plan_result: dict,
        scene_path: str = "",
        skills_path: str = "",
        safety_path: str = "",
        scene_graph_output: str = "",
        ai2thor_report_output: str = "",
        user_command: str = "",
        resume_checkpoint: dict | None = None,
    ) -> tuple[dict, Any]:
        """Execute a plan in AI2-THOR with automatic recovery on failure.

        Args:
            plan_result: The plan result dict from the orchestrator (must have status=SUCCESS)
            scene_path/skills_path/safety_path: Paths for replanning context
            scene_graph_output: Where to save the scene graph JSON
            ai2thor_report_output: Where to save the execution report JSON
            user_command: Original user command (for replanning context)

        Returns:
            (final_result, ai2thor_report)
            final_result may be updated by re-planning
        """
        result = dict(plan_result)
        ai2thor_report = None
        executor = None
        last_ec = None
        feedback_records = []
        approvals = []
        previous_steps = None
        navigation_approval = None
        execution_audits = []
        completed_steps = []
        task_feedback = []
        checkpoint_plan, checkpoint_steps, checkpoint_failure = None, [], {}
        checkpoint_feedback_count = 0
        resume_summary = None

        def replan(current, context):
            def call(replan_context):
                return self._replan_callback(current, replan_context, scene_path, skills_path, safety_path)

            candidate = call(context)
            return recover_planning(self._human_dialogue, candidate, lambda feedback: call({
                **context, "human_feedback": "\n".join(filter(None, (context.get("human_feedback"), feedback))),
            }))

        try:
            from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder
            from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor
            from homeplan_agent.runtime.io_utils import save_json

            from homeplan_agent.runtime.io_utils import load_json
            from homeplan_agent.schemas.skill_schema import SkillSpec
            from homeplan_agent.schemas.safety_rule import SafetyRule
            from homeplan_agent.schemas.task_graph import TaskGraph
            from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
            skill_library = None
            safety_rules = None
            if skills_path:
                skill_library = {s.skill: s for s in (SkillSpec.model_validate(raw) for raw in load_json(skills_path))}
            if safety_path:
                safety_rules = [SafetyRule.model_validate(raw) for raw in load_json(safety_path)]

            builder = AI2ThorSceneGraphBuilder(self._controller)
            validator = PDDLPlanValidator()

            def validate_suffix(plan, goal_conditions, live_graph):
                return validator.validate_task_graph(
                    TaskGraph.model_validate(plan), live_graph, skill_library=skill_library,
                    safety_rules=safety_rules, goal_conditions=goal_conditions,
                )

            if self._memory_updater is not None:
                self._memory_updater.set_context(scene_id=self.memory_scene_key)

            if resume_checkpoint is not None:
                if not self._require_plan_confirmation:
                    raise ValueError("继续检查点需要交互式执行确认。")
                current_graph = builder.build(self._scene_id)
                context = checkpoint_context(resume_checkpoint, current_graph)
                completed_steps = context["successful_steps"]
                task_feedback = list(context["task_feedback"])
                previous_steps = context["remaining_steps"]
                constraints = requested_conditions(result.get("task_type", "unknown"), result.get("affordance_report") or {})
                if constraints != resume_checkpoint["constraints"]:
                    raise ValueError("检查点的任务约束与计划内容不一致。")
                validation = {}
                if previous_steps and not context["unverified_steps"] and not resume_checkpoint.get("pending_feedback"):
                    validation = validate_suffix({**result["task_graph"], "steps": previous_steps},
                                                 constraints, current_graph)
                resume_summary = {
                    "verified_steps": len(completed_steps), "unverified_steps": len(context["unverified_steps"]),
                    "used_validated_suffix": bool(validation.get("success")), "requires_new_approval": True,
                    "historical_approvals": context["historical_approvals"],
                }
                if validation.get("success"):
                    result = {**result, "task_graph": validation["bound_task_graph"],
                              "validation_report": {"success": True, "rule_validation": validation},
                              "is_replan": True}
                else:
                    if self._replan_callback is None:
                        raise ValueError("当前任务没有可用的重规划入口。")
                    result = replan(result, context)
                    if result.get("status") != "SUCCESS":
                        return {**result, "task_checkpoint": resume_checkpoint, "resume_summary": resume_summary}, None

            for replan_attempt in range(self._max_replan + 1):
                # Build / refresh scene graph
                graph = builder.build(self._scene_id)
                if replan_attempt == 0 and scene_graph_output:
                    graph.to_json_file(str(scene_graph_output))
                    print(f"[EmbodiedExecutor] Initial scene graph saved "
                          f"({len(graph.nodes)} nodes, {len(graph.edges)} edges)")
                # 场景记忆: 初始场景图构建时登记稳定ID/关系表 (统一用 home_id 作桶键)
                if self._memory_updater is not None:
                    self._memory_updater.update_scene_from_graph(
                        graph, source="scene_graph_build",
                        scene_key=self.memory_scene_key,
                    )

                approved_plan_sha256 = None
                if self._require_plan_confirmation:
                    decision = "stop"
                    for review_round in range(3):
                        validation = result.get("validation_report") or {}
                        pddl = validation.get("rule_validation") or {}
                        bound_plan = pddl.get("bound_task_graph")
                        if pddl.get("success") and bound_plan:
                            result = {**result, "task_graph": bound_plan}
                        if hasattr(self._human_dialogue, "plan"):
                            self._human_dialogue.plan(result)
                        reused = bool(pddl.get("success") and bound_plan and navigation_approval is not None
                                      and can_reuse_navigation_approval(navigation_approval, result, previous_steps))
                        if reused:
                            decision, detail = "execute", plan_fingerprint(result["task_graph"])
                        else:
                            decision, detail = confirm_plan(
                                self._human_dialogue, result, graph,
                                is_replan=bool(resume_checkpoint or replan_attempt or review_round),
                                previous_steps=previous_steps,
                            )
                        navigation_approval = None
                        if decision == "execute":
                            approved_plan_sha256 = detail
                            approval = {"task_id": result.get("task_id"), "plan_sha256": detail,
                                        "mode": "reused_navigation" if reused else "human_confirmed"}
                            if reused:
                                approval["previous_plan_sha256"] = approvals[-1]["plan_sha256"]
                                if hasattr(self._human_dialogue, "emit"):
                                    self._human_dialogue.emit("approval_reused", approval=approval)
                            approvals.append(approval)
                            break
                        if decision != "revise" or self._replan_callback is None or review_round == 2:
                            break
                        context = {
                            "original_command": result.get("user_command") or user_command,
                            "previous_plan": result.get("task_graph", {}),
                            "error_message": "用户在执行确认时要求调整剩余计划。",
                            "human_feedback": detail,
                            "user_revision": True,
                            "executed_step_count": ai2thor_report.executed_steps if ai2thor_report else 0,
                            "successful_steps": completed_steps,
                        }
                        task_feedback.append(detail)
                        previous_steps = (result.get("task_graph") or {}).get("steps", [])
                        result = replan(result, context)
                        if result.get("status") != "SUCCESS":
                            decision = "replan_failed"
                            break
                        graph = builder.build(self._scene_id)
                    if decision == "replan_failed":
                        break
                    if decision != "execute":
                        message = ("已停止，未执行这版计划。" if decision == "stop"
                                   else "修改后的计划未获确认，已暂停执行。")
                        result = {**result, "status": "HALT_FOR_HUMAN",
                                  "halt_reason": "execution_plan_not_confirmed"}
                        if not result.get("human_request"):
                            result["human_request"] = {"question": message, "options": []}
                        break

                permissions, refusal = confirm_liquid_disposals(
                    self._human_dialogue, (result.get("task_graph") or {}).get("steps", []), builder.build(self._scene_id),
                    (result.get("affordance_report") or {}).get("disposal_conditions", ()))
                if refusal:
                    result = {**result, "status": "HALT_FOR_HUMAN", "halt_reason": "discard_not_authorized",
                              "human_request": {"question": refusal, "options": []}}
                    break

                # Execute plan
                executor = AI2ThorSkillExecutor(self._controller, builder, self._scene_id)
                executor.discard_permissions = permissions
                executor.approved_plan_sha256 = approved_plan_sha256
                if hasattr(self._human_dialogue, "plan"):
                    self._human_dialogue.plan(result)
                    executor.on_step = lambda index, total, skill: self._human_dialogue.emit(
                        "step", index=index, total=total, skill=skill
                    )
                from contextlib import nullcontext
                scope = getattr(self._human_dialogue, "execution_scope", nullcontext)
                with scope() as stop_requested:
                    executor.stop_requested = stop_requested
                    ai2thor_report = executor.execute_plan(
                        result, skill_library=skill_library, safety_rules=safety_rules)

                failed_step = self._extract_failed_step(ai2thor_report)
                succeeded = [step for step in ai2thor_report.step_results if step.success]
                completed_steps.extend({"step_id": step.step_id, "skill": step.skill, "args": step.args}
                                       for step in succeeded)
                old_steps = (result.get("task_graph") or {}).get("steps", [])
                prefix_verified = [step.step_id for step in succeeded] == [
                    step.get("step_id") for step in old_steps[:len(succeeded)]
                ]
                previous_steps = old_steps[len(succeeded):] if prefix_verified else old_steps
                checkpoint_plan, checkpoint_steps = result, previous_steps
                checkpoint_feedback_count = len(task_feedback)
                checkpoint_failure = {**failed_step, "error_message": ai2thor_report.failure_reason}
                if ai2thor_report.execution_audit:
                    execution_audits.append(ai2thor_report.execution_audit)

                print(f"[EmbodiedExecutor] status={ai2thor_report.status} "
                      f"success={ai2thor_report.success} "
                      f"goal_success={ai2thor_report.goal_success} "
                      f"steps={ai2thor_report.executed_steps}/{ai2thor_report.total_steps}")
                if approved_plan_sha256:
                    approvals[-1]["execution"] = {
                        "status": ai2thor_report.status,
                        "executed_steps": ai2thor_report.executed_steps,
                        "preflight": (ai2thor_report.validation_report or {}).get("execution_approval"),
                    }

                # 场景记忆: 动作结束后刷新 (executor.current_graph 已按步刷新到最终状态);
                # 若计划中包含 inspect/scan 类步骤则标记为主动复查
                if self._memory_updater is not None and executor.current_graph is not None:
                    source = (
                        "active_recheck"
                        if self._memory_updater.contains_recheck_steps(ai2thor_report)
                        else "action_end"
                    )
                    self._memory_updater.update_scene_from_graph(
                        executor.current_graph, source=source,
                        scene_key=self.memory_scene_key,
                    )

                if ai2thor_report.success and ai2thor_report.goal_success:
                    print("[EmbodiedExecutor] Task completed successfully!")
                    break

                if ai2thor_report.failed_step_id:
                    print(f"[EmbodiedExecutor] failed_step={ai2thor_report.failed_step_id} "
                          f"reason={ai2thor_report.failure_reason}")

                if ai2thor_report.status == "HALT_FOR_HUMAN":
                    validation = ai2thor_report.validation_report or {}
                    if (failed_step.get("error_type") == "execution_approval_mismatch"
                            and replan_attempt < self._max_replan and validation.get("bound_task_graph")):
                        previous_steps = result["task_graph"]["steps"]
                        result = {**result, "task_graph": validation["bound_task_graph"],
                                  "validation_report": {**(result.get("validation_report") or {}),
                                                        "rule_validation": validation}}
                        continue
                    break

                if replan_attempt >= self._max_replan:
                    print(f"[EmbodiedExecutor] Max replan attempts ({self._max_replan}) reached.")
                    break

                # ---- Recovery ----
                ec = self._error_classifier.classify(
                    failure_reason=ai2thor_report.failure_reason or "",
                    error_type=failed_step.get("error_type"),
                    failed_skill=failed_step.get("skill", ""),
                )
                last_ec = ec
                print(f"[EmbodiedExecutor] Error classified: severity={ec.severity} "
                      f"recovery={ec.recovery_strategy} auto_recoverable={ec.auto_recoverable}")

                # Get human feedback if needed
                human_feedback = ""
                selected_option = None
                if ec.severity == "needs_human":
                    if self._human_dialogue is not None:
                        live_graph = builder.build(self._scene_id)
                        options = scene_recovery_options(
                            result, live_graph, previous_steps, lambda plan, goals: validate_suffix(plan, goals, live_graph),
                        ) if prefix_verified and ai2thor_report.execution_audit.get("dispatch_consistent") else {}
                        choices = {key: option["label"] for key, option in options.items()}
                        choices.update(replan="保留任务目标，从当前状态重新规划",
                                       pause="暂停并保存进度", stop="停止本次任务")
                        finished = "、".join(step["skill"] for step in completed_steps[-4:]) or "无"
                        robot = live_graph.get_robot_node()
                        holding = robot.properties.get("holding") if robot else None
                        answer = ask_human(
                            self._human_dialogue,
                            "执行遇到阻塞。你希望智能体怎么继续？",
                            choices,
                            detail=f"已完成 {sum(step.success for step in ai2thor_report.step_results)}"
                                   f"/{ai2thor_report.total_steps} 步。"
                                   f"最近完成：{finished}。"
                                   f"{f'当前拿着 {holding}。' if holding else ''}"
                                   f"阻塞步骤：{failed_step['skill'] or '未识别'}。"
                                   f"{ai2thor_report.failure_reason or ''}",
                            interaction_type="recovery",
                            validated_choices=list(options),
                        )
                        if answer.kind == "cancel" or (answer.kind == "choice" and answer.value == "stop"):
                            result = {**result, "status": "HALT_FOR_HUMAN",
                                      "halt_reason": "human_cancelled_recovery"}
                            break
                        if answer.kind == "choice" and answer.value == "pause":
                            result = {**result, "status": "HALT_FOR_HUMAN", "halt_reason": "recovery_paused",
                                      "human_request": {"question": "已暂停。可以从检查点继续。", "options": []}}
                            break
                        if answer.kind == "choice":
                            selected_option = options.get(answer.value)
                            human_feedback = choices[answer.value]
                        else:
                            human_feedback = answer.value
                    elif sys.stdin.isatty():
                        human_feedback = _ask_human_recovery_cli(
                            failed_step, ec, ai2thor_report
                        )
                        if not human_feedback:
                            result.update(status="HALT_FOR_HUMAN", halt_reason="human_cancelled_recovery")
                            print("[EmbodiedExecutor] Human cancelled recovery.")
                            break
                    else:
                        result.update(status="HALT_FOR_HUMAN", halt_reason="human_recovery_required")
                        print("[EmbodiedExecutor] Human needed for recovery but non-interactive mode.")
                        break
                # 收集人类反馈, 任务结束后写入记忆 (并尝试抽取为用户偏好)
                if human_feedback:
                    task_feedback.append(human_feedback)
                    feedback_records.append({
                        "type": "correction",
                        "scope": "task",
                        "description": human_feedback,
                        "affected_plan": " -> ".join(result.get("final_skill_sequence", [])),
                    })

                # Re-plan
                print(f"[EmbodiedExecutor] Re-planning (attempt {replan_attempt + 1})...")
                replan_context = {
                    "original_command": result.get("user_command") or user_command,
                    "previous_plan": result.get("task_graph", {}),
                    "failed_step_id": failed_step.get("step_id", ""),
                    "failed_skill": failed_step.get("skill", ""),
                    "error_type": failed_step.get("error_type", ""),
                    "error_message": ai2thor_report.failure_reason or "",
                    "error_classification": ec.model_dump(),
                    "human_feedback": "\n".join(task_feedback),
                    "successful_steps": list(completed_steps),
                    "executed_step_count": ai2thor_report.executed_steps,
                }

                if selected_option is not None:
                    new_result = {**selected_option["result"], "recovery_choice": answer.value}
                elif self._replan_callback is None:
                    print("[EmbodiedExecutor] No replan callback configured — stopping.")
                    break
                else:
                    new_result = replan(result, replan_context)

                if new_result.get("status") == "SUCCESS":
                    if (approved_plan_sha256 and self.replan_review == "changed"
                            and ec.auto_recoverable and failed_step.get("error_type") == "navigate_failed"
                            and failed_step.get("skill") in {"navigate", "approach"}
                            and prefix_verified and not human_feedback and not new_result.get("planning_recovery")):
                        navigation_approval = result
                    result = new_result
                    print(f"[EmbodiedExecutor] Re-plan succeeded: "
                          f"{' -> '.join(result.get('final_skill_sequence', []))}")
                else:
                    print(f"[EmbodiedExecutor] Re-plan failed: {new_result.get('halt_reason')}")
                    result = new_result
                    break

            # Save final scene graph
            if executor is not None and executor.current_graph:
                if scene_graph_output:
                    executor.current_graph.to_json_file(str(scene_graph_output))
                    if ai2thor_report:
                        ai2thor_report.final_scene_graph_path = str(scene_graph_output)
                    print(f"[EmbodiedExecutor] Final scene graph saved to {scene_graph_output}")

            # Save AI2-THOR report
            if ai2thor_report and ai2thor_report_output:
                save_json({**ai2thor_report.model_dump(), "execution_attempts": execution_audits},
                          str(ai2thor_report_output))
                print(f"[EmbodiedExecutor] saved AI2-THOR report to {ai2thor_report_output}")

            if ai2thor_report:
                if result["status"] == "SUCCESS" and not (ai2thor_report.success and ai2thor_report.goal_success):
                    result["status"] = "HALT_FOR_HUMAN" if ai2thor_report.status == "HALT_FOR_HUMAN" else "FAILED"
                    result["halt_reason"] = ai2thor_report.failure_reason or "execution_goal_not_reached"
                result["ai2thor_execution"] = {
                    "enabled": True,
                    "success": ai2thor_report.success,
                    "goal_success": ai2thor_report.goal_success,
                    "goal_check": ai2thor_report.goal_check_report,
                    "audit_consistent": ai2thor_report.execution_audit.get("consistent"),
                    "holding": executor.current_graph.get_robot_node().properties.get("holding") if executor and executor.current_graph and executor.current_graph.get_robot_node() else None,
                }

            if (result.get("status") != "SUCCESS" and checkpoint_plan is not None and executor.current_graph
                    and self._require_plan_confirmation and result.get("halt_reason") not in {
                        "human_cancelled_recovery", "execution_plan_not_confirmed", "discard_not_authorized",
                        "unsafe_outcome", "high_risk_or_unsafe", "high_risk_not_approved",
                    } and checkpoint_failure.get("error_type") != "execution_audit_mismatch"
                    and not getattr(self._human_dialogue, "session_stop_requested", False)):
                result["task_checkpoint"] = create_checkpoint(
                    checkpoint_plan, executor.current_graph, completed_steps, checkpoint_steps,
                    [*((resume_checkpoint or {}).get("historical_approvals") or []), *approvals],
                    checkpoint_failure, task_feedback,
                    pending_feedback=len(task_feedback) != checkpoint_feedback_count,
                )

            # ---- 记忆回写: 执行结果/失败经验(带分类)/人类反馈(→偏好抽取) ----
            if self._memory_updater is not None and ai2thor_report is not None:
                embodied_success = bool(
                    ai2thor_report.success and ai2thor_report.goal_success
                )
                memory_result = dict(result)
                memory_result["status"] = "SUCCESS" if embodied_success else "FAILED"
                # 原始计划已在规划阶段记录; 仅重规划产生的新计划需要补记
                record_plan = bool(result.get("is_replan")) and embodied_success
                error_classifications = None
                if not embodied_success and last_ec is not None:
                    error_classifications = [last_ec.model_dump()]
                try:
                    mem_summary = self._memory_updater.update_after_task(
                        final_result=memory_result,
                        execution_report=ai2thor_report,
                        error_classifications=error_classifications,
                        human_feedback=feedback_records or None,
                        record_plan=record_plan,
                    )
                    print(f"[EmbodiedExecutor] Memory updated after embodied task: {mem_summary}")
                except Exception as e:
                    print(f"[EmbodiedExecutor] Memory update failed: {e}")

        except Exception as e:
            result.update(status="FAILED", halt_reason=f"ai2thor_execution_error: {e}")
            print(f"[EmbodiedExecutor] ERROR: {e}")
            import traceback
            traceback.print_exc()

        if self._require_plan_confirmation:
            result["execution_approvals"] = approvals
            result["replan_review"] = self.replan_review
        if resume_summary:
            result["resume_summary"] = resume_summary
        return result, ai2thor_report

    @staticmethod
    def _extract_failed_step(ai2thor_report: Any) -> dict:
        """Extract failed step info from an AI2ThorExecutionReport."""
        failed_step_results = ai2thor_report.step_results or []
        for sr in failed_step_results:
            if sr.step_id == ai2thor_report.failed_step_id or not sr.success:
                return {
                    "step_id": sr.step_id,
                    "skill": sr.skill,
                    "args": sr.args,
                    "error_type": sr.error_type,
                    "error_message": sr.error_message or "",
                }
        return {
            "step_id": ai2thor_report.failed_step_id,
            "skill": "",
            "error_type": "ai2thor_action_failed",
            "error_message": ai2thor_report.failure_reason,
        }


def _ask_human_recovery_cli(
    failed_step: dict,
    error_classification,  # ErrorClassification
    ai2thor_report,  # AI2ThorExecutionReport
) -> str:
    """Ask the human how to recover from an AI2-THOR execution failure via CLI.

    Returns the human's feedback string, or empty string if cancelled.
    """
    step_id = failed_step.get("step_id", "")
    skill = failed_step.get("skill", "")
    error_msg = failed_step.get("error_message", "")
    severity = error_classification.severity
    recovery = error_classification.recovery_strategy
    recovery_actions = error_classification.recovery_actions

    print()
    print("=" * 60)
    print("[需要人类决策] 步骤执行失败")
    print(f"  失败步骤: {step_id} ({skill})")
    print(f"  错误信息: {error_msg}")
    print(f"  严重程度: {severity}")
    print(f"  推荐策略: {recovery}")
    print(f"  已执行: {ai2thor_report.executed_steps}/{ai2thor_report.total_steps} 步")
    print()
    print("  可选操作:")
    actions = list(recovery_actions) if recovery_actions else []
    for i, action in enumerate(actions, 1):
        print(f"    {i}. {action}")
    print("    0. 取消任务")
    print("    C. 自定义描述（用中文描述你想如何处理）")
    print("=" * 60)

    try:
        choice = input("  请输入选项编号或自定义描述: ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""

    if not choice:
        return ""
    if choice == "0":
        return ""
    if choice.upper() == "C":
        try:
            custom = input("  请描述如何处理: ").strip()
        except (EOFError, KeyboardInterrupt):
            return ""
        return custom

    try:
        idx = int(choice) - 1
        if 0 <= idx < len(actions):
            return f"执行推荐操作: {actions[idx]}"
    except ValueError:
        pass

    return choice
