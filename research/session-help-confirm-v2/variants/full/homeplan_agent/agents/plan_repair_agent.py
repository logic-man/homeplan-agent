from __future__ import annotations

import copy
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.task_graph import TaskGraph, TaskStep


class PlanRepairAgent:
    """Repairs a TaskGraph based on validation report recommendations."""

    def __init__(self):
        self.agent_id = "plan_repair_agent"

    def run(self, task_graph: TaskGraph, validation_report: dict) -> AgentMessage:
        errors = validation_report.get("errors", [])
        if not errors:
            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=1.0,
                current_context="无需修复。",
            )

        repaired_graph = copy.deepcopy(task_graph)
        repaired = False

        for error in errors:
            fix = error.get("recommended_fix")
            if fix is None:
                continue
            op = fix.get("operation")

            if op == "insert_before":
                repaired = self._insert_before(repaired_graph, fix) or repaired
            elif op == "add_arg":
                repaired = self._add_arg(repaired_graph, fix) or repaired

        if not repaired:
            return AgentMessage(
                agent_id=self.agent_id,
                status="HALT_FOR_HUMAN",
                confidence=0.0,
                current_context="无法自动修复计划。",
                human_request={
                    "question": "系统无法自动修复计划中的问题，请人工检查。",
                    "options": [],
                    "reason": "修复规则不支持当前错误类型。",
                },
            )

        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.7,
            current_context="计划已修复。",
            output_payload={"task_graph": repaired_graph.model_dump()},
        )

    def _insert_before(self, tg: TaskGraph, fix: dict) -> bool:
        before_step_id = fix.get("before_step_id")
        new_skill = fix.get("skill")
        new_args = fix.get("args", {})

        if not before_step_id or not new_skill:
            return False

        insert_idx = None
        for i, step in enumerate(tg.steps):
            if step.step_id == before_step_id:
                insert_idx = i
                break

        if insert_idx is None:
            # Try matching by skill name
            before_skill = fix.get("before_skill")
            if before_skill:
                for i, step in enumerate(tg.steps):
                    if step.skill == before_skill:
                        insert_idx = i
                        break

        if insert_idx is None:
            return False

        # Generate new step_id
        new_id = f"step_{insert_idx + 1:02d}_fix"
        # Renumber to avoid collisions
        existing_ids = {s.step_id for s in tg.steps}
        counter = 1
        while new_id in existing_ids:
            new_id = f"step_{insert_idx + 1:02d}_fix_{counter}"
            counter += 1

        new_step = TaskStep(
            step_id=new_id,
            skill=new_skill,
            args=new_args,
            preconditions=[f"navigated_to_{new_args.get('object_id', 'unknown')}"],
            expected_result=f"检查 {new_args.get('object_id', '物体')} 的 {new_args.get('attribute', '状态')}",
            risk_level="low",
        )

        tg.steps.insert(insert_idx, new_step)
        return True

    def _add_arg(self, tg: TaskGraph, fix: dict) -> bool:
        step_id = fix.get("step_id")
        arg_name = fix.get("arg")
        arg_value = fix.get("value", "unknown")

        if not step_id or not arg_name:
            return False

        for step in tg.steps:
            if step.step_id == step_id:
                step.args[arg_name] = arg_value
                return True

        return False
