from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.llm_agent_outputs import PlanRepairOutput


class LLMPlanRepairAgent(BaseLLMAgent):
    """LLM-driven plan repair that fixes validation errors in task plans."""

    def run(
        self,
        task_graph,
        validation_report: dict | None = None,
        **kwargs,
    ) -> AgentMessage:
        self.agent_id = "llm_plan_repair_agent"

        try:
            task_graph_context = json.dumps(task_graph.model_dump(), ensure_ascii=False, indent=2)
            errors = validation_report.get("errors", []) if validation_report else []
            valid_ids = validation_report.get("valid_object_ids", []) if validation_report else []
            validation_errors = json.dumps(errors, ensure_ascii=False, indent=2)
            valid_ids_text = "\n".join(f"  - {oid}" for oid in valid_ids) if valid_ids else "(保持原有物体ID不变)"

            system_prompt = load_prompt("plan_repair")
            user_prompt = (
                f"## 用户要求、已完成的澄清与预期终态\n{json.dumps((validation_report or {}).get('task_context', {}), ensure_ascii=False)}\n"
                f"## 此次运行实际可用的技能与前置条件\n{json.dumps((validation_report or {}).get('available_skills', {}), ensure_ascii=False)}\n"
                f"## 当前任务计划\n{task_graph_context}\n\n"
                f"## 验证错误\n{validation_errors}\n\n"
                f"## 有效物体ID列表（修复时只能使用以下ID，不得编造）\n{valid_ids_text}"
            )

            user_prompt = f"[agent=plan_repair]\n{user_prompt}"
            output = self._request_output(PlanRepairOutput, system_prompt, user_prompt)

            if output.success and output.repaired_steps:
                # Build repaired task graph
                from homeplan_agent.schemas.task_graph import TaskGraph, TaskStep
                repaired_steps = [
                    TaskStep(
                        step_id=s.step_id,
                        skill=s.skill,
                        args=s.args,
                        preconditions=s.preconditions,
                        expected_result=s.expected_result,
                        risk_level=s.risk_level,
                    )
                    for s in output.repaired_steps
                ]
                new_graph = TaskGraph(
                    goal=task_graph.goal,
                    task_type=task_graph.task_type,
                    steps=repaired_steps,
                )
                return AgentMessage(
                    agent_id=self.agent_id,
                    status="SUCCESS",
                    confidence=output.confidence,
                    current_context=output.reasoning,
                    output_payload={"task_graph": new_graph.model_dump()},
                )

            return AgentMessage(
                agent_id=self.agent_id,
                status=output.status if output.status == "HALT_FOR_HUMAN" else "HALT_FOR_HUMAN",
                confidence=output.confidence,
                current_context=output.reasoning,
                human_request={
                    "question": "LLM 无法自动修复计划，请人工检查。",
                    "options": [],
                    "reason": output.reasoning,
                },
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc
