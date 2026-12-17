from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.llm_agent_outputs import PlannerOutput
from homeplan_agent.schemas.task_graph import TaskStep, TaskGraph


class LLMPlannerAgent(BaseLLMAgent):
    """LLM-driven planner that generates structured task graphs."""

    def run(
        self,
        user_command: str,
        task_type: str,
        risk_level: str,
        skill_library: dict | None = None,
        affordance_report: dict | None = None,
        grounding_context: str | None = None,
        planning_mode: str = "initial",
        replan_context: dict | None = None,
        **kwargs,
    ) -> AgentMessage:
        self.agent_id = "llm_planner_agent"

        try:
            skills_context = json.dumps(
                {k: v.model_dump() if hasattr(v, "model_dump") else v for k, v in (skill_library or {}).items()},
                ensure_ascii=False, indent=2,
            )
            affordance_context = json.dumps({k: v for k, v in (affordance_report or {}).items() if k != "grounding_selection"}, ensure_ascii=False, indent=2)

            # Build grounding section if provided
            grounding_section = ""
            if grounding_context is not None:
                grounding_section = (
                    f"## 场景接地上下文 (Grounding Context)\n"
                    f"**重要：你只能使用以下接地候选物体中列出的 object_id。不得编造不存在的物体ID。**\n\n"
                    f"{grounding_context}\n\n"
                )

            # Build re-planning section if in replanning mode
            replan_section = ""
            if planning_mode == "replanning" and replan_context:
                prev_plan = replan_context.get("previous_plan", {})
                err_cls = replan_context.get("error_classification", {})
                replan_section = (
                    f"\n## 重规划上下文 (Re-planning Context)\n"
                    f"**planning_mode=replanning** — 之前的计划执行失败，请根据以下信息生成修复后的计划。\n\n"
                    f"### 失败的计划\n```json\n{json.dumps(prev_plan, ensure_ascii=False, indent=2)}\n```\n\n"
                    f"### 失败步骤\n"
                    f"- 步骤ID: {replan_context.get('failed_step_id', '')}\n"
                    f"- 失败技能: {replan_context.get('failed_skill', '')}\n"
                    f"- 错误信息: {replan_context.get('error_message', '')}\n"
                    f"- 已成功执行步骤数: {replan_context.get('executed_step_count', 0)}\n\n"
                    f"### 当前物理状态（最新观测优先于旧计划）\n{json.dumps(replan_context.get('observed_state', {}), ensure_ascii=False)}\n"
                    f"物体已在手中时，直接从运送、放置等剩余动作开始；已有的开门状态无需重复建立。\n"
                    f"### 错误分类\n```json\n{json.dumps(err_cls, ensure_ascii=False, indent=2)}\n```\n\n"
                    f"### 人类反馈\n{replan_context.get('human_feedback', '（无人类反馈，请根据错误分类自行决定修复策略）')}\n"
                )

            system_prompt = load_prompt("planner")
            if (affordance_report or {}).get("confirmed_bindings"):
                system_prompt += "\n宿主已实际询问用户，confirmed_bindings 是用户的回答。关于这些相同对象的确认已经完成，只输出确认之后的步骤。"
            user_prompt = (
                f"## 用户指令\n{user_command}\n\n"
                f"## 任务类型\n{task_type}\n\n"
                f"## 风险等级\n{risk_level}\n\n"
                f"## 规划模式\n{planning_mode}\n\n"
                f"{grounding_section}"
                f"{replan_section}"
                f"## 可供性分析\n{affordance_context}\n\n"
                f"## 技能库\n{skills_context}"
            )

            user_prompt = f"[agent=planner]\n{user_prompt}"
            output = self._request_output(PlannerOutput, system_prompt, user_prompt)

            confirmed = (affordance_report or {}).get("confirmed_bindings") or {}
            if confirmed and any(step.skill == "ask_human" for step in output.steps):
                # The motion planner starts after the recorded dialogue. Never strip an unreviewed question from a plan.
                remaining = {key: value for key, value in (skill_library or {}).items() if key != "ask_human"}
                suffix = {
                    "original_request": user_command,
                    "human_answer_already_received": confirmed,
                    "source": (affordance_report.get("source_object") or {}).get("object_id"),
                    "target": (affordance_report.get("target_object") or {}).get("object_id"),
                    "required_outcomes": affordance_report.get("requested_conditions"),
                    "remaining_skill_signatures": {k: getattr(v, "required_args", []) for k, v in remaining.items()},
                    "observed_state": (replan_context or {}).get("observed_state"),
                    "grounding_context": grounding_context,
                }
                output = self._request_output(PlannerOutput,
                    "你负责规划已完成对话后的机械动作。人工答复已经生效。保持原要求和风险限制；若确有新的未决问题，返回空 steps 并在 reasoning 说明。"
                    "只使用剩余技能；从现在开始，不重演用户已完成的选物或审批对话。",
                    "[agent=planner]\n" + json.dumps(suffix, ensure_ascii=False))
                if not output.steps or any(step.skill == "ask_human" for step in output.steps):
                    return AgentMessage(agent_id=self.agent_id, status="HALT_FOR_HUMAN", current_context=output.reasoning,
                                        human_request={"question": output.reasoning, "options": []})
            # Convert LLMTaskStep to TaskStep
            steps = [
                TaskStep(
                    step_id=s.step_id,
                    skill=s.skill,
                    args=s.args,
                    preconditions=s.preconditions,
                    expected_result=s.expected_result,
                    risk_level=s.risk_level,
                )
                for s in output.steps
            ]

            tg = TaskGraph(goal=output.goal, task_type=output.task_type, steps=steps)

            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=output.confidence,
                current_context=output.reasoning,
                task_type=output.task_type,
                risk_level=risk_level,
                output_payload={"task_graph": tg.model_dump()},
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc
