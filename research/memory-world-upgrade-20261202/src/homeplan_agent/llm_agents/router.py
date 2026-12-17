from __future__ import annotations

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.llm_agent_outputs import RouterOutput

class LLMRouterAgent(BaseLLMAgent):
    """LLM-driven router that classifies tasks and assesses risk."""

    def stopped_capability(self, user_command):
        from homeplan_agent.schemas.llm_agent_outputs import CapabilityDiagnosis

        try:
            diagnosis = self._request_output(
                CapabilityDiagnosis,
                "仅提取本轮实际要求、可以用场景属性独立核实的必要能力。忽略被撤销、否定、只询问、假设或要求保持不变的动作。"
                "如果操作明确要求某项能力（如装液要求 can_fill_with_liquid），逐字复制用户给出的源物体名称或 ID。"
                "不要用目的地代替源物体。不能确定时 probe=null。",
                user_command,
            )
        except Exception as exc:
            print(f"[LLM Router] Optional capability diagnosis unavailable: {type(exc).__name__}")
            return None
        return diagnosis.probe.model_dump() if diagnosis.probe else None

    def preference_turn(self, user_command):
        from homeplan_agent.schemas.llm_agent_outputs import PreferenceTurnIntent

        try:
            return self._request_output(
                PreferenceTurnIntent,
                "只读本轮原话，区分用户想管理记忆还是做家务。list=查看，revoke=撤销，"
                "remember=明确保存普通且安全的家务偏好，apply=明确要求依据过去的习惯做事。"
                "standalone 仅在完全没有当场物理操作时为 true。混合指令仍需物理规划。"
                "回顾谈话、临时口头编号或询问上次答案都返回 none。只有明确要求跨任务沿用才是 remember。危险习惯、跳过许可、含糊或无关请求返回 none。不得从历史推断用户授权。",
                user_command,
            )
        except Exception as exc:
            print(f"[LLM Router] Preference intent unavailable: {type(exc).__name__}")
            return None

    def memory_action(self, user_command: str) -> str:
        from homeplan_agent.schemas.llm_agent_outputs import MemoryManagementIntent
        result = self._request_output(MemoryManagementIntent,
            "只区分两种意图：用户想查看偏好时返回 list。用户想忘记、取消或撤销一条已存偏好，包括先让自己选择要删除哪条时，返回 revoke。"
            "仅讨论以前删除过什么不算撤销。歧义时返回 list。这个判断只用于展示下一步，撤销必须另选具体规则。",
            user_command)
        return result.action

    def run(self, user_command: str, **kwargs) -> AgentMessage:
        self.agent_id = "llm_router_agent"

        try:
            system_prompt = load_prompt("router")
            user_prompt = f"[agent=router]\n{user_command}"
            output = self._request_output(RouterOutput, system_prompt, user_prompt)

            if output.requests_physical_action:
                output.memory_request = "none"
                if output.task_type == "scene_qa":
                    output.task_type = "tidy_up"
            if output.unsafe_outcome:
                output.task_type = "unsafe_task"
                output.risk_level = "high"

            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=output.confidence,
                task_type=output.task_type,
                risk_level=output.risk_level,
                current_context=output.reasoning,
                output_payload=output.model_dump(),
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc
