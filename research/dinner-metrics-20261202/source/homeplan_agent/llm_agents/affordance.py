from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.llm_agent_outputs import AffordanceOutput


class LLMAffordanceAgent(BaseLLMAgent):
    """LLM-driven affordance analysis: resolves objects and checks affordances."""

    def run(self, user_command: str, task_type: str, scene: HomeScene, skill_library: dict | None = None, **kwargs) -> AgentMessage:
        self.agent_id = "llm_affordance_agent"

        try:
            system_part = load_prompt("affordance").split("## 用户指令")[0]
            skills = {k: v.model_dump() if hasattr(v, "model_dump") else v for k, v in (skill_library or {}).items()}
            user_prompt = (
                f"[agent=affordance]\n## 用户指令\n{user_command}\n## 任务类型\n{task_type}\n"
                f"## 当前场景\n{scene.model_dump_json()}\n## 当前技能库\n{json.dumps(skills, ensure_ascii=False)}"
            )
            output = self._request_output(AffordanceOutput, system_part, user_prompt)

            payload = self._to_payload(output)
            for role in ("source_object", "target_object"):
                selected = payload.get(role)
                if selected:
                    obj = scene.get_object_by_id(selected["object_id"])
                    if obj is None:
                        raise ValueError("API 选择了场景外的对象或不符合搬运能力的目标")
                    payload[role] = obj.model_dump()
            if task_type == "pick_and_place" and not output.requires_human:
                src, dst = payload.get("source_object"), payload.get("target_object")
                if not src or not dst or not src["graspable"] or not dst["receptacle"] or src["object_id"] == dst["object_id"]:
                    raise ValueError("API 选择了场景外的对象或不符合搬运能力的目标")
            if task_type == "search" and output.source_object:
                payload["search_target"] = payload["source_object"]

            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS" if not output.requires_human else "HALT_FOR_HUMAN",
                confidence=output.confidence,
                current_context=output.reasoning,
                output_payload=payload,
                human_request={
                    "question": output.human_question,
                    "options": [],
                    "reason": output.reasoning,
                } if output.requires_human else None,
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc

    def _to_payload(self, output: AffordanceOutput) -> dict:
        payload: dict = {"success": not output.requires_human}
        if output.source_object:
            payload["source_object"] = output.source_object.model_dump()
        if output.target_object:
            payload["target_object"] = output.target_object.model_dump()
        payload["checks"] = [c.model_dump() for c in output.affordance_checks]
        return payload
