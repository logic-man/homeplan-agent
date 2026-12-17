from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.llm_agent_outputs import SafetyVerifierOutput


class LLMSafetyVerifierAgent(BaseLLMAgent):
    """LLM-driven safety verifier that validates task plans against rules."""

    def run(
        self,
        task_graph,
        scene: HomeScene,
        skill_library: dict | None = None,
        safety_rules: list | None = None,
        affordance_report: dict | None = None,
        **kwargs,
    ) -> AgentMessage:
        self.agent_id = "llm_safety_verifier_agent"

        try:
            task_graph_context = json.dumps(task_graph.model_dump(), ensure_ascii=False, indent=2)
            graph = kwargs.get("scene_graph")
            if graph is None:
                scene_context = self._build_scene_context(scene)
            else:
                scene_context = json.dumps([{"id": n.node_id, "name": n.name, "category": n.properties.get("category"),
                                             "opened": n.properties.get("opened"), "toggled": n.properties.get("toggled")}
                                            for n in graph.nodes], ensure_ascii=False)
            safety_context = json.dumps(
                [r.model_dump() if hasattr(r, "model_dump") else r for r in (safety_rules or [])],
                ensure_ascii=False, indent=2,
            )
            skills_context = json.dumps(
                {k: v.model_dump() if hasattr(v, "model_dump") else v for k, v in (skill_library or {}).items()},
                ensure_ascii=False, indent=2,
            )

            system_prompt = load_prompt("safety_verifier")
            user_prompt = (
                f"## 原始意图（检查请求的终态）\n{kwargs.get('user_command', '')}\n"
                f"## 任务计划\n{task_graph_context}\n\n"
                f"## 场景信息\n{scene_context}\n\n"
                f"## 安全规则\n{safety_context}\n\n"
                f"## 技能库\n{skills_context}"
            )

            user_prompt = f"[agent=safety_verifier]\n{user_prompt}"
            output = self._request_output(SafetyVerifierOutput, system_prompt, user_prompt)

            return AgentMessage(
                agent_id=self.agent_id,
                status=output.status,
                confidence=output.confidence,
                current_context=output.reasoning,
                errors=[e.model_dump() for e in output.errors],
                warnings=output.warnings,
                output_payload={
                    "success": output.success,
                    "unsafe_outcome": output.unsafe_outcome,
                    "status": output.status,
                    "errors": [e.model_dump() for e in output.errors],
                    "warnings": output.warnings,
                },
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc

    def _build_scene_context(self, scene: HomeScene) -> str:
        objects = scene.get_all_objects()
        lines = [f"Home: {scene.home_id}, Robot holding: {scene.robot.holding}"]
        lines.append("Dynamic entities:")
        for de in scene.dynamic_entities:
            lines.append(f"  - {json.dumps(de, ensure_ascii=False)}")
        lines.append("Objects:")
        for obj in objects:
            lines.append(f"  - {obj.object_id}: {obj.name} (category={obj.category}, "
                          f"location={obj.location}, visible={obj.visible}, "
                          f"reachable={obj.reachable}, graspable={obj.graspable})")
        return "\n".join(lines)
