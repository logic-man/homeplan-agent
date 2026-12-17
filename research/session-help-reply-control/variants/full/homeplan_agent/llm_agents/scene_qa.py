"""LLM-driven Scene QA agent — answers questions about the scene without planning actions."""

from __future__ import annotations

from pydantic import BaseModel, Field
import json


class SceneAnswer(BaseModel):
    answer: str = Field(min_length=1)
    confidence: float = Field(default=0.8, ge=0, le=1)


from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.schemas.agent_protocol import AgentMessage


def _objects(graph):
    if graph is None:
        return []
    return [node for node in graph.nodes if node.node_type in {"object", "receptacle", "furniture"}]


class LLMSceneQAAgent(BaseLLMAgent):
    """LLM agent that answers natural language questions about the scene.

    This is a read-only agent — it does not produce plans or actions.
    It queries the scene graph and responds in natural language.
    """

    def run(
        self,
        user_command: str = "",
        scene_graph = None,
        grounding_context: dict | None = None,
        **kwargs,
    ) -> AgentMessage:
        self.agent_id = "llm_scene_qa_agent"

        # Build scene context for QA
        scene_context = self._build_scene_qa_context(scene_graph, grounding_context)

        try:
            system_prompt = self._qa_system_prompt()
            user_prompt = (
                f"[agent=scene_qa]\n"
                f"## 用户问题\n{user_command}\n\n"
                f"## 场景信息\n{scene_context}"
            )

            result = self._request_output(SceneAnswer, system_prompt, user_prompt).model_dump()
            answer = result.get("answer")

            if not isinstance(answer, str) or not answer.strip():
                raise ValueError("API 返回空的场景回答")

            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=result.get("confidence", 0.8),
                current_context=answer,
                output_payload={
                    "answer": answer,
                    "task_type": "scene_qa",
                    "requires_planning": False,
                    "needs_execution": False,
                },
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc

    def _qa_system_prompt(self) -> str:
        return (
            "你是一个家庭场景问答助手。用户会问关于当前场景的问题，"
            "询问现状时以当前场景为准。回顾过往对话时，以带轮次的历史记录为依据，区分用户要求、用户修正、机器人回答和已验证结果。证据不足时如实说明。\n\n"
            "输出纯JSON格式（不含markdown代码块标记）：\n"
            '{"answer": "用户要求的简短回答", "confidence": 0.9}\n\n'
            "只给编号等格式要求仅限 answer 字段。允许根据用户提供的候选作口头选择。当用户改成询问现场状态时，直接给出该物体的观测值；不要复述问句。\n"
            "原则：\n"
            "1. 回答简洁清晰，用中文\n"
            "2. 引用具体的物体名称和位置\n"
            "3. 如果场景中没有相关信息，诚实地说不知道\n"
            "4. 不要虚构不存在的物体"
        )

    @staticmethod
    def _build_scene_qa_context(
        scene_graph,
        grounding_context: dict | None,
    ) -> str:
        """Build a readable scene overview for QA purposes."""
        lines = []

        if scene_graph is not None:
            lines.append(f"场景ID: {scene_graph.scene_id}")
            objects = _objects(scene_graph)
            lines.append(f"物体总数: {len(objects)}")
            lines.append("")

            # Categorize objects
            pickupable = []
            receptacles = []
            openable = []
            other = []

            for node in objects:
                props = node.properties
                info = f"  - {node.name} (ID: {node.node_id}, 类别: {props.get('category', '未知')})"
                for capability, field, label in (("openable", "opened", "打开"), ("toggleable", "toggled", "启动"),
                                                 ("can_fill_with_liquid", "contains_liquid", "装有液体"),
                                                 ("dirtyable", "dirty", "脏污"), ("pickupable", "held", "手持")):
                    if props.get(capability):
                        state = props.get(field)
                        info += f"，{label}状态=" + ({True: "是", False: "否"}.get(state, "未知"))
                if props.get("contains_liquid") is True and props.get("fill_liquid"):
                    info += f"，液体种类={props['fill_liquid']}"
                if props.get("parent_receptacles"):
                    info += "，所在容器=" + "、".join(props["parent_receptacles"])
                if "visible" in props:
                    info += f"，当前视野可见={props['visible']}"
                if props.get("pickupable"):
                    pickupable.append(info)
                elif props.get("receptacle"):
                    receptacles.append(info)
                elif props.get("openable"):
                    openable.append(info)
                else:
                    other.append(info)

            if pickupable:
                lines.append(f"可抓取物体 ({len(pickupable)} 个):")
                lines.extend(pickupable)
            if receptacles:
                lines.append(f"\n可放置表面/容器 ({len(receptacles)} 个):")
                lines.extend(receptacles)
            if openable:
                lines.append(f"\n可打开物体 ({len(openable)} 个):")
                lines.extend(openable)
            if other:
                lines.append(f"\n其他物体 ({len(other)} 个):")
                lines.extend(other)

            # Spatial edges
            if scene_graph.edges:
                lines.append(f"\n空间关系 ({len(scene_graph.edges)} 条):")
                for edge in scene_graph.edges:
                    src = scene_graph.get_node(edge.source)
                    tgt = scene_graph.get_node(edge.target)
                    if src and tgt:
                        lines.append(f"  {src.name} --{edge.relation}--> {tgt.name}")

        if grounding_context:
            lines.append(f"\n接地上下文: {json.dumps(grounding_context, ensure_ascii=False, indent=2)}")

        return "\n".join(lines)
