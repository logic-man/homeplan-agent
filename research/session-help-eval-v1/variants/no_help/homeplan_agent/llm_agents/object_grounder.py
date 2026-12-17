"""LLM-driven Object Grounder agent — selects source/target objects from full scene graph.

Replaces rule-based keyword matching with LLM semantic understanding.
Sends ALL interactive objects from the scene graph to the LLM along with
the user command, and lets the LLM decide which objects to interact with.

When multiple candidates exist, the LLM returns needs_human=True with a
natural-language question that the orchestrator presents to the user via CLI.
"""

from __future__ import annotations

import json

from homeplan_agent.llm_agents.base import BaseLLMAgent, ModelStageError
from homeplan_agent.prompts.loader import load_prompt
from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.llm_agent_outputs import (
    GroundedObject, ObjectGroundingOutput, OrderedGoalDecision,
)
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph


class ConflictingFinalConditions(ValueError):
    def __init__(self, identity, first, second):
        self.identity = identity
        self.predicates = (first, second)
        super().__init__(f"{identity} 的终态冲突：{first} 与 {second}；请区分过程和最终状态。")


class LLMObjectGrounderAgent(BaseLLMAgent):
    """LLM agent that selects source/target objects from the full scene graph.

    Receives ALL interactive objects + user command → returns best source/target.
    Handles ambiguity by flagging needs_human=True with a natural-language question.
    """

    def run(
        self,
        scene_graph: HomeSceneGraph | None = None,
        user_command: str = "",
        task_type: str = "",
        current_request: str | None = None,
        **kwargs,
    ) -> AgentMessage:
        self.agent_id = "llm_object_grounder"

        if scene_graph is None:
            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=0.0,
                current_context="No scene graph provided.",
                output_payload=ObjectGroundingOutput(
                    reasoning="No scene graph available."
                ).model_dump(),
            )

        try:
            system_prompt = load_prompt("object_grounding")
            scene_catalog = self._build_scene_catalog(scene_graph)
            catalog_json = json.dumps(scene_catalog, ensure_ascii=False, default=str)

            user_prompt = (
                f"[agent=object_grounder]\n"
                f"## 用户指令\n{user_command}\n\n"
                f"## 任务类型\n{task_type}\n\n"
                f"## 场景可交互物体完整列表\n{catalog_json}"
            )
            for attempt in range(2):
                output = self._request_output(ObjectGroundingOutput, system_prompt, user_prompt)
                try:
                    try:
                        self._bind_references(output, scene_graph)
                    except ConflictingFinalConditions as conflict:
                        if not attempt:
                            raise
                        self._resolve_order(output, current_request if current_request is not None else user_command, conflict)
                        self._bind_references(output, scene_graph)
                    predicates = {g.predicate for g in output.requested_conditions}
                    if not output.needs_human and output.selected_source and not output.selected_target and task_type in {"clean", "interact"}:
                        if not predicates:
                            raise ValueError("原地操作缺少可验收的 requested_conditions，请填写指定对象的最终状态。")
                        if "object_at_target" in predicates:
                            raise ValueError("没有选择放置目的地。若用户要求原地操作，请用 keep_in_place 与属性终态；确实要搬运时请绑定目的地。")
                    unary_state = output.selected_source and output.state_only
                    if task_type == "pick_and_place" and not output.needs_human and not unary_state:
                        # A multi-object request may bind each item in its goals rather than select one primary source.
                        placements = [g for g in output.requested_conditions if g.predicate == "object_at_target"]
                        if len(placements) > 1:
                            first = placements[0]
                            for role, identity in (("source", first.object_id), ("target", first.target)):
                                if getattr(output, f"selected_{role}") is None:
                                    node = scene_graph.get_node(identity)
                                    if node:
                                        setattr(output, f"selected_{role}", GroundedObject(object_id=node.node_id, name=node.name, category=node.properties.get("category", "")))
                        source = scene_graph.get_node(output.selected_source.object_id) if output.selected_source else None
                        target = scene_graph.get_node(output.selected_target.object_id) if output.selected_target else None
                        if not (source and target and source != target and source.properties.get("pickupable") and target.properties.get("receptacle")):
                            raise ValueError("搬运任务需要一个可抓取源物体和一个可容纳它的不同目的地；有歧义请澄清，多源任务用 requested_conditions 逐项表达")
                    break
                except ValueError as exc:
                    print(f"[LLM ObjectGrounder] Invalid binding on attempt {attempt + 1}: {exc}")
                    if attempt:
                        if not output.selected_source:
                            question = "请指出要操作的是哪件物品，或描述它现在的位置。"
                        elif "object_at_target" in {g.predicate for g in output.requested_conditions}:
                            question = "这件物品要放到哪个位置？"
                        else:
                            question = "请确认操作结束时，这件物品应处于什么状态，以及哪些物品需要保持原样。"
                        return AgentMessage(agent_id=self.agent_id, status="HALT_FOR_HUMAN", current_context=str(exc),
                                            human_request={"question": question, "options": []})
                    previous = [g.model_dump() for g in output.requested_conditions]
                    user_prompt += (f"\n上次的条件为 {json.dumps(previous, ensure_ascii=False)}。校验问题：{exc}。"
                                    "逐项区分临时动作和终态，保留所有独立的目标及保护要求。"
                                    "一元条件无需 target。返回完整 JSON，引用必须来自目录。")


            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=output.confidence,
                current_context=output.reasoning,
                output_payload=output.model_dump(),
            )
        except Exception as exc:
            raise ModelStageError(self.agent_id, str(exc)) from exc

    @staticmethod
    def _bind_references(output, graph):
        nodes = [node for node in graph.nodes if node.node_type != "robot"]
        by_ref = {f"ref_{i}": n for i, n in enumerate(nodes)}
        def canonical(value):
            node = graph.get_node(value) or by_ref.get(value)
            if node is None:
                matches = [n for n in nodes if n.name == value]
                if not matches:
                    # Some simulator object IDs use a parent type prefix, while the catalog
                    # exposes a more specific category. Preserve the complete instance suffix.
                    category, sep, suffix = value.partition("|")
                    if sep and suffix:
                        matches = [n for n in nodes if n.properties.get("category") == category
                                   and n.node_id.partition("|")[1:] == (sep, suffix)]
                if len(matches) != 1:
                    raise ValueError(value)
                node = matches[0]
            return node.node_id
        for obj in [output.selected_source, output.selected_target, *output.intermediate_objects,
                    *output.alternative_sources, *output.alternative_targets]:
            if obj:
                obj.object_id = canonical(obj.object_id)
                obj.name = graph.get_node(obj.object_id).name
        for condition in output.disposal_conditions:
            if condition.object_id != "$source":
                condition.object_id = canonical(condition.object_id)
            elif not output.selected_source and not output.needs_human:
                raise ValueError("倾倒条件缺少可绑定的源物体")
        for option in output.human_options:
            for key in ("source_object_id", "target_object_id"):
                if value := getattr(option, key):
                    setattr(option, key, canonical(value))
        for goal in output.requested_conditions:
            if goal.predicate == "not_holding":
                goal.object_id = goal.target = ""
                continue
            if goal.predicate != "object_at_target":
                # Unary conditions have no destination. Some models use target for the object slot.
                goal.object_id = goal.object_id or goal.target
                goal.target = ""
            if goal.predicate != "not_holding" and not goal.object_id:
                raise ValueError(f"{goal.predicate} 缺少 object_id")
            if goal.predicate == "object_at_target" and not goal.target:
                raise ValueError("object_at_target 缺少 target")
            for key in ("object_id", "target"):
                value = getattr(goal, key)
                if value in {"$source", "$target"}:
                    if not output.needs_human and getattr(output, "selected_" + value[1:]) is None:
                        raise ValueError(f"{goal.predicate} 引用了未选择的角色 {value}，请使用已绑定的角色或目录中的物体编号。")
                elif value:
                    setattr(goal, key, canonical(value))

        exclusive = {"object_empty_liquid": "液体", "object_filled_water": "液体",
                     "object_opened": "开合", "object_closed": "开合"}
        states = {}
        for goal in output.requested_conditions:
            attribute = exclusive.get(goal.predicate)
            if not attribute:
                continue
            identity = goal.object_id
            if identity in {"$source", "$target"}:
                selection = getattr(output, "selected_" + identity[1:])
                identity = selection.object_id if selection else identity
            previous = states.setdefault((identity, attribute), goal.predicate)
            if previous != goal.predicate:
                raise ConflictingFinalConditions(identity, previous, goal.predicate)

    def _resolve_order(self, output, user_command, conflict):
        # The grounding prompt also contains memory and preference context. Only the current
        # request may supply evidence that one of its stated changes is intermediate.
        current = user_command
        decision = self._request_output(
            OrderedGoalDecision,
            "仅判定同一个物体上两个互斥状态是否被用户明确安排在不同时间。"
            "如果有顺序，选择最终要保持的一个谓词，evidence 逐字摘录包含两个操作及顺序的原话。"
            "有条件分支、先后不清、要求同时成立时 ordered=false。不得猜目的或改动其他目标。",
            json.dumps({"当前指令": current, "对象": conflict.identity, "两个谓词": conflict.predicates},
                       ensure_ascii=False),
        )
        if (not decision.ordered or decision.final_predicate not in conflict.predicates
                or not decision.evidence.strip() or decision.evidence not in current):
            raise conflict
        retained = []
        for goal in output.requested_conditions:
            identity = goal.object_id
            if identity in {"$source", "$target"}:
                bound = getattr(output, "selected_" + identity[1:])
                identity = bound.object_id if bound else identity
            if (identity == conflict.identity and goal.predicate in conflict.predicates
                    and goal.predicate != decision.final_predicate):
                continue
            retained.append(goal)
        output.requested_conditions = retained

    @staticmethod
    def _build_scene_catalog(graph: HomeSceneGraph) -> dict:
        """Build a structured catalog of all interactive objects in the scene.

        Categorizes objects into: pickupable, receptacles, openable, and other.
        Includes spatial context (parent_receptacles, edges) for each object.
        """
        pickupable: list[dict] = []
        receptacles: list[dict] = []
        openable: list[dict] = []
        other: list[dict] = []

        for i, node in enumerate(n for n in graph.nodes if n.node_type != "robot"):

            props = node.properties
            info = {
                "ref": f"ref_{i}",
                "object_id": node.node_id,
                "name": node.name,
                "aliases": node.aliases,
                "category": props.get("category", ""),
                "visible": props.get("visible", True),
                "reachable": props.get("reachable", True),
                "pickupable": props.get("pickupable", False),
                "receptacle": props.get("receptacle", False),
                "openable": props.get("openable", False),
                "is_open": props.get("opened"),
                **{key: props[key] for key in ("can_fill_with_liquid", "fill_liquid", "dirtyable", "dirty")
                   if props.get(key) is not None and (props.get("dirtyable") or props.get("can_fill_with_liquid"))},
                "contains_liquid": props.get("contains_liquid"),
                "breakable": props.get("breakable", False),
            }

            # Add spatial context: what is this object on/inside?
            parent_receptacles = []
            for edge in graph.edges:
                if edge.source == node.node_id and edge.relation in ("on", "inside"):
                    parent_id = edge.target
                elif edge.target == node.node_id and edge.relation == "contains":
                    parent_id = edge.source
                else:
                    continue
                parent = graph.get_node(parent_id)
                if parent:
                    parent_receptacles.append({"parent_id": parent_id, "parent_name": parent.name,
                                               "relation": edge.relation})
            if parent_receptacles:
                info["parent_receptacles"] = parent_receptacles

            # Categorize
            if props.get("pickupable"):
                pickupable.append(info)
            elif props.get("receptacle"):
                receptacles.append(info)
            elif props.get("openable"):
                openable.append(info)
            else:
                other.append(info)

        return {
            "scene_id": graph.scene_id,
            "total_objects": len(pickupable) + len(receptacles) + len(openable) + len(other),
            "pickupable_objects": pickupable,
            "receptacles": receptacles,
            "openable_objects": openable,
            "other_objects": other,
        }
