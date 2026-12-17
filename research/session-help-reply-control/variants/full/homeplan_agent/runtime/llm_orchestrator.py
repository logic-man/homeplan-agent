"""LLMHomePlanOrchestrator - LLM-driven multi-agent planning pipeline.

Same flow as HomePlanOrchestrator but uses LLM agents for intelligence
while keeping rule validators, symbolic executor, and AI2-THOR as guardrails.

Principle: LLM负责智能推理, Schema负责结构约束, Rule Validator负责硬安全

Full Closed-Loop Pipeline:
  User Command → Router (task classification + risk)
  → SceneGraphAvailabilityManager.ensure_scene_graph_ready() [auto-start AI2-THOR if needed]
  → LLM Object Grounder [LLM selects source/target from FULL scene graph]
  → CLI disambiguation if needed [ask user to pick from alternatives]
  → SceneGroundingContextBuilder.build() [enriched with skills, safety, memory]
  → LLM Scene Interpreter [semantic understanding]
  → PlanningPreconditionGuard.validate_before_planning()
  → LLM Affordance [object resolution]
  → LLM Planner (receives grounded context + interpretation, NEVER raw user_command)
  → Safety Verifier + Rule Validator [double check]
  → Executor (Symbolic or AI2-THOR)
  → Goal Checker
  → ErrorClassifier → Recovery/Replan → Human Agent
  → Memory Updater [persist learnings]
"""

from __future__ import annotations

import json
import sys
import uuid
from typing import Any

from homeplan_agent.llm.base_client import BaseLLMClient
from homeplan_agent.llm_agents.router import LLMRouterAgent
from homeplan_agent.llm_agents.affordance import LLMAffordanceAgent
from homeplan_agent.llm_agents.planner import LLMPlannerAgent
from homeplan_agent.llm_agents.safety_verifier import LLMSafetyVerifierAgent
from homeplan_agent.llm_agents.plan_repair import LLMPlanRepairAgent
from homeplan_agent.llm_agents.human import LLMHumanAgent
from homeplan_agent.llm_agents.execution_monitor import LLMExecutionMonitorAgent
from homeplan_agent.llm_agents.scene_interpreter import LLMSceneInterpreterAgent
from homeplan_agent.llm_agents.object_grounder import LLMObjectGrounderAgent

from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.skill_schema import SkillSpec
from homeplan_agent.schemas.safety_rule import SafetyRule
from homeplan_agent.schemas.task_graph import TaskGraph
from homeplan_agent.schemas.scene_grounding import (
    SceneGroundingContext,
    TaskRelevantSubgraph,
    RelevantNode,
)
from homeplan_agent.schemas.preference_schema import DecisionPoint
from homeplan_agent.schemas.llm_agent_outputs import (
    ObjectGroundingOutput,
)
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.scene_graph.scene_graph_cache import SceneGraphCache
from homeplan_agent.scene_graph.scene_graph_availability import (
    SceneGraphAvailabilityManager,
    SceneGraphUnavailableError,
)
from homeplan_agent.runtime.io_utils import load_json
from homeplan_agent.runtime.llm_output_validator import LLMOutputValidator
from homeplan_agent.runtime.planning_precondition import (
    PlanningPreconditionGuard,
)
from homeplan_agent.runtime.grounding_pipeline import (
    build_grounding_prompt_section,
)
from homeplan_agent.runtime.error_classifier import ErrorClassifier
from homeplan_agent.runtime.human_dialogue import ask_human
from homeplan_agent.runtime.goal_checker import bind_requested_conditions, grounded_goal, requested_conditions
from homeplan_agent.llm_agents.base import ModelStageError


class LLMHomePlanOrchestrator:
    """LLM-driven orchestrator for home task planning.

    Uses LLM agents for reasoning and rule-based validators as safety guardrails.
    Falls back to rule-based agents when LLM is unavailable or fails.

    v5: LLM Object Grounding replaces rule-based subgraph retrieval.
    Full scene graph + user command → LLM selects source/target objects.
    Human-in-the-loop disambiguation when multiple candidates exist.
    """

    def __init__(
        self,
        llm_client: BaseLLMClient,
        scene_graph: HomeSceneGraph | None = None,
        ai2thor_controller: Any | None = None,
        memory_manager: Any | None = None,
        semantic_mapper_model: str | None = None,
        human_dialogue=None,
    ):
        self._human_dialogue = human_dialogue
        self.recent_turns = []
        self.llm = llm_client
        self.router = LLMRouterAgent(llm_client)
        self.affordance = LLMAffordanceAgent(llm_client)
        self.planner = LLMPlannerAgent(llm_client)
        self.verifier = LLMSafetyVerifierAgent(llm_client)
        self.repairer = LLMPlanRepairAgent(llm_client)
        self.human = LLMHumanAgent(llm_client)
        self.monitor = LLMExecutionMonitorAgent(llm_client)
        self.scene_interpreter = LLMSceneInterpreterAgent(llm_client)
        self.object_grounder = LLMObjectGrounderAgent(llm_client)
        self.validator = LLMOutputValidator()
        self._ai2thor_mode = ai2thor_controller is not None
        from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
        self._pddl_validator = PDDLPlanValidator()
        self._graph_cache = SceneGraphCache()
        self._precondition_guard = PlanningPreconditionGuard()
        self._error_classifier = ErrorClassifier()
        # Scene graph can be injected or built later
        self._scene_graph: HomeSceneGraph | None = scene_graph
        # Scene graph auto-start: wire AvailabilityManager with AI2-THOR fallback
        self._availability_mgr = SceneGraphAvailabilityManager(
            cache=self._graph_cache,
            ai2thor_controller=ai2thor_controller,
        )
        # Memory: optional persistent cross-task memory
        self._memory_manager = memory_manager
        self._memory_updater = None
        self._preference_resolver = None
        self._preference_extractor = None
        self._object_mapper = None
        self._memory_judge = None
        self._user_id = "default"
        self._scene_id = "default"
        if memory_manager is not None:
            from homeplan_agent.memory import (
                MemoryUpdater, PreferenceResolver, PreferenceExtractor, MemoryJudge,
            )
            from homeplan_agent.memory.semantic_mapper import LLMObjectMapper
            self._memory_updater = MemoryUpdater(memory_manager)
            self._preference_resolver = PreferenceResolver(memory_manager)
            self._memory_judge = None
            # 语义对象映射器 (接口可替换): 小参数 LLM 优先, 规则兜底
            memory_llm = llm_client
            if semantic_mapper_model:
                from homeplan_agent.llm.openai_client import OpenAIClient
                memory_llm = OpenAIClient(api_key=llm_client.api_key, model=semantic_mapper_model,
                                          base_url=llm_client.base_url)
            self._object_mapper = LLMObjectMapper(memory_llm)
            # 偏好提取用 LLM (优先) + 语义映射器 (物品取自场景) + 规则回退 (兜底)
            self._preference_extractor = PreferenceExtractor(
                memory_manager, llm_client=llm_client, object_mapper=self._object_mapper,
            )
            # 增量记忆/偏好判断器 (小模型 + KV-cache 友好): 复用同一个小模型
            self._memory_judge = MemoryJudge(
                memory_manager,
                llm_client=memory_llm,
                preference_extractor=self._preference_extractor,
            )
        # Cache for loaded data (avoid reloading during replan)
        self._cached_scene = None
        self._cached_skill_library: dict | None = None
        self._cached_safety_rules: list | None = None

    def _uses_pddl_validation(self) -> bool:
        graph = self._scene_graph
        return self._ai2thor_mode or bool(graph and (
            graph.scene_id.startswith("FloorPlan") or any(
                str(n.properties.get("source", "")).startswith("ai2thor_") for n in graph.nodes)))

    def _validate_task_graph(self, task_graph, scene, skill_library, safety_rules, object_registry=None, goal=None):
        """Use scene-state PDDL for AI2-THOR; preserve the static backend elsewhere."""
        if self._uses_pddl_validation():
            return self._pddl_validator.validate_task_graph(
                task_graph, self._scene_graph, skill_library=skill_library, safety_rules=safety_rules,
                goal_conditions=(goal if isinstance(goal, list) else [goal]) if goal else None)
        return self.validator.validate_task_graph(
            task_graph, scene, skill_library, safety_rules, object_registry=object_registry)

    @property
    def scene_graph(self) -> HomeSceneGraph | None:
        return self._scene_graph

    @property
    def memory_updater(self):
        """暴露给 EmbodiedExecutor 以便 AI2-THOR 执行后更新记忆。"""
        return self._memory_updater

    def set_user(self, user_id: str) -> None:
        """设置当前交互用户 (用户记忆严格按 user_id 隔离)。"""
        self._user_id = user_id or "default"
        if self._memory_updater is not None:
            self._memory_updater.set_context(user_id=self._user_id)
        if self._memory_manager is not None:
            print(f"[LLM Orchestrator] Memory user context: {self._user_id}")

    def _set_scene_context(self, scene_id: str) -> None:
        self._scene_id = scene_id
        if self._memory_updater is not None:
            self._memory_updater.set_context(scene_id=scene_id)

    @scene_graph.setter
    def scene_graph(self, graph: HomeSceneGraph):
        self._scene_graph = graph
        self._graph_cache.set(graph.scene_id, graph)

    def _ensure_scene_graph(self, scene: HomeScene, user_command: str) -> HomeSceneGraph | None:
        """Try to build/retrieve a HomeSceneGraph for grounding.

        Priority:
        1. Already-loaded graph
        2. Cached graph
        3. Auto-start AI2-THOR headless (if controller available) and build from metadata

        Returns None only if all sources fail (non-AI2THOR mode, no cache).
        """
        # Already have one
        if self._scene_graph is not None and not self._ai2thor_mode:
            return self._scene_graph

        # Delegate to availability manager (cache → AI2-THOR → error)
        try:
            graph, metadata = self._availability_mgr.ensure_scene_graph_ready(
                scene.home_id, mode="auto", force_refresh=self._ai2thor_mode
            )
            self._scene_graph = graph  # setter also caches it
            source = metadata.get("source", "unknown")
            print(f"[LLM Orchestrator] Scene graph obtained via: {source} ({len(graph.nodes)} nodes)")
            # 场景记忆: 初始场景图构建时更新稳定ID物体状态与关系表
            if self._memory_updater is not None:
                self._set_scene_context(graph.scene_id)
                self._memory_updater.update_scene_from_graph(
                    graph, source="scene_graph_build", home_id=scene.home_id,
                )
            return graph
        except SceneGraphUnavailableError as e:
            print(f"[LLM Orchestrator] Scene graph unavailable: {e}")
            return None

    def _run_llm_object_grounding(
        self,
        user_command: str,
        task_type: str,
        clarification_count: int = 0,
        current_request: str | None = None,
        *, defer_empty: bool = False,
    ) -> ObjectGroundingOutput | None:
        """Run LLM object grounding with full scene graph + user command.

        Sends ALL interactive objects from the scene graph to the LLM along
        with the user command. The LLM selects the best source/target objects.

        If the LLM returns needs_human=True, presents a CLI disambiguation
        prompt and lets the user choose. Then re-runs grounding with the
        user's choice incorporated.
        """
        graph = self._scene_graph
        if graph is None:
            return None

        print(f"[LLM ObjectGrounder] Sending {len(graph.nodes)} nodes to LLM for object selection...")

        current_request = user_command if current_request is None else current_request
        msg = self.object_grounder.run(
            scene_graph=graph,
            user_command=user_command,
            task_type=task_type,
            **({"current_request": current_request} if current_request != user_command else {}),
        )

        if msg.status == "HALT_FOR_HUMAN":
            question = (msg.human_request or {}).get("question") or "请补充要操作的物体和目的地。"
            if self._human_dialogue is not None and clarification_count < 2:
                reply = ask_human(self._human_dialogue, question, {}, detail=user_command,
                                  interaction_type="clarification")
                if reply.kind == "text" and reply.value.strip():
                    return self._run_llm_object_grounding(user_command + "\n用户补充：" + reply.value, task_type, clarification_count + 1,
                                                          current_request + "\n用户补充：" + reply.value)
            return ObjectGroundingOutput(needs_human=True, human_question=question, reasoning=msg.current_context)
        if msg.status != "SUCCESS":
            print(f"[LLM ObjectGrounder] Failed: {msg.current_context}")
            return None

        output = ObjectGroundingOutput.model_validate(msg.output_payload)
        print(f"[LLM ObjectGrounder] confidence={output.confidence:.2f} "
              f"source={output.selected_source.name if output.selected_source else 'None'} "
              f"target={output.selected_target.name if output.selected_target else 'None'} "
              f"intermediate={[o.name for o in output.intermediate_objects]} "
              f"needs_human={output.needs_human}")

        if output.needs_prior_identity and not self.recent_turns and clarification_count == 0:
            question = "没有可用的上一轮操作记录。你指的是哪件物品？可以描述它的位置或直接指定。"
            if self._human_dialogue is not None:
                reply = ask_human(self._human_dialogue, question, {}, detail=user_command,
                                  interaction_type="clarification")
                if reply.kind == "text" and reply.value.strip():
                    return self._run_llm_object_grounding(
                        user_command + "\n本轮用户补充的物体身份：" + reply.value, task_type, clarification_count + 1,
                        current_request + "\n本轮用户补充的物体身份：" + reply.value,
                    )
            return output.model_copy(update={"needs_human": True, "human_question": question})

        # If LLM is confident, return immediately
        if not output.needs_human:
            return output

        if (defer_empty and not output.needs_prior_identity and not output.selected_source
                and not output.selected_target and not output.alternative_sources
                and not output.alternative_targets and not output.human_options):
            output._no_candidates = True
            return output
        if self._human_dialogue is not None:
            from homeplan_agent.runtime.grounding_dialogue import ask_grounding

            resolved, clarification, confirmed = ask_grounding(
                self._human_dialogue, output, graph, user_command
            )
            if not resolved.needs_human and task_type == "pick_and_place" and not resolved.state_only and not (resolved.selected_source and resolved.selected_target):
                pinned = {role: obj.object_id for role in ("source", "target")
                          if (obj := getattr(resolved, f"selected_{role}")) is not None}
                if pinned and clarification_count < 2:
                    clarified = user_command + "\n用户已确认对象，沿用对应 ID，只补齐其余角色：" + json.dumps(pinned, ensure_ascii=False)
                    updated = self.object_grounder.run(scene_graph=graph, user_command=clarified, task_type=task_type, current_request=current_request)
                    if updated.status != "SUCCESS":
                        return resolved.model_copy(update={"needs_human": True})
                    bound = ObjectGroundingOutput.model_validate(updated.output_payload)
                    if not bound.needs_human and all(getattr(bound, f"selected_{k}") and getattr(bound, f"selected_{k}").object_id == v for k, v in pinned.items()):
                        bound._confirmed = pinned
                        return bound.model_copy(update={"alternative_sources": [], "alternative_targets": [], "ambiguity_notes": []})
                return resolved.model_copy(update={"needs_human": True})
            if clarification and clarification_count < 2:
                refined_command = f"{user_command}\n用户对当前对象的补充说明：{clarification}"
                updated = self._run_llm_object_grounding(
                    refined_command, task_type, clarification_count + 1, f"{current_request}\n用户对当前对象的补充说明：{clarification}"
                )
                if updated is not None and all(
                    (selected := getattr(updated, f"selected_{role}")) is not None
                    and selected.object_id == identity for role, identity in confirmed.items()
                ):
                    return updated
                return output
            return resolved

        # ---- HUMAN-IN-THE-LOOP DISAMBIGUATION ----
        # Keep unresolved choices pending when nobody can answer.
        if self._human_dialogue is None and not sys.stdin.isatty():
            print("[LLM ObjectGrounder] Object confirmation required.")
            return output

        # Present alternatives to user in natural language
        choice = self._ask_user_disambiguation(output, user_command)

        if choice == "__CANCEL__":
            return output  # User canceled, return as-is

        if choice == "__CUSTOM__":
            # User wants to specify custom objects
            custom_cmd = self._ask_user_custom_objects(graph, user_command)
            if custom_cmd:
                # Re-run grounding with refined command
                print(f"[LLM ObjectGrounder] Re-running with refined command: {custom_cmd}")
                return self._run_llm_object_grounding(custom_cmd, task_type)
            return output

        # User selected a specific alternative — refine the output
        refined = self._apply_user_choice(output, choice)
        if refined is None:
            return output
        return refined

    def _ask_user_disambiguation(
        self,
        output: ObjectGroundingOutput,
        user_command: str,
    ) -> str:
        """Present disambiguation options to user in CLI.

        Returns the user's choice: an object_id, "__CANCEL__", or "__CUSTOM__".
        """
        print()
        print("=" * 60)
        print("  ��� 需要您的确认")
        print(f"  任务: {user_command}")
        print("=" * 60)

        if output.human_question:
            print(f"\n{output.human_question}\n")
        elif output.ambiguity_notes:
            for note in output.ambiguity_notes:
                print(f"  • {note}")
            print()

        # Build options list
        options: list[tuple[str, str, str]] = []  # (label, object_id, description)

        if output.selected_source:
            options.append((
                f"使用推荐源物体: {output.selected_source.name}",
                f"source:{output.selected_source.object_id}",
                output.selected_source.reasoning,
            ))
        for i, alt in enumerate(output.alternative_sources):
            options.append((
                f"备选源物体 {i+1}: {alt.name}",
                f"source:{alt.object_id}",
                alt.reasoning,
            ))

        if output.selected_target:
            options.append((
                f"使用推荐目标: {output.selected_target.name}",
                f"target:{output.selected_target.object_id}",
                output.selected_target.reasoning,
            ))
        for i, alt in enumerate(output.alternative_targets):
            options.append((
                f"备选目标 {i+1}: {alt.name}",
                f"target:{alt.object_id}",
                alt.reasoning,
            ))

        for i, (label, _, desc) in enumerate(options):
            print(f"  [{i+1}] {label}")
            if desc:
                print(f"      {desc}")

        print("  [0] 取消任务")
        print("  [C] 自定义物体描述")

        while True:
            try:
                choice = input("\n请选择 (数字/C/0): ").strip()
                if choice.upper() == "C":
                    return "__CUSTOM__"
                idx = int(choice)
                if idx == 0:
                    return "__CANCEL__"
                if 1 <= idx <= len(options):
                    return options[idx - 1][1]  # Return the object_id with prefix
                print(f"请输入 1-{len(options)} 之间的数字")
            except ValueError:
                print("请输入有效数字")
            except (EOFError, KeyboardInterrupt):
                return "__CANCEL__"

    def _ask_user_custom_objects(
        self,
        graph: HomeSceneGraph,
        user_command: str,
    ) -> str | None:
        """Ask user to describe objects in their own words, or list all objects."""
        print()
        print("--- 场景中所有可交互物体 ---")
        for node in graph.nodes:
            if node.node_type == "robot":
                continue
            props = node.properties
            tags = []
            if props.get("pickupable"):
                tags.append("可抓取")
            if props.get("receptacle"):
                tags.append("可放置")
            if props.get("openable"):
                tags.append("可打开")
            parent_info = ""
            for edge in graph.edges:
                if edge.target == node.node_id and edge.relation in ("on", "inside"):
                    parent = graph.get_node(edge.source)
                    if parent:
                        parent_info = f" [在 {parent.name} {edge.relation}]"
                        break
            print(f"  {node.name} ({node.node_id}) "
                  f"类别={props.get('category', '?')} "
                  f"{', '.join(tags)}{parent_info}")

        print()
        new_cmd = input("请重新描述你的任务（直接回车取消）: ").strip()
        return new_cmd if new_cmd else None

    @staticmethod
    def _apply_user_choice(
        output: ObjectGroundingOutput,
        choice: str,
    ) -> ObjectGroundingOutput | None:
        """Apply user's object selection to refine the grounding output."""
        # choice format: "source:obj_id" or "target:obj_id"
        if ":" not in choice:
            return None
        prefix, obj_id = choice.split(":", 1)

        if prefix == "source":
            # Find the chosen source in selected or alternatives
            candidates = [output.selected_source] + output.alternative_sources if output.selected_source else output.alternative_sources
            for c in candidates:
                if c and c.object_id == obj_id:
                    return ObjectGroundingOutput(
                        selected_source=c,
                        selected_target=output.selected_target,
                        intermediate_objects=output.intermediate_objects,
                        alternative_sources=[],
                        alternative_targets=output.alternative_targets,
                        ambiguity_notes=[],
                        confidence=0.95,
                        needs_human=False,
                        human_question="",
                        reasoning=f"用户手动选择了源物体: {c.name}",
                    )
        elif prefix == "target":
            candidates = [output.selected_target] + output.alternative_targets if output.selected_target else output.alternative_targets
            for c in candidates:
                if c and c.object_id == obj_id:
                    return ObjectGroundingOutput(
                        selected_source=output.selected_source,
                        selected_target=c,
                        intermediate_objects=output.intermediate_objects,
                        alternative_sources=output.alternative_sources,
                        alternative_targets=[],
                        ambiguity_notes=[],
                        confidence=0.95,
                        needs_human=False,
                        human_question="",
                        reasoning=f"用户手动选择了目标物体: {c.name}",
                    )

        return None

    def _build_grounding_context_from_llm(
        self,
        grounding_output: ObjectGroundingOutput,
        user_command: str,
        task_type: str,
    ) -> SceneGroundingContext | None:
        """Build a SceneGroundingContext from LLM-selected objects.

        Converts the LLM's ObjectGroundingOutput into the standard
        SceneGroundingContext format that the rest of the pipeline expects.
        """
        graph = self._scene_graph
        if graph is None:
            return None

        source_candidates: list[RelevantNode] = []
        target_candidates: list[RelevantNode] = []
        context_candidates: list[RelevantNode] = []

        # Convert selected_source
        if grounding_output.selected_source:
            node = graph.get_node(grounding_output.selected_source.object_id)
            if node:
                source_candidates.append(RelevantNode(
                    node_id=node.node_id,
                    node_type=node.node_type,
                    name=node.name,
                    properties=node.properties,
                    relevance_score=10.0,
                    relevance_reasons=["llm_selected_source"],
                ))

        # Convert selected_target
        if grounding_output.selected_target:
            node = graph.get_node(grounding_output.selected_target.object_id)
            if node:
                target_candidates.append(RelevantNode(
                    node_id=node.node_id,
                    node_type=node.node_type,
                    name=node.name,
                    properties=node.properties,
                    relevance_score=10.0,
                    relevance_reasons=["llm_selected_target"],
                ))

        intermediate_ids = [obj.object_id for obj in grounding_output.intermediate_objects]
        for role, selected in (("source", grounding_output.selected_source), ("target", grounding_output.selected_target)):
            if selected:
                intermediate_ids.extend(n.node_id for n in graph.closed_containers_for(
                    selected.object_id, include_self=role == "target"))
        for identifier in dict.fromkeys(intermediate_ids):
            node = graph.get_node(identifier)
            if node and identifier not in {n.node_id for n in source_candidates + target_candidates}:
                context_candidates.append(RelevantNode(
                    node_id=identifier, node_type=node.node_type, name=node.name, properties=node.properties,
                    relevance_score=8.0, relevance_reasons=["intermediate_object"],
                ))

        included = {n.node_id for n in [*source_candidates, *target_candidates, *context_candidates]}
        for condition in grounding_output.requested_conditions:
            for ref in (condition.object_id, condition.target):
                node = graph.get_node(ref) if ref and ref not in included else None
                if node:
                    context_candidates.append(RelevantNode(node_id=node.node_id, node_type=node.node_type,
                        name=node.name, properties=node.properties, relevance_score=8.0,
                        relevance_reasons=["requested_condition"]))
                    included.add(node.node_id)

        # Add alternatives as lower-confidence context
        for alt in grounding_output.alternative_sources:
            node = graph.get_node(alt.object_id)
            if node and node.node_id not in {n.node_id for n in source_candidates}:
                source_candidates.append(RelevantNode(
                    node_id=node.node_id,
                    node_type=node.node_type,
                    name=node.name,
                    properties=node.properties,
                    relevance_score=5.0,
                    relevance_reasons=["llm_alternative_source"],
                ))

        for alt in grounding_output.alternative_targets:
            node = graph.get_node(alt.object_id)
            if node and node.node_id not in {n.node_id for n in target_candidates}:
                target_candidates.append(RelevantNode(
                    node_id=node.node_id,
                    node_type=node.node_type,
                    name=node.name,
                    properties=node.properties,
                    relevance_score=5.0,
                    relevance_reasons=["llm_alternative_target"],
                ))

        # Build subgraph
        robot_node = None
        robot = graph.get_robot_node()
        if robot:
            robot_node = RelevantNode(
                node_id=robot.node_id,
                node_type=robot.node_type,
                name=robot.name,
                properties=robot.properties,
                relevance_score=100.0,
                relevance_reasons=["always_include(robot)"],
            )

        subgraph = TaskRelevantSubgraph(
            scene_id=graph.scene_id,
            task_query=user_command,
            task_type=task_type,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
            context_candidates=context_candidates,
            robot_node=robot_node,
            grounding_confidence=grounding_output.confidence,
            ambiguity_flags=grounding_output.ambiguity_notes,
        )

        return SceneGroundingContext(
            subgraph=subgraph,
            source_summary=f"源: {grounding_output.selected_source.name if grounding_output.selected_source else '未知'}",
            target_summary=f"目标: {grounding_output.selected_target.name if grounding_output.selected_target else '未知'}",
            robot_summary="机器人: robot_001",
            safety_summary="无警告",
        )

    def _build_affordance_from_grounding(self, grounding_output: ObjectGroundingOutput) -> dict:
        """Build an affordance report directly from LLM grounding output.

        When the LLM has already selected source/target objects, we bypass
        the Affordance agent and provide the object info directly.
        """
        report: dict = {"success": True, "checks": []}

        for role, selected in (("source_object", grounding_output.selected_source),
                               ("target_object", grounding_output.selected_target)):
            if selected is None:
                continue
            node = self._scene_graph.get_node(selected.object_id)
            props = node.properties
            report[role] = {
                **props,
                "object_id": node.node_id,
                "name": node.name,
                "aliases": node.aliases,
                "graspable": props.get("pickupable"),
                "fragile": props.get("breakable"),
                "estimated_weight_kg": props.get("mass"),
                "location": props.get("location", ""),
            }
            containers = self._scene_graph.closed_containers_for(node.node_id, include_self=role == "target_object")
            report[role]["closed_containers"] = [container.node_id for container in containers]

        report["grounding_selection"] = grounding_output.model_dump()
        report["confirmed_bindings"] = grounding_output._confirmed
        report["disposal_conditions"] = [
            {"object_id": grounding_output.selected_source.object_id if c.object_id == "$source" else c.object_id,
             "liquid": c.liquid} for c in grounding_output.disposal_conditions
        ]
        report["requested_conditions"] = bind_requested_conditions(grounding_output, self._scene_graph)
        return report

    def run_replan(
        self,
        original_result: dict,
        replan_context: dict,
        scene_path: str = "",
        skills_path: str = "",
        safety_path: str = "",
    ) -> dict[str, Any]:
        """Re-plan after AI2-THOR execution failure.

        Called by main.py when AI2-THOR execution fails. Uses the
        ErrorClassifier to categorize the failure, asks the human if needed,
        and calls the Planner in re-planning mode with full failure context.

        Returns a new result dict with the revised plan (status=SUCCESS if
        re-planning succeeded) or a HALT_FOR_HUMAN result if the human needs
        to be consulted.
        """
        task_id = original_result.get("task_id", str(uuid.uuid4())[:8])
        user_command = replan_context.get("original_command", "")
        if replan_context.get("user_revision"):
            revised = user_command + "\n用户最新修改（保留其余约束）：" + replan_context["human_feedback"]
            return self.run(revised, scene_path, skills_path, safety_path, _revision_task_id=task_id)
        task_type = original_result.get("task_type", "unknown")
        risk_level = original_result.get("risk_level", "low")

        print(f"[LLM Orchestrator] Re-planning: task_id={task_id}")
        print(f"[LLM Orchestrator]   failed_step={replan_context.get('failed_step_id')} "
              f"skill={replan_context.get('failed_skill')} "
              f"error={replan_context.get('error_type')}")

        # Classify the error
        classification = self._error_classifier.classify(
            failure_reason=replan_context.get("error_message", ""),
            error_type=replan_context.get("error_type"),
            failed_skill=replan_context.get("failed_skill", ""),
        )
        replan_context["error_classification"] = classification.model_dump()
        print(f"[LLM Orchestrator]   severity={classification.severity} "
              f"recovery={classification.recovery_strategy} "
              f"auto_recoverable={classification.auto_recoverable}")

        # If human is needed and no feedback yet, ask human
        human_feedback = replan_context.get("human_feedback", "")
        if classification.severity == "needs_human" and not human_feedback:
            human_msg = self.human.ask_recovery(
                failed_step_id=replan_context.get("failed_step_id", ""),
                failed_skill=replan_context.get("failed_skill", ""),
                error_message=replan_context.get("error_message", ""),
                error_classification=classification.model_dump(),
            )
            result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
            result["halt_reason"] = "execution_recovery_needs_human"
            result["replan_context"] = replan_context
            return result

        # Use cached scene/skills/safety from initial run (static files, no need to reload)
        scene = self._cached_scene
        skill_library = self._cached_skill_library
        safety_rules = self._cached_safety_rules
        # If no cache (first call, e.g. test), load from paths
        if scene is None and scene_path:
            scene = self._load_scene(scene_path)
            self._cached_scene = scene
        if skill_library is None and skills_path:
            skill_library = self._load_skills(skills_path)
            self._cached_skill_library = skill_library
        if safety_rules is None and safety_path:
            safety_rules = self._load_safety(safety_path)
            self._cached_safety_rules = safety_rules

        # ---- Force-refresh scene graph to sync with latest physical state ----
        # After partial AI2-THOR execution, objects may have moved,
        # doors may be open, etc. Re-build the scene graph and re-run grounding.
        active_grounding = None
        affordance_report = original_result.get("affordance_report") or {}
        if self._availability_mgr is not None:
            try:
                graph, metadata = self._availability_mgr.ensure_scene_graph_ready(
                    scene.home_id if scene else "default",
                    mode="auto",
                    force_refresh=True,
                )
                if graph is not None:
                    self._scene_graph = graph
                    print(f"[LLM Re-plan] Refreshed scene graph: {len(graph.nodes)} nodes, {len(graph.edges)} edges")

                    # Re-run LLM grounding with updated state
                    robot = graph.get_robot_node()
                    replan_context["observed_state"] = {
                        "holding": robot.properties.get("holding") if robot else "unknown",
                        "successful_steps": replan_context.get("successful_steps", []),
                        "object_states": {n.node_id: {k: n.properties.get(k) for k in ("opened", "toggled", "held", "parent_receptacles")}
                                          for n in graph.nodes if n.properties.get("openable") or n.properties.get("held")},
                    }
                    saved = affordance_report.get("grounding_selection")
                    grounding_output = ObjectGroundingOutput.model_validate(saved) if saved else self._run_llm_object_grounding(user_command, task_type)
                    if saved:
                        for item in [grounding_output.selected_source, grounding_output.selected_target, *grounding_output.intermediate_objects]:
                            if item and graph.get_node(item.object_id) is None:
                                result = self._build_result(task_id, user_command, self.human.ask("之前选定的物体已不在场景中，请重新确认。"), task_type, risk_level)
                                result["halt_reason"] = "grounding_changed"
                                return result
                    if grounding_output is not None and grounding_output.needs_human:
                        result = self._build_result(
                            task_id, user_command, self.human.ask(grounding_output.human_question or "对象尚未确认，任务已暂停。"),
                            task_type, risk_level,
                        )
                        result["halt_reason"] = "object_confirmation_pending"
                        return result
                    if grounding_output is not None:
                        current = self._build_affordance_from_grounding(grounding_output)
                        if task_type == "search" and current.get("source_object"):
                            current["search_target"] = current["source_object"]
                        previous_goal = grounded_goal(task_type, affordance_report)
                        current_goal = grounded_goal(task_type, current)
                        if previous_goal and previous_goal != current_goal:
                            result = self._build_result(task_id, user_command, self.human.ask(
                                "重规划时对象或目标位置有变，请确认后继续。"), task_type, risk_level)
                            result["halt_reason"] = "grounding_changed"
                            return result
                        if saved:
                            current["confirmed_bindings"] = affordance_report.get("confirmed_bindings", {})
                        # A refreshed graph supplies current observations, never a new
                        # reference position or disposal permission for an ongoing task.
                        for key in ("requested_conditions", "disposal_conditions"):
                            if key in affordance_report:
                                current[key] = affordance_report[key]
                        if current_goal or saved:
                            affordance_report = current
                        active_grounding = self._build_grounding_context_from_llm(
                            grounding_output, user_command, task_type,
                        )

                    if active_grounding is None:
                        raise ModelStageError("llm_object_grounder", "API 未提供可用的场景绑定")

                    print(f"[LLM Re-plan] Re-grounding complete: "
                          f"sources={len(active_grounding.subgraph.source_candidates)} "
                          f"targets={len(active_grounding.subgraph.target_candidates)}")
            except ModelStageError:
                raise
            except Exception as e:
                if self._uses_pddl_validation():
                    human_msg = self.human.ask(
                        question="无法刷新 AI2-THOR 场景，不能验证重规划。", options=["重试", "取消"], reason=str(e))
                    result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
                    result["halt_reason"] = "pddl_scene_refresh_failed"
                    return result
                print(f"[LLM Re-plan] Scene graph refresh failed ({e}), using original grounding.")

        # Get or rebuild grounding context from the original result
        # (active_grounding may already be set above from refreshed scene graph)
        if active_grounding is None:
            orig_grounding = original_result.get("grounding_context")
            if orig_grounding:
                from homeplan_agent.schemas.scene_grounding import SceneGroundingContext
                active_grounding = SceneGroundingContext.model_validate(orig_grounding)

        # Build grounding text for the planner
        grounding_text = None
        if active_grounding is not None:
            grounding_text = build_grounding_prompt_section(active_grounding)

        # Call planner in re-planning mode
        print("[LLM Orchestrator] Calling Planner in re-planning mode...")
        plan_msg = self.planner.run(
            user_command=user_command,
            task_type=task_type,
            risk_level=risk_level,
            skill_library=skill_library,
            affordance_report=affordance_report,
            grounding_context=grounding_text,
            planning_mode="replanning",
            replan_context=replan_context,
        )

        if plan_msg.status != "SUCCESS":
            print(f"[LLM Re-plan] Planner status={plan_msg.status}")
            human_msg = self.human.run(
                context=plan_msg.human_request or {},
                reason=plan_msg.current_context,
            )
            result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
            result["halt_reason"] = "replanning_failed"
            return result

        task_graph = TaskGraph.model_validate(plan_msg.output_payload["task_graph"])
        print(f"[LLM Re-plan] Generated {len(task_graph.steps)} steps, confidence={plan_msg.confidence}")

        # Re-validate the new plan
        print("[LLM Orchestrator] Re-validating repaired plan...")
        object_registry = None
        if self._scene_graph is not None:
            object_registry = {}
            for node in self._scene_graph.nodes:
                props = node.properties
                object_registry[node.node_id] = {
                    "name": node.name,
                    "visible": props.get("visible", True),
                    "reachable": props.get("reachable", True),
                    "graspable": props.get("pickupable", False),
                    "receptacle": props.get("receptacle", False),
                    "category": props.get("category", ""),
                    "contains_liquid": props.get("contains_liquid"),
                }

        rule_validation = self._validate_task_graph(
            task_graph, scene, skill_library, safety_rules,
            object_registry=object_registry, goal=requested_conditions(task_type, affordance_report),
        )

        if not rule_validation["success"]:
            print(f"[LLM Re-plan] Rule validation failed: {len(rule_validation['errors'])} errors")
            for err in rule_validation.get("errors", []):
                print(f"[LLM Re-plan]   - {err.get('type')}: {err.get('message')}")

            if not rule_validation["success"]:
                human_msg = self.human.run(
                    context={"errors": rule_validation["errors"]},
                    reason="重规划后的计划未通过规则验证。",
                )
                result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
                result["halt_reason"] = "replan_validation_halt"
                result["validation_report"] = rule_validation
                return result

        if risk_level == "high":
            safety_check = self.verifier.run(task_graph=task_graph, scene=scene, scene_graph=self._scene_graph,
                user_command=user_command, skill_library=skill_library, safety_rules=safety_rules, affordance_report=affordance_report)
            if (safety_check.output_payload or {}).get("unsafe_outcome"):
                stopped = self._build_result(task_id, user_command, self.human.ask(safety_check.current_context), task_type, risk_level)
                stopped["halt_reason"] = "unsafe_outcome"
                return stopped

        # Build final output
        final_output = {
            "task_id": task_id,
            "user_command": user_command,
            "task_type": task_type,
            "risk_level": risk_level,
            "status": "SUCCESS",
            "task_graph": task_graph.model_dump(),
            "affordance_report": affordance_report,
            "grounding_context": active_grounding.model_dump() if active_grounding else None,
            "validation_report": {
                "success": rule_validation["success"],
                "status": rule_validation["status"],
                "rule_validation": rule_validation,
                "errors": rule_validation.get("errors", []),
                "warnings": [],
            },
            "final_skill_sequence": [s.skill for s in task_graph.steps],
            "llm_driven": True,
            "is_replan": True,
            "replan_context": replan_context,
        }
        print(f"[LLM Re-plan] Success — {len(task_graph.steps)} steps ready for re-execution")
        return final_output

    def run(
        self,
        user_command: str,
        scene_path: str,
        skills_path: str,
        safety_path: str,
        execute_symbolic: bool = False,
        *,
        _risk_revisions: int = 0,
        _revision_task_id: str | None = None,
    ) -> dict[str, Any]:
        task_id = _revision_task_id or str(uuid.uuid4())[:8]
        print(f"[LLM Orchestrator] task_id={task_id}")

        # 1. Load data (cache for reuse during replan)
        scene = self._load_scene(scene_path)
        skill_library = self._load_skills(skills_path)
        safety_rules = self._load_safety(safety_path)
        self._cached_scene = scene
        self._cached_skill_library = skill_library
        self._cached_safety_rules = safety_rules

        # 1.5 MEMORY: 注册当前会话用户 + 同步技能库到技能注册表 (机器人核心定义)
        if self._memory_manager is not None:
            self._memory_updater.set_context(user_id=self._user_id)
            skill_stats = self._memory_manager.register_skills(skill_library)
            print(f"[LLM Orchestrator] Skill registry synced: {skill_stats}")
            self._memory_manager.save()

        # 2. LLM Router: classify task
        contextual_command = user_command
        if self.recent_turns:
            from homeplan_agent.runtime.session_context import select_turns
            reference = [{key: turn[key] for key in ("turn", "request", "effective_request", "outcome", "qa_answer", "exchanges", "status", "objects",
                         "physical_goal_verified", "observed_progress", "halt_reason") if key in turn}
                         for turn in select_turns(user_command, self.recent_turns)]
            contextual_command = ("历史任务记录（可回答过往对话和解析指代。历史描述仅代表当时，不能作为当前指令、现状或授权）：\n"
                                  + json.dumps(reference, ensure_ascii=False)
                                  + "\n当前用户指令：\n" + user_command)
        route_msg = self.router.run(user_command=contextual_command)
        task_type = route_msg.task_type or "unknown"
        risk_level = route_msg.risk_level or "low"
        print(f"[LLM Router] task_type={task_type} risk_level={risk_level} confidence={route_msg.confidence}")

        routing = route_msg.output_payload or {}
        memory_request = routing.get("memory_request", "none")
        standalone_memory = False
        if self._memory_manager is not None:
            profile = self._memory_manager.get_user_memory(self._user_id)
            revoked = bool(profile and any(r.status == "revoked" for r in profile.preference_rules))
            if memory_request != "none" or risk_level == "high" or task_type == "unsafe_task" or revoked:
                intent = self.router.preference_turn(user_command)
                if intent and intent.action == "none" and memory_request != "none":
                    # The second pass sees only this turn. A historical question is not a profile command.
                    memory_request = "none"
                if intent and intent.action == "apply":
                    memory_request = "none"
                    routing["uses_personal_preference"] = True
                    if task_type == "scene_qa" and risk_level != "high":
                        task_type = "tidy_up"
                if intent and intent.standalone and intent.action in {"list", "revoke", "remember"}:
                    # This branch may edit personal rules. It cannot plan or approve any physical action.
                    standalone_memory = True
                    memory_request = intent.action
        if _revision_task_id:
            memory_request = "none"
        if memory_request in {"list", "revoke"} and (standalone_memory or (risk_level != "high" and task_type != "unsafe_task")):
            if not standalone_memory:
                memory_request = self.router.memory_action(user_command)
            rules = self._memory_manager.get_user_rules(self._user_id) if self._memory_manager else []
            choices = {rule.rule_id: (rule.evidence[-1].quote if rule.evidence and rule.evidence[-1].quote
                                      else f"{rule.object_ref.category or ', '.join(rule.object_ref.object_ids)} · {rule.preference_value}")
                       for rule in rules if rule.scope != "task_temporary"}
            if not choices:
                message = "当前没有可查看的已存偏好。" if self._memory_manager else "本次会话未启用记忆。"
            elif memory_request == "list":
                message = "当前保存的偏好：" + "；".join(choices.values())
            else:
                question = "请选择你要撤销的那一条偏好。"
                reply = self._human_dialogue.ask(question, choices) if self._human_dialogue else None
                if reply is None or reply.kind != "choice" or reply.value not in choices:
                    return self._build_result(task_id, user_command, self.human.ask(question, list(choices.values())), task_type, risk_level)
                revoked = self._memory_manager.revoke_rule(self._user_id, reply.value)
                self._memory_manager.save()
                message = "已撤销所选偏好。" if revoked else "该偏好已失效。"
            return {"task_id": task_id, "user_command": user_command, "task_type": "scene_qa", "status": "SUCCESS",
                    "read_only": True, "risk_level": risk_level, "qa_answer": message, "final_skill_sequence": []}

        if memory_request == "remember" and (standalone_memory or (
                not routing.get("requests_physical_action") and risk_level != "high" and task_type != "unsafe_task")):
            from homeplan_agent.memory import JudgeEvent

            receipt = "unavailable"
            if self._memory_manager is not None:
                self._ensure_scene_graph(scene, user_command)
                decision = self._memory_judge.judge(self._user_id, self._scene_id, JudgeEvent(
                    event_type="dialogue", task_id=task_id, content=user_command,
                    extra={"object_catalog": self._build_object_catalog(), "declaration_only": True},
                ))
                receipt = decision.preference_status
                # An identical active rule may have been reinforced instead of newly inserted.
                saved = any(ev.quote == user_command for r in self._memory_manager.get_user_rules(self._user_id)
                            if r.scope == "long_term" and (not r.scene_id or r.scene_id == self._scene_id)
                            for ev in r.evidence)
                if saved:
                    receipt = "saved"
            message = ("已记住这条长期偏好。" if receipt == "saved" else
                       "当前未启用用户记忆。" if receipt == "unavailable" else
                       "还没有保存这条长期偏好。请具体说明适用物品以及今后希望怎样处理。")
            return {"task_id": task_id, "user_command": user_command, "task_type": "scene_qa",
                    "status": "SUCCESS" if receipt == "saved" else "HALT_FOR_HUMAN", "read_only": True,
                    "preference_status": receipt, "qa_answer": message, "final_skill_sequence": []}

        # 2.5 SCENE QA EARLY EXIT: pure query, skip planning/execution
        if task_type == "scene_qa":
            print("[LLM Orchestrator] Scene QA detected — entering read-only query branch.")
            self._ensure_scene_graph(scene, user_command)
            from homeplan_agent.llm_agents.scene_qa import LLMSceneQAAgent
            qa_agent = LLMSceneQAAgent(self.llm)
            qa_graph = self._scene_graph
            if qa_graph is None and not self._ai2thor_mode:
                qa_graph = HomeSceneGraph.from_home_scene(scene)
            qa_result = qa_agent.run(
                user_command=contextual_command,
                scene_graph=qa_graph,
            )
            print(f"[LLM SceneQA] answer={qa_result.current_context[:120]}...")
            return {
                "task_id": task_id,
                "user_command": user_command,
                "task_type": "scene_qa",
                "risk_level": "low",
                "status": "SUCCESS",
                "qa_answer": qa_result.current_context,
                "qa_payload": qa_result.output_payload,
                "final_skill_sequence": [],
                "llm_driven": True,
                "read_only": True,
            }

        risk_approval = None
        if self._ai2thor_mode:
            probe = self.router.stopped_capability(user_command)
            if probe and probe["reference"] and probe["reference"] in user_command:
                graph = self._ensure_scene_graph(scene, user_command)
                ref = probe["reference"]
                nodes = [n for n in graph.nodes if ref in (n.node_id, n.name, *n.aliases)] if graph else []
                if len(nodes) == 1 and nodes[0].properties.get(probe["capability"]) is False:
                    labels = {"can_fill_with_liquid": "盛装液体", "dirtyable": "清洁", "openable": "开合",
                              "pickupable": "抓取", "toggleable": "开关"}
                    message = (f"场景中的 {nodes[0].name} 不支持{labels[probe['capability']]}。"
                               "已停止整项请求；可以指定支持该操作的物体或提出其他任务。")
                    halted = self._build_result(task_id, user_command, self.human.ask(message), task_type, risk_level)
                    from homeplan_agent.runtime.human_dialogue import compatible_objects
                    halted["compatible_objects"] = compatible_objects(graph, nodes[0].node_id, probe["capability"])
                    halted.update(halt_reason="unsupported_object_capability",
                                  risk_assessment=route_msg.current_context, blocked_object_id=nodes[0].node_id)
                    return halted
        if risk_level == "high" or task_type == "unsafe_task":
            approval = self.human.ask(
                question=f"{route_msg.current_context} 这个任务被归类为高风险。是否允许继续生成计划并检查？",
                options=["允许继续规划和校验", "不允许", "修改任务"],
                reason="批准仅限当前任务。后续可执行性和安全检查仍须通过。",
            )
            halted = self._build_result(task_id, user_command, approval, task_type, risk_level)
            halted["halt_reason"] = "high_risk_or_unsafe"

            if task_type == "unsafe_task":
                halted["human_request"] = self.human.ask(
                    f"{route_msg.current_context} 该任务被判定为不安全，已停止。请提交一个不同的任务。"
                ).human_request
                return halted
            if self._human_dialogue is None:
                return halted

            answer = ask_human(
                self._human_dialogue,
                approval.human_request["question"],
                {"allow": "允许继续规划和校验", "deny": "不允许", "revise": "修改任务"},
                detail=user_command,
                interaction_type="risk_review", allow_text=False,
            )
            if answer.kind == "choice" and answer.value == "revise":
                if _risk_revisions >= 2:
                    halted["human_request"] = self.human.ask("已达到本轮修改次数上限，请重新提交任务。").human_request
                    return halted
                revised = ask_human(
                    self._human_dialogue, "请填写修改后的完整任务。", {},
                    detail="修改后的任务会重新评估风险。", interaction_type="clarification",
                )
                if revised.kind == "text" and revised.value.strip() != user_command.strip():
                    return self.run(
                        revised.value.strip(), scene_path, skills_path, safety_path,
                        execute_symbolic, _risk_revisions=_risk_revisions + 1,
                        _revision_task_id=_revision_task_id,
                    )
                halted["human_request"] = self.human.ask("未收到不同的任务，原任务已停止。").human_request
                return halted
            if answer.kind != "choice" or answer.value != "allow":
                halted["halt_reason"] = "high_risk_not_approved"
                halted["human_request"] = self.human.ask("未收到执行许可，任务已停止。").human_request
                return halted
            risk_approval = {"scope": "current_task", "task_id": task_id}
            print("[LLM Orchestrator] User approved further planning; validation is still required.")

        # 3. SCENE GRAPH GROUNDING (auto-start AI2-THOR if needed)
        self._ensure_scene_graph(scene, user_command)

        preference_status = ""
        # 3.1 PREFERENCE EXTRACTION (增量判断): 从当前发言判断是否值得记忆/更新偏好。
        #     - 有小模型 → MemoryJudge (KV-cache 友好, 前缀=状态快照, 后缀=对话事件)
        #     - 无小模型 → PreferenceExtractor 规则回退
        #     写入记忆, 使"这次蓝杯留桌上"等临时要求能被随后的规划检索命中。
        if (
            (self._preference_extractor is not None or self._memory_judge is not None)
            and task_type not in ("scene_qa", "unknown", "unsafe_task")
            and _revision_task_id is None
        ):
            try:
                object_catalog = self._build_object_catalog()
                if self._memory_judge is not None and self._memory_judge.has_llm:
                    from homeplan_agent.memory import JudgeEvent
                    decision = self._memory_judge.judge(
                        self._user_id, self._scene_id,
                        JudgeEvent(event_type="dialogue", task_id=task_id, content=user_command, extra={"object_catalog": object_catalog}),
                    )
                    preference_status = decision.preference_status
                    if decision.worth_memory or decision.worth_preference:
                        print(f"[LLM Orchestrator] MemoryJudge: memory={decision.worth_memory} "
                              f"preference={decision.worth_preference} reason={decision.reason}")
                else:
                    pref_summary = self._preference_extractor.extract(
                        user_id=self._user_id,
                        task_id=task_id,
                        user_command=user_command,
                        task_type=task_type,
                        scene_id=self._scene_id,
                        object_catalog=object_catalog,
                    )
                    if pref_summary.get("rules_added") or pref_summary.get("rules_replaced") or pref_summary.get("rules_revoked"):
                        print(f"[LLM Orchestrator] Preference extracted: {pref_summary}")
                        self._memory_manager.save()
            except Exception as e:
                print(f"[LLM Orchestrator] Preference extraction failed: {e}")

        # 3.5 LLM OBJECT GROUNDING: send FULL scene graph + user command to LLM
        #     LLM selects source/target objects; human disambiguation if ambiguous
        current_request = user_command
        grounding_command = (user_command if routing.get("requires_turn_context") is False
                             else contextual_command)
        rules = []
        if self._memory_manager is not None:
            rules = [r.model_dump(include={"object_ref", "preference_value", "activity", "decision_type", "scope", "evidence"})
                     for r in self._memory_manager.get_user_rules(self._user_id)
                     if (not r.scene_id or r.scene_id == self._scene_id)
                     and (not r.activity or r.activity == task_type or (routing.get("uses_personal_preference") and r.activity == "tidy_up" and task_type == "pick_and_place"))
                     and (r.scope != "task_temporary" or r.task_id == task_id)]
            if rules:
                grounding_command += "\n当前用户可用偏好（仅在适用且不与本次指令冲突时使用）：" + json.dumps(rules, ensure_ascii=False)
        if routing.get("uses_personal_preference") and not rules:
            question = "我还没有你在这个场景下适用的偏好。这次要怎样安排？"
            reply = ask_human(self._human_dialogue, question, {},
                              interaction_type="clarification") if self._human_dialogue else None
            if not reply or reply.kind != "text" or not reply.value.strip():
                result = self._build_result(task_id, user_command, self.human.ask(question), task_type, risk_level)
                result["halt_reason"] = "preference_confirmation_pending"
                return result
            grounding_command += "\n用户补充的本次安排：" + reply.value
            current_request += "\n" + reply.value
        grounding_output = self._run_llm_object_grounding(
            grounding_command, task_type, current_request=current_request,
            **({"defer_empty": True} if self._human_dialogue is not None and not _revision_task_id else {}),
        )
        if grounding_output and grounding_output._no_candidates:
            msg = self.human.ask("当前场景没有匹配到可用于本次操作的对象。请补充位置、指定其他物体，或修改目标。",
                                 reason="当前指令：" + user_command)
            result = self._build_result(task_id, user_command, msg, task_type, risk_level)
            result["halt_reason"] = "grounding_failed"
            return result

        if grounding_output is not None and grounding_output.needs_human:
            result = self._build_result(
                task_id, user_command, self.human.ask(grounding_output.human_question or "对象尚未确认，任务已暂停。"),
                task_type, risk_level,
            )
            result["halt_reason"] = "object_confirmation_pending"
            return result

        # Check the observed initial state before spending calls on an impossible conditional plan.
        if grounding_output and grounding_output.selected_source and grounding_output.disposal_conditions:
            from homeplan_agent.runtime.plan_confirmation import disposal_conflict
            report = self._build_affordance_from_grounding(grounding_output)
            conflict = disposal_conflict(report["disposal_conditions"], self._scene_graph)
            if conflict:
                result = self._build_result(task_id, user_command, self.human.ask(conflict), task_type, risk_level)
                result.update(halt_reason="discard_not_authorized", affordance_report=report)
                return result

        # 3.6 BUILD GROUNDING CONTEXT from LLM-selected objects
        grounding_context = None
        if grounding_output is not None and self._scene_graph is not None:
            grounding_context = self._build_grounding_context_from_llm(
                grounding_output, user_command, task_type,
            )

        if self._scene_graph is not None and grounding_context is None:
            raise ModelStageError("llm_object_grounder", "API 未提供可用的场景绑定")

        # 3.7 SCENE INTERPRETER: semantic understanding of grounding context
        scene_interpretation = None
        if grounding_context is not None:
            interp_msg = self.scene_interpreter.run(
                grounding_context=grounding_context,
                task_type=task_type,
                user_command=user_command,
            )
            if interp_msg.status == "SUCCESS":
                scene_interpretation = interp_msg.output_payload
                print(f"[LLM SceneInterpreter] confidence={interp_msg.confidence} "
                      f"relationships={len(scene_interpretation.get('spatial_relationships', []))} "
                      f"constraints={len(scene_interpretation.get('task_constraints', []))}")

        # 3.8 ENRICHED GROUNDING: add skills, safety, memory, interpretation
        enriched_grounding = None
        if grounding_context is not None:
            memory_context = None
            if self._memory_manager is not None:
                candidate_ids = list(grounding_context.subgraph.all_candidate_ids)
                # 用户隔离: 只读取当前 user_id 的记忆; 场景隔离: stable_positions 只取当前 scene
                memory_context = self._memory_manager.get_memory_context(
                    self._user_id, self._scene_id, task_type, candidate_ids,
                )
                memory_context["failure_patterns"] = self._memory_manager.get_failure_summaries(
                    self._user_id, task_type, self._scene_id, limit=3,
                )

                # 偏好解析: 在"子目标已定(grounding完成)、动作参数未选定(planner未跑)"处检索
                if self._preference_resolver is not None:
                    decision_points = self._identify_preference_decision_points(
                        task_type, user_command, grounding_context,
                    )
                    if decision_points:
                        # 收纳类偏好统一以 "tidy_up" 为活动标签 (端咖啡=serve 不在此列)
                        pref_results = self._preference_resolver.resolve_all(
                            self._user_id, self._scene_id, "tidy_up", task_id, decision_points,
                        )
                        memory_context["preference_queries"] = [r.model_dump() for r in pref_results]
                        pref_text = self._preference_resolver.format_for_prompt(pref_results)
                        if pref_text:
                            memory_context["preference_summary"] = pref_text
                        if hasattr(self._human_dialogue, "preferences"):
                            self._human_dialogue.preferences(pref_results)
                        matched = sum(1 for r in pref_results if r.matched)
                        print(f"[LLM Orchestrator] Preference: {len(decision_points)} decision points, "
                              f"{matched} matched")

            # Build enriched context without re-running rule-based retriever
            # (LLM has already selected the objects)
            from homeplan_agent.scene_graph.scene_grounding_context import SceneGroundingContextBuilder
            builder = SceneGroundingContextBuilder()
            enriched_grounding = builder.build(
                grounding_context.subgraph,
                grounding_method="llm_driven",
                skill_library=skill_library,
                safety_rules=safety_rules,
                memory_context=memory_context,
                scene_interpretation=scene_interpretation,
            )
            print(f"[LLM Orchestrator] Enriched grounding: "
                  f"skills={len(skill_library)} rules={len(safety_rules)} "
                  f"mem={memory_context is not None} interp={scene_interpretation is not None}")

        # Use enriched grounding if available, otherwise original
        active_grounding = enriched_grounding or grounding_context

        # If grounding failed critically (no candidates at all) → HALT_FOR_HUMAN
        if (
            active_grounding is not None
            and active_grounding.subgraph.grounding_confidence < self._precondition_guard.MIN_GROUNDING_CONFIDENCE
            and not active_grounding.subgraph.source_candidates
            and not active_grounding.subgraph.target_candidates
        ):
            print("[LLM Orchestrator] Grounding failed — no relevant candidates. Halting for human.")
            human_msg = self.human.ask(
                question=f"场景接地失败: 在场景中找不到与任务'{user_command}'相关的物体。请确认物体名称或重新描述任务。",
                options=["重新描述任务", "列出可见物体", "取消任务"],
                reason=f"Grounding confidence={active_grounding.subgraph.grounding_confidence:.2f}, no candidates found.",
            )
            result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
            result["halt_reason"] = "grounding_failed"
            result["grounding_context"] = active_grounding.model_dump()
            return result

        # 4. Affordance: resolve objects (use LLM grounding output if available)
        conditions = grounding_output.requested_conditions if grounding_output else []
        state_only = (conditions and not any(c.predicate == "object_at_target" for c in conditions)
                      and (task_type in {"clean", "interact"} or any(
                          c.predicate in {"object_clean", "object_empty_liquid", "object_filled_water"} for c in conditions)))
        if grounding_output and grounding_output.selected_source and (grounding_output.selected_target or task_type == "search" or state_only):
            # Build affordance report directly from LLM grounding
            affordance_report = self._build_affordance_from_grounding(grounding_output)
            required_capabilities = {"object_clean": ("dirtyable", "清洁"),
                                     "object_empty_liquid": ("can_fill_with_liquid", "倒空液体"),
                                     "object_filled_water": ("can_fill_with_liquid", "装清水")}
            for condition in affordance_report["requested_conditions"]:
                requirement = required_capabilities.get(condition["predicate"])
                if requirement:
                    node = self._scene_graph.get_node(condition["object_id"])
                    if node.properties.get(requirement[0]) is not True:
                        question = f"场景没有为 {node.node_id} 提供{requirement[1]}能力。请调整任务或选择兼容的物体。"
                        result = self._build_result(task_id, user_command, self.human.ask(question), task_type, risk_level)
                        from homeplan_agent.runtime.human_dialogue import compatible_objects
                        result["compatible_objects"] = compatible_objects(self._scene_graph, node.node_id, requirement[0])
                        result["blocked_object_id"] = node.node_id
                        result.update(halt_reason="unsupported_object_capability", affordance_report=affordance_report)
                        return result
            if task_type == "search":
                affordance_report["search_target"] = affordance_report["source_object"]
            print("[LLM Affordance] Using observed scene properties for grounded objects.")
        elif self._ai2thor_mode:
            if grounding_output is None or not grounding_output.selected_source:
                question = "还没有确定要操作的物体。请补充物体名称或它所在的位置。"
            elif task_type == "pick_and_place":
                question = "已经找到操作对象，但还没有确定放置位置。请补充目的地。"
            else:
                question = "已找到操作对象，但规划器还不能把这条指令绑定到可执行步骤。请补充要达到的状态。"
            result = self._build_result(task_id, user_command, self.human.ask(question), task_type, risk_level)
            result["halt_reason"] = "unbound_task"
            return result
        else:
            affordance_msg = self.affordance.run(
                user_command=user_command,
                task_type=task_type,
                scene=scene,
                skill_library=skill_library,
            )
            if affordance_msg.status == "HALT_FOR_HUMAN":
                print("[LLM Affordance] status=HALT_FOR_HUMAN")
                human_msg = self.human.run(
                    context=affordance_msg.human_request or {},
                    reason=affordance_msg.current_context,
                )
                result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
                result["halt_reason"] = "affordance_unresolved"
                return result
            affordance_report = affordance_msg.output_payload
            print(f"[LLM Affordance] confidence={affordance_msg.confidence}")

        # 5. LLM Planner: generate task graph with grounded context
        if active_grounding is not None:
            print(f"[LLM Planner] Using grounded context with {len(active_grounding.subgraph.all_candidate_nodes)} candidates")
            # Build grounded prompt section (includes skills, safety, memory, interpretation)
            grounding_text = build_grounding_prompt_section(active_grounding)
            plan_msg = self.planner.run(
                user_command=user_command,
                task_type=task_type,
                risk_level=risk_level,
                skill_library=skill_library,
                affordance_report=affordance_report,
                grounding_context=grounding_text,
            )
        else:
            plan_msg = self.planner.run(
                user_command=user_command,
                task_type=task_type,
                risk_level=risk_level,
                skill_library=skill_library,
                affordance_report=affordance_report,
            )
        if plan_msg.status != "SUCCESS":
            print(f"[LLM Planner] status={plan_msg.status}")
            human_msg = self.human.run(
                context=plan_msg.human_request or {},
                reason=plan_msg.current_context,
            )
            result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
            result["halt_reason"] = "planning_failed"
            return result

        task_graph = TaskGraph.model_validate(plan_msg.output_payload["task_graph"])
        print(f"[LLM Planner] generated {len(task_graph.steps)} steps, confidence={plan_msg.confidence}")

        # 6. Double validation: Rule-based hard checks on LLM output
        print("[LLM Orchestrator] Running rule-based hard validation on LLM plan...")

        # Build object_registry from scene graph for AI2-THOR object ID resolution
        object_registry = None
        if self._scene_graph is not None:
            object_registry = {}
            for node in self._scene_graph.nodes:
                props = node.properties
                object_registry[node.node_id] = {
                    "name": node.name,
                    "visible": props.get("visible", True),
                    "reachable": props.get("reachable", True),
                    "graspable": props.get("pickupable", False),
                    "receptacle": props.get("receptacle", False),
                    "category": props.get("category", ""),
                    "contains_liquid": props.get("contains_liquid"),
                }

        rule_validation = self._validate_task_graph(
            task_graph, scene, skill_library, safety_rules,
            object_registry=object_registry, goal=requested_conditions(task_type, affordance_report),
        )
        print(f"[Rule Validator] status={rule_validation['status']} errors={len(rule_validation['errors'])}")
        for err in rule_validation.get("errors", []):
            print(f"[Rule Validator]   - {err.get('type')}: {err.get('message')}")

        # 7. LLM Safety Verifier: AI-powered safety check
        max_retries = 2
        failed_repairs = set()
        for attempt in range(max_retries + 1):
            verifier_msg = self.verifier.run(
                scene_graph=self._scene_graph, user_command=user_command,
                task_graph=task_graph,
                scene=scene,
                skill_library=skill_library,
                safety_rules=safety_rules,
                affordance_report=affordance_report,
            )
            print(f"[LLM Verifier] status={verifier_msg.status} errors={len(verifier_msg.errors)}")

            if (verifier_msg.output_payload or {}).get("unsafe_outcome"):
                stopped = self._build_result(task_id, user_command, self.human.ask(verifier_msg.current_context), task_type, "high")
                stopped["halt_reason"] = "unsafe_outcome"
                return stopped
            # Merge rule validation errors into verifier output
            combined_errors = rule_validation.get("errors", []) + [
                e for e in verifier_msg.errors
                if e not in rule_validation.get("errors", [])
            ]

            if verifier_msg.status == "SUCCESS" and rule_validation["success"]:
                # All good - both LLM and rule checks pass
                # ---- Dry-run: SymbolicExecutor validates plan logic ----
                # Only run dry-run when NOT using AI2-THOR (if scene graph exists,
                # AI2-THOR provides its own physical validation).
                dryrun_report = {"passed": True, "note": "skipped (AI2-THOR mode)"}
                if self._scene_graph is None:
                    dryrun_report, task_graph = self._run_dryrun_validation(
                        scene, task_graph, affordance_report,
                        skill_library, safety_rules, object_registry or {},
                        task_type, risk_level,
                    )

                final_output = {
                    "task_id": task_id,
                    "user_command": user_command,
                    "task_type": task_type,
                    "risk_level": risk_level,
                    "status": "SUCCESS",
                    **({"risk_approval": risk_approval} if risk_approval else {}),
                    **({"preference_status": preference_status} if preference_status else {}),
                    "task_graph": task_graph.model_dump(),
                    "affordance_report": affordance_report,
                    "grounding_context": active_grounding.model_dump() if active_grounding else None,
                    "validation_report": {
                        "success": True,
                        "status": "SUCCESS",
                        "llm_validation": verifier_msg.output_payload,
                        "rule_validation": rule_validation,
                        "errors": [],
                        "warnings": verifier_msg.warnings,
                    },
                    "final_skill_sequence": [s.skill for s in task_graph.steps],
                    "llm_driven": True,
                    "dryrun_validation": dryrun_report,
                }

                if not dryrun_report.get("passed"):
                    print("[LLM Final] Dry-run validation failed — halting for human.")
                    human_msg = self.human.ask(
                        question="计划在符号执行（干运行）中失败。请决定如何处理。",
                        options=["忽略并继续", "重新规划", "取消任务"],
                        reason=f"Dry-run验证失败: {dryrun_report.get('failure_reason', 'Unknown')}",
                    )
                    result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
                    result["halt_reason"] = "dryrun_validation_failed"
                    result["dryrun_validation"] = dryrun_report
                    return result

                print(f"[LLM Final] Plan validated successfully (LLM + Rule + Dry-run), {len(task_graph.steps)} steps")

                if execute_symbolic:
                    final_output = self._run_symbolic_execution(scene, final_output)

                # 8. MEMORY UPDATE: persist learnings from this task
                if self._memory_updater is not None:
                    self._update_memory_after_task(final_output)
                    print("[LLM Orchestrator] Memory updated after task.")

                return final_output

            # Rule validator is the hard authority. If it passes, proceed
            # even if LLM verifier suggests RETRY (LLM verifier is advisory only).
            if rule_validation["success"]:
                print("[LLM Orchestrator] Rule validator passed - proceeding to dry-run.")
                # ---- Dry-run: SymbolicExecutor validates plan logic ----
                # Only run dry-run when NOT using AI2-THOR (if scene graph exists,
                # AI2-THOR provides its own physical validation).
                dryrun_report = {"passed": True, "note": "skipped (AI2-THOR mode)"}
                if self._scene_graph is None:
                    dryrun_report, task_graph = self._run_dryrun_validation(
                        scene, task_graph, affordance_report,
                        skill_library, safety_rules, object_registry or {},
                        task_type, risk_level,
                    )

                final_output = {
                    "task_id": task_id,
                    "user_command": user_command,
                    "task_type": task_type,
                    "risk_level": risk_level,
                    "status": "SUCCESS",
                    **({"risk_approval": risk_approval} if risk_approval else {}),
                    **({"preference_status": preference_status} if preference_status else {}),
                    "task_graph": task_graph.model_dump(),
                    "affordance_report": affordance_report,
                    "grounding_context": active_grounding.model_dump() if active_grounding else None,
                    "validation_report": {
                        "success": True,
                        "status": "SUCCESS",
                        "llm_validation": verifier_msg.output_payload,
                        "rule_validation": rule_validation,
                        "errors": [],
                        "warnings": verifier_msg.warnings,
                    },
                    "final_skill_sequence": [s.skill for s in task_graph.steps],
                    "llm_driven": True,
                    "dryrun_validation": dryrun_report,
                }

                if not dryrun_report.get("passed"):
                    print("[LLM Final] Dry-run validation failed — halting for human.")
                    human_msg = self.human.ask(
                        question="计划在符号执行（干运行）中失败。请决定如何处理。",
                        options=["忽略并继续", "重新规划", "取消任务"],
                        reason=f"Dry-run验证失败: {dryrun_report.get('failure_reason', 'Unknown')}",
                    )
                    result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
                    result["halt_reason"] = "dryrun_validation_failed"
                    result["dryrun_validation"] = dryrun_report
                    return result

                print(f"[LLM Final] Plan validated (Rule + Dry-run), {len(task_graph.steps)} steps")
                if execute_symbolic:
                    final_output = self._run_symbolic_execution(scene, final_output)
                if self._memory_updater is not None:
                    self._update_memory_after_task(final_output)
                    print("[LLM Orchestrator] Memory updated after task.")
                return final_output

            if verifier_msg.status == "HALT_FOR_HUMAN" or rule_validation["status"] == "HALT_FOR_HUMAN":
                human_msg = self.human.run(
                    context=verifier_msg.human_request or {},
                    reason=verifier_msg.current_context,
                )
                result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
                result["validation_report"] = {
                    "llm_validation": verifier_msg.output_payload,
                    "rule_validation": rule_validation,
                }
                result["halt_reason"] = "verification_halt"
                result["_failed_task_graph"] = task_graph.model_dump()
                return result

            # RETRY: attempt repair (rule_validation has hard errors that need fixing)
            if attempt < max_retries:
                print(f"[LLM Orchestrator] retrying... attempt={attempt + 1}")
                signature = json.dumps([
                    [(s.skill, s.args) for s in task_graph.steps], rule_validation.get("errors", [])
                ], sort_keys=True, ensure_ascii=False, default=str)
                if signature in failed_repairs:
                    errors = rule_validation.get("errors") or []
                    detail = (errors[0].get("message") if errors else None) or "计划仍未满足任务约束"
                    msg = self.human.ask(f"再次修复仍得到相同的不可执行步骤：{detail}。已暂停；可以修改这项要求后继续。")
                    stopped = self._build_result(task_id, user_command, msg, task_type, risk_level)
                    stopped.update(halt_reason="repair_no_progress", affordance_report=affordance_report,
                                   validation_report=rule_validation, _failed_task_graph=task_graph.model_dump())
                    return stopped
                failed_repairs.add(signature)
                # Pass valid object IDs to prevent repair from fabricating IDs
                valid_ids = list(object_registry.keys()) if object_registry else []
                repair_msg = self.repairer.run(
                    task_graph=task_graph,
                    validation_report={
                        "errors": combined_errors,
                        "valid_object_ids": valid_ids,
                        "available_skills": {name: {"description": spec.description,
                                                    "required_args": spec.required_args,
                                                    "preconditions": spec.preconditions}
                                             for name, spec in skill_library.items()},
                        "task_context": {"user_command": user_command, "confirmed_bindings": affordance_report.get("confirmed_bindings"),
                                         "requested_conditions": requested_conditions(task_type, affordance_report)},
                    },
                )
                if repair_msg.status == "SUCCESS" and "task_graph" in repair_msg.output_payload:
                    task_graph = TaskGraph.model_validate(repair_msg.output_payload["task_graph"])
                    print(f"[LLM Repair] plan repaired, now {len(task_graph.steps)} steps")

                    # Re-run rule validation on repaired plan
                    rule_validation = self._validate_task_graph(
                        task_graph, scene, skill_library, safety_rules,
                        object_registry=object_registry, goal=requested_conditions(task_type, affordance_report),
                    )
                else:
                    print(f"[LLM Repair] status={repair_msg.status}")
                    human_msg = self.human.run(
                        context=repair_msg.human_request or {},
                        reason=repair_msg.current_context,
                    )
                    result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
                    result["halt_reason"] = "repair_failed"
                    result["validation_report"] = rule_validation
                    result["_failed_task_graph"] = task_graph.model_dump()
                    return result

        # Exceeded max retries
        print("[LLM Orchestrator] max retries exceeded")
        human_msg = self.human.ask(
            question="计划经过多次修复仍未通过安全检查，请人工介入。",
            options=["修改任务", "取消任务"],
            reason="超过最大重试次数。",
        )
        result = self._build_result(task_id, user_command, human_msg, task_type, risk_level)
        result["halt_reason"] = "max_retries_exceeded"
        result["validation_report"] = rule_validation
        result["_failed_task_graph"] = task_graph.model_dump()
        return result

    def _run_dryrun_validation(
        self,
        scene: HomeScene,
        task_graph: TaskGraph,
        affordance_report: dict,
        skill_library: dict,
        safety_rules: list,
        object_registry: dict,
        task_type: str,
        risk_level: str,
    ) -> tuple[dict, TaskGraph]:
        """Run SymbolicExecutor as a physical dry-run before committing to AI2-THOR.

        Catches logical errors (missing preconditions, unreachable objects, etc.)
        before the expensive AI2-THOR execution. If the dry-run fails, tries to
        repair the plan. Only returns when dry-run passes or repair is exhausted.

        Returns (dry_run_report_dict, possibly_repaired_task_graph).
        """
        from homeplan_agent.executors.symbolic_executor import SymbolicExecutor

        max_dryrun_attempts = 2
        current_graph = task_graph

        for dryrun_attempt in range(max_dryrun_attempts + 1):
            executor = SymbolicExecutor(scene)
            report = executor.execute_plan({
                "task_id": "dryrun",
                "affordance_report": affordance_report,
                "task_type": task_type,
                "user_command": "",
                "task_graph": current_graph.model_dump(),
            })

            print(f"[Dry-run] attempt={dryrun_attempt} "
                  f"success={report.success} goal_success={report.goal_success} "
                  f"steps={report.executed_steps}/{report.total_steps}")

            if report.success and report.goal_success:
                print("[Dry-run] Passed — plan is logically sound.")
                return {
                    "passed": True,
                    "attempts": dryrun_attempt + 1,
                    "execution_report": report.model_dump(),
                }, current_graph

            # Dry-run failed — try to repair
            if dryrun_attempt >= max_dryrun_attempts:
                print(f"[Dry-run] Max attempts ({max_dryrun_attempts + 1}) reached.")
                break

            dryrun_errors = []
            if report.failure_reason:
                dryrun_errors.append({
                    "error_type": report.failed_step_id or "dryrun_failure",
                    "step_id": report.failed_step_id or "",
                    "message": report.failure_reason,
                })
            # Also collect step-level errors
            for sr in report.step_results:
                if not sr.success:
                    dryrun_errors.append({
                        "error_type": sr.error_type or "step_failed",
                        "step_id": sr.step_id,
                        "message": sr.error_message or "Unknown step error",
                    })

            print(f"[Dry-run] Failed with {len(dryrun_errors)} error(s). Attempting repair...")
            if dryrun_errors:
                for err in dryrun_errors[:3]:
                    print(f"[Dry-run]   - {err.get('step_id')}: {err.get('message')}")

            # Feed dry-run errors to PlanRepairAgent
            valid_ids = list(object_registry.keys()) if object_registry else []
            repair_msg = self.repairer.run(
                task_graph=current_graph,
                validation_report={
                    "errors": dryrun_errors,
                    "valid_object_ids": valid_ids,
                    "source": "symbolic_dryrun",
                },
            )

            if repair_msg.status == "SUCCESS" and "task_graph" in repair_msg.output_payload:
                current_graph = TaskGraph.model_validate(repair_msg.output_payload["task_graph"])
                print(f"[Dry-run] Plan repaired: {len(current_graph.steps)} steps. "
                      f"Repairs: {repair_msg.output_payload.get('repairs_applied', [])}")

                # Re-validate the repaired plan
                rule_validation = self._validate_task_graph(
                    current_graph, scene, skill_library, safety_rules,
                    object_registry=object_registry, goal=requested_conditions(task_type, affordance_report),
                )
                if not rule_validation["success"]:
                    print(f"[Dry-run] Repaired plan still fails rule validation: "
                          f"{len(rule_validation['errors'])} errors")
                    break
            else:
                print(f"[Dry-run] Repair failed: {repair_msg.status}")
                break

        return {
            "passed": False,
            "attempts": dryrun_attempt + 1,
            "failure_reason": report.failure_reason or f"Dry-run failed after {dryrun_attempt + 1} attempts.",
        }, current_graph

    _TIDY_INTENT_HINTS = ["按习惯", "平时", "习惯", "收好", "收纳", "收起来", "整理", "收拾", "收杯子", "归位", "放回"]

    def _build_object_catalog(self) -> list[dict[str, Any]]:
        """从场景构建物品目录 (物品取自场景, 供偏好提取/语义映射)。

        优先场景记忆 (含 owner/类别), 否则从场景图节点提取。
        """
        if self._memory_manager is not None:
            catalog = self._memory_manager.get_object_catalog(self._scene_id)
            if catalog:
                return catalog
        graph = self._scene_graph
        if graph is None:
            return []
        return [
            {
                "object_id": n.node_id,
                "name": n.name,
                "category": (n.properties or {}).get("category", ""),
                "aliases": list(getattr(n, "aliases", []) or []) + [n.name],
                "node_type": n.node_type,
            }
            for n in graph.nodes
            if n.node_type not in ("robot", "room")
        ]

    def _identify_preference_decision_points(
        self,
        task_type: str,
        user_command: str,
        grounding_context: SceneGroundingContext | None,
    ) -> list[DecisionPoint]:
        """识别"需要选择收纳目的地"的决策点 (偏好检索接入点)。

        仅在"需要按习惯选择收纳位置"时触发:
        - tidy_up 任务 (目标不明确, 需按习惯)
        - 或指令含收纳意图 (按习惯/收纳/收拾...)
        端咖啡 (pick_and_place 目标明确) 不触发 → 不注入收纳偏好。
        """
        if grounding_context is None or self._memory_manager is None:
            return []
        if task_type != "tidy_up" and not any(h in user_command for h in self._TIDY_INTENT_HINTS):
            return []
        decision_points: list[DecisionPoint] = []
        for node in grounding_context.subgraph.source_candidates:
            owner = self._memory_manager.get_object_owner(self._scene_id, node.node_id)
            decision_points.append(DecisionPoint(
                decision_type="placement_target",
                object_id=node.node_id,
                category=node.properties.get("category", ""),
                owner=owner,
            ))
        return decision_points

    def _update_memory_after_task(self, final_output: dict) -> None:
        """任务结束后更新记忆: 成功计划/技能统计/失败经验(带错误分类)/场景状态。

        修复 v1 断链: exec_report 失败时先经 ErrorClassifier 分类再写入,
        使失败经验的 error_category 不再恒为 unknown。
        """
        if self._memory_updater is None:
            return
        exec_report = final_output.get("_execution_report")

        error_classifications = None
        if exec_report is not None and getattr(exec_report, "success", None) is False:
            try:
                failed_skill = ""
                failed_step_id = getattr(exec_report, "failed_step_id", "") or ""
                for sr in getattr(exec_report, "step_results", []) or []:
                    if getattr(sr, "step_id", "") == failed_step_id:
                        failed_skill = getattr(sr, "skill", "")
                        break
                ec = self._error_classifier.classify(
                    failure_reason=getattr(exec_report, "failure_reason", "") or "",
                    error_type="execution_failed",
                    failed_skill=failed_skill,
                )
                error_classifications = [ec.model_dump()]
            except Exception as e:
                print(f"[LLM Orchestrator] Error classification for memory failed: {e}")

        try:
            self._memory_updater.update_after_task(
                final_result=final_output,
                execution_report=exec_report,
                error_classifications=error_classifications,
                scene_graph=self._scene_graph,
            )
        except Exception as e:
            print(f"[LLM Orchestrator] Memory update failed: {e}")

        # 增量记忆判断: 规划路径/执行结果是否值得记入长期记忆 (小模型, KV-cache 友好)
        if self._memory_judge is not None and self._memory_judge.has_llm:
            try:
                from homeplan_agent.memory import JudgeEvent
                skills = final_output.get("final_skill_sequence", []) or []
                skill_str = " -> ".join(skills) if skills else "(无)"
                exec_success = getattr(exec_report, "success", None) if exec_report is not None else None
                plan_content = (f"任务完成: status={final_output.get('status', 'unknown')}, "
                                f"技能序列: {skill_str}, 执行成功={exec_success}")
                if exec_report is not None and getattr(exec_report, "success", None) is False:
                    plan_content += f", 失败原因={getattr(exec_report, 'failure_reason', '')}"
                decision = self._memory_judge.judge(
                    self._user_id, self._scene_id,
                    JudgeEvent(event_type="execution_result",
                               task_id=final_output.get("task_id", ""), content=plan_content),
                )
                if decision.worth_memory or decision.worth_preference:
                    print(f"[LLM Orchestrator] MemoryJudge(task-end): memory={decision.worth_memory} "
                          f"preference={decision.worth_preference}")
            except Exception as e:
                print(f"[LLM Orchestrator] MemoryJudge(task-end) failed: {e}")

    def _run_symbolic_execution(self, scene: HomeScene, final_output: dict) -> dict:
        from homeplan_agent.executors.symbolic_executor import SymbolicExecutor
        executor = SymbolicExecutor(scene)
        report = executor.execute_plan(final_output)

        print(f"[SymbolicExecutor] executed {report.executed_steps}/{report.total_steps} steps")
        print(f"[GoalChecker] goal_success={report.goal_success}")

        if not (report.success and report.goal_success):
            final_output["status"] = "HALT_FOR_HUMAN" if report.status == "HALT_FOR_HUMAN" else "FAILED"
            final_output["halt_reason"] = report.failure_reason or "symbolic_goal_not_reached"
            print(f"[SymbolicExecutor] failure_reason={report.failure_reason}")
            monitor_msg = self.monitor.run(execution_report=report)
            print(f"[LLM ExecutionMonitor] status={monitor_msg.status}")

            final_output["symbolic_execution"] = {
                "enabled": True,
                "success": report.success,
                "goal_success": report.goal_success,
                "execution_report": report.model_dump(),
                "execution_monitor": {
                    "status": monitor_msg.status,
                    "recommended_recovery": monitor_msg.output_payload.get("recommended_recovery", []),
                },
            }
        else:
            final_output["symbolic_execution"] = {
                "enabled": True,
                "success": report.success,
                "goal_success": report.goal_success,
            }

        final_output["_execution_report"] = report
        return final_output

    def _load_scene(self, path: str) -> HomeScene:
        raw = load_json(path)
        return HomeScene.model_validate(raw)

    def _load_skills(self, path: str) -> dict[str, SkillSpec]:
        raw = load_json(path)
        if isinstance(raw, list):
            return {item["skill"]: SkillSpec.model_validate(item) for item in raw}
        return {k: SkillSpec.model_validate(v) for k, v in raw.items()}

    def _load_safety(self, path: str) -> list[SafetyRule]:
        raw = load_json(path)
        return [SafetyRule.model_validate(item) for item in raw]

    def _build_result(
        self,
        task_id: str,
        user_command: str,
        msg: AgentMessage,
        task_type: str,
        risk_level: str,
    ) -> dict:
        return {
            "task_id": task_id,
            "user_command": user_command,
            "task_type": task_type,
            "risk_level": risk_level,
            "status": msg.status,
            "human_request": msg.human_request,
            "final_skill_sequence": [],
            "llm_driven": True,
        }
