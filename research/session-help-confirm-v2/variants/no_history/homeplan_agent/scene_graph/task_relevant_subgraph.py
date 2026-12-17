"""TaskRelevantSubgraphRetriever - hybrid rule-based retrieval of task-relevant subgraphs.

Inspired by EmbodiedRAG's 3D Scene Graph retrieval for embodied tasks.
Uses Chinese-to-AI2THOR type mapping, node properties, and edge relations
to find the most relevant nodes for a given task query.

No vector DB needed - pure rule-based scoring with graph traversal.
"""

from __future__ import annotations

import re
from typing import Any

from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph, SceneNode
from homeplan_agent.scene_graph.graph_resolver import CHINESE_TO_AI2THOR_TYPES
from homeplan_agent.schemas.scene_grounding import (
    RelevantNode,
    RelevantEdge,
    TaskRelevantSubgraph,
)


class TaskRelevantSubgraphRetriever:
    """Retrieves a task-relevant subgraph from a full HomeSceneGraph.

    Key principles:
    - Source candidates: objects/locations the robot should interact with FROM
    - Target candidates: receptacles/goal locations the robot should interact with TO
    - Context candidates: spatial references, obstacles, furniture
    - Robot context: always included
    - Safety-relevant nodes: always included
    - 1-hop spatial neighbors for each candidate to preserve spatial context
    """

    # Relevance scoring weights
    SCORE_NAME_MATCH = 5.0
    SCORE_CATEGORY_MATCH = 4.0
    SCORE_ROLE_FIT = 3.0  # pickupable for source, receptacle for target
    SCORE_VISIBLE = 2.0
    SCORE_REACHABLE = 2.0
    SCORE_EDGE_CONNECTED = 2.0
    SCORE_DANGEROUS = -3.0

    DANGEROUS_CATEGORIES = {"Knife", "Scissors", "PowerStrip", "Candle", "Lighter"}

    def __init__(self, graph: HomeSceneGraph, llm_client: Any | None = None):
        self.graph = graph
        self._llm = llm_client

    def retrieve(
        self,
        task_query: str,
        task_type: str = "unknown",
        source_hints: list[str] | None = None,
        target_hints: list[str] | None = None,
    ) -> TaskRelevantSubgraph:
        """Retrieve the task-relevant subgraph.

        Args:
            task_query: The user's command in natural language
            task_type: Task classification (pick_and_place, search, tidy_up, etc.)
            source_hints: Optional extraction hints for source objects
            target_hints: Optional extraction hints for target objects
        """
        # Ensure hints are lists
        if source_hints is None:
            source_hints = []
        if target_hints is None:
            target_hints = []

        # LLM-based semantic pre-filter: narrow down relevant nodes first
        prefiltered_ids: set[str] | None = None
        if self._llm is not None:
            try:
                prefiltered_ids = self._llm_prefilter(task_query)
            except Exception:
                prefiltered_ids = None  # Fall back to full scoring

        # Try to extract source/target from task_query
        extracted_source, extracted_target = self._extract_source_target(task_query)
        all_source_keywords = source_hints + extracted_source
        all_target_keywords = target_hints + extracted_target

        # Score all nodes for source and target relevance
        robot_id = self._robot_id()
        node_scores: dict[str, tuple[float, list[str]]] = {}

        for node in self.graph.nodes:
            # Skip nodes excluded by LLM pre-filter
            if prefiltered_ids is not None and node.node_id not in prefiltered_ids:
                continue
            score, reasons = self._score_node(
                node, task_query, all_source_keywords, all_target_keywords
            )
            if score > 0 or reasons:
                node_scores[node.node_id] = (score, reasons)

        # Classify nodes
        source_candidates: list[RelevantNode] = []
        target_candidates: list[RelevantNode] = []
        context_candidates: list[RelevantNode] = []

        for node in self.graph.nodes:
            if node.node_id not in node_scores:
                continue
            score, reasons = node_scores[node.node_id]
            rel_node = self._to_relevant_node(node, score, reasons)

            is_source = self._is_source_candidate(node, all_source_keywords, reasons)
            is_target = self._is_target_candidate(node, all_target_keywords, reasons)

            if is_source and is_target:
                # Ambiguous - could be either
                rel_node.relevance_reasons.append("ambiguous_source_target")
                source_candidates.append(rel_node)
                target_candidates.append(rel_node)
            elif is_source:
                source_candidates.append(rel_node)
            elif is_target:
                target_candidates.append(rel_node)
            else:
                context_candidates.append(rel_node)

        # Expand with 1-hop spatial neighbors
        self._expand_1hop(source_candidates, robot_id)
        self._expand_1hop(target_candidates, robot_id)

        # Robot context
        robot_node = self._build_robot_relevant_node(robot_id)

        # Safety nodes
        safety_nodes = self._collect_safety_nodes()

        # Relevant edges
        relevant_edges = self._collect_relevant_edges(
            source_candidates, target_candidates, context_candidates, robot_node, safety_nodes
        )

        # Detect ambiguities and missing info
        ambiguity_flags = self._detect_ambiguities(source_candidates, target_candidates, task_query)
        missing_info = self._detect_missing_information(source_candidates, target_candidates)

        # Grounding confidence
        grounding_confidence = self._compute_confidence(
            source_candidates, target_candidates, ambiguity_flags, missing_info
        )

        return TaskRelevantSubgraph(
            scene_id=self.graph.scene_id,
            task_query=task_query,
            task_type=task_type,
            source_candidates=source_candidates,
            target_candidates=target_candidates,
            context_candidates=context_candidates,
            robot_node=robot_node,
            robot_edges=[],  # Populated by collect_relevant_edges
            safety_nodes=safety_nodes,
            relevant_edges=relevant_edges,
            ambiguity_flags=ambiguity_flags,
            missing_information=missing_info,
            grounding_confidence=grounding_confidence,
        )

    def _llm_prefilter(self, task_query: str) -> set[str]:
        """Use LLM to semantically pre-filter relevant node IDs from the scene graph.

        Sends the task query + all node names/categories/aliases to the LLM,
        which returns a filtered set of relevant node IDs. The rule-based scorer
        then only runs on this filtered subset.

        Falls back gracefully: empty result or error → all nodes pass through.
        """
        if self._llm is None:
            return set()

        # Build a compact node catalog
        node_entries: list[str] = []
        for node in self.graph.nodes:
            if node.node_type == "robot":
                continue
            props = node.properties
            attrs = []
            if props.get("pickupable"):
                attrs.append("可抓取")
            if props.get("receptacle"):
                attrs.append("可放置")
            if props.get("openable"):
                attrs.append("可打开")
            alias_str = f" 别名={','.join(node.aliases)}" if node.aliases else ""
            node_entries.append(
                f"{node.node_id} | {node.name} | 类别={props.get('category', '?')} "
                f"| {', '.join(attrs)}{alias_str}"
            )

        catalog_text = "\n".join(node_entries)

        system_prompt = (
            "你是一个具身智能场景理解专家。根据用户任务指令，从场景物体列表中选择与任务相关的物体ID。\n"
            "输出纯JSON：{\"relevant_ids\": [\"id1\", \"id2\", ...], \"reasoning\": \"选择理由\"}\n"
            "原则：只选择与任务直接相关的物体（源物体、目标位置、中间容器、障碍物），忽略无关物体。"
        )
        user_prompt = (
            f"## 用户任务\n{task_query}\n\n"
            f"## 场景物体列表\n{catalog_text}"
        )

        try:
            raw = self._llm.chat(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.1,
                max_tokens=1024,
            )
            import json
            data = json.loads(raw) if isinstance(raw, str) else raw
            ids = data.get("relevant_ids", [])
            if ids:
                return set(ids)
        except Exception:
            pass

        return set()

    def _score_node(
        self,
        node: SceneNode,
        task_query: str,
        source_keywords: list[str],
        target_keywords: list[str],
    ) -> tuple[float, list[str]]:
        """Score a node's relevance to the task query."""
        score = 0.0
        reasons: list[str] = []

        # 1. Name match against query and keywords
        all_keywords = [task_query] + source_keywords + target_keywords
        for kw in all_keywords:
            if not kw:
                continue
            if kw in node.name or node.name in kw:
                score += self.SCORE_NAME_MATCH
                reasons.append(f"name_match({kw})")
                break

        # 2. Category match via Chinese mapping (exact key or substring)
        category = node.properties.get("category", "")
        for kw in all_keywords:
            if not kw:
                continue
            ai2thor_types = CHINESE_TO_AI2THOR_TYPES.get(kw, [])
            if not ai2thor_types:
                # Try substring match: check if any mapping key is in kw or vice versa
                for cn_key, cn_types in CHINESE_TO_AI2THOR_TYPES.items():
                    if cn_key in kw or kw in cn_key:
                        ai2thor_types = cn_types
                        break
            if category in ai2thor_types:
                score += self.SCORE_CATEGORY_MATCH
                reasons.append(f"category_match({kw}→{category})")
                break

        # 3. Alias match
        for alias in node.aliases:
            for kw in all_keywords:
                if not kw:
                    continue
                if kw in alias or alias in kw:
                    score += self.SCORE_NAME_MATCH * 0.8
                    reasons.append(f"alias_match({kw}↔{alias})")
                    break

        # 4. Role fit
        is_pickupable = node.properties.get("pickupable", False)
        is_receptacle = node.properties.get("receptacle", False)

        if is_pickupable and any(kw in task_query for kw in ["拿", "取", "抓", "移动", "搬", "grasp", "pick"]):
            score += self.SCORE_ROLE_FIT
            reasons.append("role_fit(pickupable_for_pick_task)")

        if is_receptacle and any(kw in task_query for kw in ["放", "到", "上", "里", "place", "put"]):
            score += self.SCORE_ROLE_FIT
            reasons.append("role_fit(receptacle_for_place_task)")

        # 5. Visibility and reachability
        if node.properties.get("visible", False):
            score += self.SCORE_VISIBLE
            reasons.append("visible")

        robot_id = self._robot_id()
        if robot_id and self.graph.has_edge(robot_id, "reachable", node.node_id):
            score += self.SCORE_REACHABLE
            reasons.append("reachable")

        # 6. Dangerous penalty
        if category in self.DANGEROUS_CATEGORIES:
            score += self.SCORE_DANGEROUS
            reasons.append(f"dangerous({category})")

        # 7. Edge-connected to query-relevant nodes
        if any(
            e.source == node.node_id or e.target == node.node_id
            for e in self.graph.edges
            if e.relation in ("on", "inside", "contains")
        ):
            score += self.SCORE_EDGE_CONNECTED * 0.5
            reasons.append("spatially_connected")

        return score, reasons

    def _is_source_candidate(
        self, node: SceneNode, source_keywords: list[str], reasons: list[str]
    ) -> bool:
        """Determine if a node is a likely source (thing to pick up/interact with)."""
        is_pickupable = node.properties.get("pickupable", False)
        has_name_match = any("name_match" in r for r in reasons)
        has_category_match = any("category_match" in r for r in reasons)

        # Pickupable objects are strong source candidates
        if is_pickupable and (has_name_match or has_category_match):
            return True

        # Explicit source keywords in node
        for kw in source_keywords:
            if kw and (kw in node.name or kw in str(node.aliases)):
                return True

        return False

    def _is_target_candidate(
        self, node: SceneNode, target_keywords: list[str], reasons: list[str]
    ) -> bool:
        """Determine if a node is a likely target (place to go/receptacle)."""
        is_receptacle = node.properties.get("receptacle", False)
        has_role_fit = any("role_fit(receptacle" in r for r in reasons)
        has_name_match = any("name_match" in r for r in reasons)

        # Receptacle nodes are strong target candidates
        if is_receptacle and (has_name_match or has_role_fit):
            return True

        # Explicit target keywords in node
        for kw in target_keywords:
            if kw and (kw in node.name or kw in str(node.aliases)):
                return True

        return False

    def _expand_1hop(self, candidates: list[RelevantNode], robot_id: str) -> None:
        """Add 1-hop spatial neighbors for each candidate."""
        existing_ids = {n.node_id for n in candidates}
        new_nodes: list[RelevantNode] = []

        for candidate in list(candidates):
            for edge in self.graph.edges:
                if edge.source == candidate.node_id and edge.target not in existing_ids:
                    neighbor = self.graph.get_node(edge.target)
                    if neighbor:
                        rel_node = self._to_relevant_node(neighbor, 1.0, [f"1hop_from({candidate.node_id})"])
                        new_nodes.append(rel_node)
                        existing_ids.add(neighbor.node_id)
                elif edge.target == candidate.node_id and edge.source not in existing_ids:
                    neighbor = self.graph.get_node(edge.source)
                    if neighbor:
                        rel_node = self._to_relevant_node(neighbor, 1.0, [f"1hop_from({candidate.node_id})"])
                        new_nodes.append(rel_node)
                        existing_ids.add(neighbor.node_id)

        candidates.extend(new_nodes)

    def _build_robot_relevant_node(self, robot_id: str) -> RelevantNode | None:
        """Build a RelevantNode for the robot."""
        robot = self.graph.get_robot_node()
        if robot is None:
            return None
        return self._to_relevant_node(robot, 100.0, ["always_include(robot)"])

    def _collect_safety_nodes(self) -> list[RelevantNode]:
        """Collect safety-relevant nodes (dangerous objects, blocked areas)."""
        safety_nodes: list[RelevantNode] = []
        for node in self.graph.nodes:
            category = node.properties.get("category", "")
            if category in self.DANGEROUS_CATEGORIES:
                safety_nodes.append(
                    self._to_relevant_node(node, 100.0, ["always_include(dangerous)"])
                )
            # Nodes with unsafe_near edges
            if any(
                e.relation == "unsafe_near" and (e.source == node.node_id or e.target == node.node_id)
                for e in self.graph.edges
            ):
                if node.node_id not in {n.node_id for n in safety_nodes}:
                    safety_nodes.append(
                        self._to_relevant_node(node, 100.0, ["always_include(unsafe_near)"])
                    )
        return safety_nodes

    def _collect_relevant_edges(
        self,
        source_candidates: list[RelevantNode],
        target_candidates: list[RelevantNode],
        context_candidates: list[RelevantNode],
        robot_node: RelevantNode | None,
        safety_nodes: list[RelevantNode],
    ) -> list[RelevantEdge]:
        """Collect edges that connect any relevant nodes."""
        relevant_ids: set[str] = set()
        for node in source_candidates + target_candidates + context_candidates + safety_nodes:
            relevant_ids.add(node.node_id)
        if robot_node:
            relevant_ids.add(robot_node.node_id)

        edges: list[RelevantEdge] = []
        for edge in self.graph.edges:
            if edge.source in relevant_ids or edge.target in relevant_ids:
                edges.append(RelevantEdge(
                    source=edge.source,
                    relation=edge.relation,
                    target=edge.target,
                    properties=edge.properties,
                    relevance_score=1.0,
                ))
        return edges

    def _detect_ambiguities(
        self,
        source_candidates: list[RelevantNode],
        target_candidates: list[RelevantNode],
        task_query: str,
    ) -> list[str]:
        """Detect ambiguous situations needing human clarification."""
        flags: list[str] = []
        if len(source_candidates) > 3:
            flags.append(f"Multiple source candidates ({len(source_candidates)}): "
                         f"{[n.name for n in source_candidates[:5]]}")
        if len(target_candidates) > 3:
            flags.append(f"Multiple target candidates ({len(target_candidates)}): "
                         f"{[n.name for n in target_candidates[:5]]}")
        if not source_candidates and any(kw in task_query for kw in ["拿", "取", "抓", "移动", "搬", "grasp", "pick"]):
            flags.append("No source candidates found for pickup task")
        if not target_candidates and any(kw in task_query for kw in ["放", "到", "place", "put"]):
            flags.append("No target candidates found for place task")
        return flags

    def _detect_missing_information(
        self,
        source_candidates: list[RelevantNode],
        target_candidates: list[RelevantNode],
    ) -> list[str]:
        """Detect missing information that may affect planning."""
        missing: list[str] = []
        for node in source_candidates + target_candidates:
            # Unknown liquid state for containers
            liquid = node.properties.get("contains_liquid")
            if liquid == "unknown" or (node.properties.get("can_fill_with_liquid") and liquid is None):
                missing.append(f"Unknown liquid state for {node.name} ({node.node_id})")
            # Unknown open state for openable objects
            if node.properties.get("openable") and "opened" not in node.properties:
                missing.append(f"Unknown open state for {node.name} ({node.node_id})")
        return missing

    def _compute_confidence(
        self,
        source_candidates: list[RelevantNode],
        target_candidates: list[RelevantNode],
        ambiguity_flags: list[str],
        missing_info: list[str],
    ) -> float:
        """Compute overall grounding confidence."""
        confidence = 0.8  # Base confidence
        if not source_candidates and not target_candidates:
            confidence -= 0.4
        if ambiguity_flags:
            confidence -= 0.1 * len(ambiguity_flags)
        if missing_info:
            confidence -= 0.05 * len(missing_info)
        return max(0.0, min(1.0, confidence))

    def _extract_source_target(self, task_query: str) -> tuple[list[str], list[str]]:
        """Extract source and target keywords from task query using simple heuristics."""
        source: list[str] = []
        target: list[str] = []

        # Pre-cleaning: strip locative prefixes for source extraction
        cleaned = task_query
        # Remove "从 X 中/里" prefix patterns
        cleaned = re.sub(r'从.*?[中里]', '', cleaned)

        # Pattern: "把 X 放到 Y" / "拿 X 到 Y" / "移动 X 到 Y" / "拿出 X"
        for pattern in ["把", "拿", "移动", "搬", "取"]:
            if pattern in task_query:
                idx = task_query.find(pattern)
                rest = task_query[idx + 1:]
                # Also handle "拿出" -> strip "出"
                if rest.startswith("出"):
                    rest = rest[1:]
                for sep in ["放到", "拿到", "到", "放在", "放入"]:
                    if sep in rest:
                        parts = rest.split(sep, 1)
                        src_part = parts[0].strip()
                        tgt_part = parts[1].strip() if len(parts) > 1 else ""
                        if src_part:
                            source.append(src_part)
                        if tgt_part:
                            # Strip trailing locative suffixes
                            for suffix in ["里", "上", "中", "内"]:
                                if tgt_part.endswith(suffix):
                                    tgt_part = tgt_part[:-1]
                            target.append(tgt_part)
                        break
                break

        # Use cleaned query for source fallback
        if not source and cleaned != task_query:
            # Extract source from cleaned version: "拿出鸡蛋放到桌台上" → src: 鸡蛋
            for pattern in ["把", "拿", "移动", "搬", "取"]:
                if pattern in cleaned:
                    idx = cleaned.find(pattern)
                    rest = cleaned[idx + 1:]
                    if rest.startswith("出"):
                        rest = rest[1:]
                    for sep in ["放到", "拿到", "到", "放在", "放入"]:
                        if sep in rest:
                            src_part = rest.split(sep, 1)[0].strip()
                            if src_part:
                                source.append(src_part)
                            break
                    break

        # Pattern: "put X on/into Y" / "move X to Y"
        for pattern in ["put ", "move ", "pick "]:
            low = task_query.lower()
            if pattern in low:
                idx = low.find(pattern)
                rest = task_query[idx + len(pattern):]
                for sep in [" on ", " into ", " to ", " onto "]:
                    if sep in rest:
                        parts = rest.split(sep, 1)
                        if parts[0].strip():
                            source.append(parts[0].strip())
                        if len(parts) > 1 and parts[1].strip():
                            target.append(parts[1].strip())
                        break
                break

        return source, target

    @staticmethod
    def _robot_id() -> str:
        return "robot_001"

    @staticmethod
    def _to_relevant_node(node: SceneNode, score: float, reasons: list[str]) -> RelevantNode:
        return RelevantNode(
            node_id=node.node_id,
            node_type=node.node_type,
            name=node.name,
            aliases=list(node.aliases),
            properties=dict(node.properties),
            relevance_score=score,
            relevance_reasons=list(reasons),
        )
