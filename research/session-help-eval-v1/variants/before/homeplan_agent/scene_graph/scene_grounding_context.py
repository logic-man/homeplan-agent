"""SceneGroundingContextBuilder - builds the full grounding context for the Planner.

Converts a TaskRelevantSubgraph into a structured SceneGroundingContext
that includes human-readable summaries for prompt injection.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from homeplan_agent.schemas.scene_grounding import (
    SceneGroundingContext,
    TaskRelevantSubgraph,
)


class SceneGroundingContextBuilder:
    """Builds a SceneGroundingContext from a TaskRelevantSubgraph.

    The output is the ONLY structured environment input the Planner receives.
    Planner must refuse to run without this context.
    """

    def build(
        self,
        subgraph: TaskRelevantSubgraph,
        grounding_method: str = "hybrid_rule",
        skill_library: dict[str, Any] | None = None,
        safety_rules: list[Any] | None = None,
        memory_context: dict[str, Any] | None = None,
        scene_interpretation: dict[str, Any] | None = None,
    ) -> SceneGroundingContext:
        """Build the full grounding context from a task-relevant subgraph.

        Optionally enriches the context with:
        - skill_library: dict of skill_name -> SkillSpec or dict
        - safety_rules: list of SafetyRule objects
        - memory_context: user preferences, past experiences from MemoryManager
        - scene_interpretation: dict output from SceneInterpreter agent
        """
        return SceneGroundingContext(
            subgraph=subgraph,
            source_summary=self._build_source_summary(subgraph),
            target_summary=self._build_target_summary(subgraph),
            robot_summary=self._build_robot_summary(subgraph),
            safety_summary=self._build_safety_summary(subgraph),
            grounding_method=grounding_method,  # type: ignore[arg-type]
            grounding_timestamp=datetime.now(timezone.utc).isoformat(),
            skill_summary=self._build_skill_summary(skill_library, subgraph.task_type),
            safety_rule_summary=self._build_rule_summary(safety_rules, subgraph.task_type),
            memory_summary=self._build_memory_summary(memory_context, subgraph),
            interpretation=scene_interpretation,
        )

    def _build_source_summary(self, subgraph: TaskRelevantSubgraph) -> str:
        """Human-readable summary of source candidates."""
        if not subgraph.source_candidates:
            return "无源候选物体。"
        lines = [f"源候选物体 ({len(subgraph.source_candidates)} 个):"]
        for node in subgraph.source_candidates:
            props = node.properties
            attrs = []
            if props.get("pickupable"):
                attrs.append("可抓取")
            if props.get("visible"):
                attrs.append("可见")
            if props.get("receptacle"):
                attrs.append("容器")
            attr_str = ", ".join(attrs) if attrs else ""
            lines.append(
                f"  - {node.node_id}: {node.name} "
                f"(类别={props.get('category', '未知')}, {attr_str}) "
                f"[score={node.relevance_score:.1f}]"
            )
        return "\n".join(lines)

    def _build_target_summary(self, subgraph: TaskRelevantSubgraph) -> str:
        """Human-readable summary of target candidates."""
        if not subgraph.target_candidates:
            return "无目标候选物体/位置。"
        lines = [f"目标候选 ({len(subgraph.target_candidates)} 个):"]
        for node in subgraph.target_candidates:
            props = node.properties
            attrs = []
            if props.get("receptacle"):
                attrs.append("可放置")
            if props.get("visible"):
                attrs.append("可见")
            if props.get("openable"):
                state = "已开" if props.get("opened") else "已关"
                attrs.append(f"可开合({state})")
            attr_str = ", ".join(attrs) if attrs else ""
            lines.append(
                f"  - {node.node_id}: {node.name} "
                f"(类别={props.get('category', '未知')}, {attr_str}) "
                f"[score={node.relevance_score:.1f}]"
            )
        return "\n".join(lines)

    def _build_robot_summary(self, subgraph: TaskRelevantSubgraph) -> str:
        """Human-readable summary of robot state."""
        if subgraph.robot_node is None:
            return "机器人状态未知。"
        r = subgraph.robot_node
        props = r.properties
        holding = props.get("holding") or "无"
        pos = props.get("position", {})
        skills = props.get("available_skills", [])
        return (
            f"机器人: {r.node_id}\n"
            f"  手中持有: {holding}\n"
            f"  可用技能: {', '.join(skills) if skills else '未知'}\n"
            f"  位置: x={pos.get('x', '?')}, y={pos.get('y', '?')}, z={pos.get('z', '?')}"
        )

    def _build_safety_summary(self, subgraph: TaskRelevantSubgraph) -> str:
        """Human-readable summary of safety context."""
        parts: list[str] = []
        if subgraph.safety_nodes:
            parts.append("安全相关物体:")
            for node in subgraph.safety_nodes:
                cat = node.properties.get("category", "未知")
                parts.append(f"  - {node.node_id}: {node.name} (类别={cat})")
        if subgraph.ambiguity_flags:
            parts.append("歧义警告:")
            for flag in subgraph.ambiguity_flags:
                parts.append(f"  - {flag}")
        if subgraph.missing_information:
            parts.append("缺失信息:")
            for info in subgraph.missing_information:
                parts.append(f"  - {info}")
        if not parts:
            return "无安全警告。"
        return "\n".join(parts)

    def _build_skill_summary(self, skill_library: dict[str, Any] | None, task_type: str) -> str:
        """Build a summary of task-relevant skills."""
        if not skill_library:
            return ""
        relevant_skills = [
            "navigate", "scan_area", "detect_object", "inspect_object",
            "approach", "grasp", "place", "open", "close",
            "ask_human", "wait", "tidy",
        ]
        lines = ["可用技能:"]
        for skill_name in relevant_skills:
            if skill_name in skill_library:
                skill = skill_library[skill_name]
                desc = skill if isinstance(skill, str) else (
                    getattr(skill, 'description', '') or
                    getattr(skill, 'name', skill_name)
                )
                lines.append(f"  - {skill_name}: {desc}")
        return "\n".join(lines) if len(lines) > 1 else ""

    def _build_rule_summary(self, safety_rules: list[Any] | None, task_type: str) -> str:
        """Build a summary of applicable safety rules."""
        if not safety_rules:
            return ""
        lines = ["安全规则:"]
        for i, rule in enumerate(safety_rules):
            rule_name = getattr(rule, 'rule_id', '') or getattr(rule, 'name', f'规则{i+1}')
            rule_desc = getattr(rule, 'description', '') or str(rule)
            lines.append(f"  - [{rule_name}] {rule_desc}")
        return "\n".join(lines) if len(lines) > 1 else ""

    def _build_memory_summary(
        self,
        memory_context: dict[str, Any] | None,
        subgraph: TaskRelevantSubgraph,
    ) -> str:
        """Build a summary of relevant past experiences and preferences.

        Includes:
        - User preferences (e.g., preferred placement locations)
        - Similar successful plan templates (skill sequence hints)
        - Failure patterns to avoid
        - Stable object positions
        """
        if not memory_context:
            return ""
        lines = ["历史经验与偏好:"]

        # 结构化偏好解析结果 (PreferenceResolver 固定格式, 优先展示)
        pref_summary = memory_context.get("preference_summary")
        if pref_summary:
            lines.append(pref_summary)

        # Preferences
        prefs = memory_context.get("preferences", [])
        for pref in prefs:
            desc = getattr(pref, 'description', '') if not isinstance(pref, dict) else pref.get('description', '')
            if desc:
                lines.append(f"  - 偏好: {desc}")

        # Similar successful plan (skill sequence as reference)
        similar_plan = memory_context.get("similar_plan")
        if similar_plan:
            if isinstance(similar_plan, dict):
                skill_seq = similar_plan.get("skill_sequence", [])
                goal = similar_plan.get("goal_description", "")
                success_count = similar_plan.get("success_count", 1)
                if skill_seq:
                    seq_str = " -> ".join(skill_seq)
                    lines.append(f"  - 参考计划 (成功{success_count}次): {goal}")
                    lines.append(f"    步骤序列: {seq_str}")
                    lines.append("    注意: 这仅供参考，需要根据当前场景接地上下文调整所有 object_id")

        # Stable positions
        positions = memory_context.get("stable_positions", {})
        if positions:
            for obj_id, pos in positions.items():
                if isinstance(pos, dict):
                    lines.append(f"  - {obj_id} 上次位于: {pos.get('receptacle_id', '未知')}")

        # Failure patterns (what to avoid)
        failure_patterns = memory_context.get("failure_patterns", [])
        if failure_patterns:
            lines.append("  失败经验 (应避免):")
            for fp in failure_patterns[:3]:
                fp_skill = fp.get("failed_step_skill", "") if isinstance(fp, dict) else getattr(fp, 'failed_step_skill', '')
                fp_reason = fp.get("failure_reason", "") if isinstance(fp, dict) else getattr(fp, 'failure_reason', '')
                fp_recovery = fp.get("recovery_strategy", "") if isinstance(fp, dict) else getattr(fp, 'recovery_strategy', '')
                if fp_skill:
                    info = f"技能={fp_skill}"
                    if fp_reason:
                        info += f", 原因={fp_reason}"
                    if fp_recovery:
                        info += f", 恢复策略={fp_recovery}"
                    lines.append(f"    - {info}")

        return "\n".join(lines) if len(lines) > 1 else ""
