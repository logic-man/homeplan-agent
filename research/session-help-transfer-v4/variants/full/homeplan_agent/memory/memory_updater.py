"""MemoryUpdater - runs after task completion / re-check to update persistent memory.

v2.0 更新链路 (全部带 user_id / scene_id 归属):
- 成功计划模板 + 技能使用统计 (来自最终结果)
- 失败经验 (带错误分类, 修复 v1 恒为 unknown 的断链)
- 人类反馈 + 从反馈中抽取用户偏好 (修复 v1 偏好永远写不进去的断链)
- 场景与物体状态记忆:
    * update_scene_from_graph: 动作结束 (action_end) / 主动复查 (active_recheck) /
      初始构建 (scene_graph_build) 时更新稳定ID物体状态与关系表
"""

from __future__ import annotations

import re
from typing import Any

from homeplan_agent.memory.memory_manager import MemoryManager, _make_id, _utc_now
from homeplan_agent.runtime.failure_memory import summarize_failure
from homeplan_agent.schemas.memory_schema import (
    SuccessfulPlanTemplate,
    FailureExperience,
    HumanFeedbackEntry,
    UserPreferenceEntry,
)

# 主动复查类技能: 这些步骤执行后应刷新物体状态记忆
RECHECK_SKILLS = {"inspect_object", "scan_area", "detect_object"}

# 偏好抽取的启发式规则 (无需 LLM): 关键词 → 类别
_PREFERENCE_RULES: list[tuple[str, str, str]] = [
    (r"不要|别|避免|禁止|不许", "prohibition", "用户明确禁止的操作"),
    (r"喜欢|偏好|习惯|更愿意|希望", "preference", "用户表达的显式偏好"),
    (r"总是|每次|一律|固定", "routine", "用户的固定习惯"),
    (r"危险|小心|安全|烫|易碎", "safety_threshold", "用户的安全阈值"),
    (r"放到|放在|收进|归位|整理", "object_placement", "用户的物品摆放偏好"),
]


class MemoryUpdater:
    """Runs after task completion to update the persistent memory store.

    Examines execution results and updates:
    - Successful plan templates + skill usage stats
    - Failure experiences with error classifications
    - Stable object positions / scene memory
    - Human feedback → user preferences
    """

    def __init__(self, memory_manager: MemoryManager, user_id: str = "default", scene_id: str = "default"):
        self._memory = memory_manager
        self._user_id = user_id
        self._scene_id = scene_id

    # ---- 上下文 (由编排器在任务开始时设置) ----

    def set_context(self, user_id: str | None = None, scene_id: str | None = None) -> None:
        if user_id is not None:
            self._user_id = user_id
            # 触碰用户桶, 记录活跃时间
            self._memory.get_user_memory(user_id, create=True)
        if scene_id is not None:
            self._scene_id = scene_id

    @property
    def user_id(self) -> str:
        return self._user_id

    @property
    def scene_id(self) -> str:
        return self._scene_id

    def update_after_task(
        self,
        final_result: dict[str, Any],
        execution_report: Any = None,
        error_classifications: list[dict[str, Any]] | None = None,
        human_feedback: dict[str, Any] | list[dict[str, Any]] | None = None,
        scene_graph: Any = None,
        record_plan: bool = True,
    ) -> dict[str, int]:
        """Main entry point: analyze task result and update memory.

        human_feedback: 单条 {"type", "description", "affected_plan"} 或多条列表 —
            每条都会被记录, 并尝试抽取为用户偏好。
        scene_graph: 任务结束时的最终场景图 (HomeSceneGraph), 用于 action_end 更新。
        record_plan: False 时跳过成功计划/技能统计记录 (避免规划阶段与执行阶段重复计数)。
        Returns a summary dict with counts of what was added/updated.
        """
        summary: dict[str, int] = {
            "preferences_added": 0,
            "plans_recorded": 0,
            "failures_recorded": 0,
            "feedback_recorded": 0,
            "skills_marked": 0,
            "scene_objects_updated": 0,
            "scene_relations": 0,
            "entries_pruned": 0,
        }

        task_id = final_result.get("task_id", "unknown")
        task_type = final_result.get("task_type", "unknown")
        status = final_result.get("status", "unknown")

        # 1. Record successful plan template + skill usage stats
        if status == "SUCCESS" and record_plan:
            self._record_successful_plan(final_result)
            summary["plans_recorded"] = 1
            used_skills = final_result.get("final_skill_sequence", []) or []
            before = sum(d.use_count for d in self._memory.get_skill_registry().values())
            self._memory.mark_skills_used(used_skills)
            after = sum(d.use_count for d in self._memory.get_skill_registry().values())
            summary["skills_marked"] = after - before

        # 2. Record failure experiences (带错误分类)
        report_success = getattr(execution_report, "success", None)
        if execution_report is not None and report_success is False:
            self._record_failure(
                task_id, task_type, execution_report, error_classifications or []
            )
            summary["failures_recorded"] = 1

        # 3. Record human feedback + extract preference (修复断链)
        feedbacks: list[dict[str, Any]] = []
        if isinstance(human_feedback, dict):
            feedbacks = [human_feedback]
        elif isinstance(human_feedback, list):
            feedbacks = [fb for fb in human_feedback if isinstance(fb, dict)]
        for feedback in feedbacks:
            if not (feedback or {}).get("description"):
                continue
            self._record_feedback(task_id, feedback)
            summary["feedback_recorded"] += 1
            if feedback.get("scope") != "task" and self._maybe_record_preference(task_type, feedback):
                summary["preferences_added"] += 1

        # 4. Scene memory update from final scene graph (action_end)
        if scene_graph is not None:
            stats = self.update_scene_from_graph(scene_graph, source="action_end")
            summary["scene_objects_updated"] = (
                stats.get("objects_new", 0) + stats.get("objects_updated", 0)
            )
            summary["scene_relations"] = stats.get("relations", 0)

        # 5. Prune old entries + persist
        summary["entries_pruned"] = self._memory.prune()
        self._memory.save()

        return summary

    # ---- 场景记忆更新 (动作结束 / 主动复查 / 初始构建) ----

    def update_scene_from_graph(
        self, graph: Any, source: str = "action_end", home_id: str = "",
        scene_key: str | None = None,
    ) -> dict[str, int]:
        """将场景图观测写入场景记忆。

        source:
        - "action_end":        动作/任务结束后刷新
        - "active_recheck":    主动复查 (inspect_object / scan_area 等步骤后)
        - "scene_graph_build": 初始场景图构建
        scene_key: 记忆桶键 (缺省 graph.scene_id)。规划/执行阶段场景标识不一致时
                   传统一的 home_id 以合并为同一场景桶。
        """
        stats = self._memory.update_scene_memory(
            graph, source=source, home_id=home_id, scene_key=scene_key)
        self._memory.save()
        print(f"[MemoryUpdater] Scene memory ({source}) scene={self._scene_id}: "
              f"new={stats.get('objects_new', 0)} updated={stats.get('objects_updated', 0)} "
              f"relations={stats.get('relations', 0)}")
        return stats

    def update_scene_after_recheck(self, graph: Any, home_id: str = "") -> dict[str, int]:
        """主动复查物体状态后的更新入口。"""
        return self.update_scene_from_graph(graph, source="active_recheck", home_id=home_id)

    @staticmethod
    def contains_recheck_steps(execution_report: Any) -> bool:
        """执行报告中是否包含主动复查类步骤 (inspect_object/scan_area/detect_object)。"""
        for sr in getattr(execution_report, "step_results", []) or []:
            if getattr(sr, "skill", "") in RECHECK_SKILLS:
                return True
        return False

    # ---- Private record methods ----

    def _record_successful_plan(self, final_result: dict[str, Any]) -> None:
        task_type = final_result.get("task_type", "unknown")
        goal = final_result.get("goal", final_result.get("user_command", ""))
        steps = final_result.get("final_skill_sequence", [])
        skill_sequence = steps if isinstance(steps, list) else [
            s.get("skill", "") for s in steps if isinstance(s, dict)
        ]

        template = SuccessfulPlanTemplate(
            template_id=_make_id("tmpl"),
            user_id=self._user_id,
            task_type=task_type,
            goal_description=goal,
            skill_sequence=skill_sequence,
            scene_id=self._scene_id,
            last_success_at=_utc_now(),
        )
        self._memory.add_successful_plan(self._user_id, template)

    def _record_failure(
        self,
        task_id: str,
        task_type: str,
        execution_report: Any,
        error_classifications: list[dict[str, Any]],
    ) -> None:
        failed_step_id = getattr(execution_report, 'failed_step_id', None) or ""
        failure_reason = getattr(execution_report, 'failure_reason', None) or ""

        step_results = getattr(execution_report, "step_results", [])
        step = next((s for s in step_results if s.step_id == failed_step_id), None)
        if step is None:
            step = next((s for s in step_results if not s.success), None)
        observed_category, detailed_reason, details, prevention = summarize_failure(execution_report, step)

        # Use error classification if available
        if error_classifications:
            ec = error_classifications[0]
            category = ec.get("category", "unknown")
            strategy = ec.get("recovery_strategy", "")
        else:
            # 自行分类兜底 (修复 v1 恒为 unknown)
            error_type = getattr(execution_report, 'failure_reason', '') or ''
            category = _fallback_error_category(error_type)
            strategy = ""

        experience = FailureExperience(
            experience_id=_make_id("fail"),
            user_id=self._user_id,
            task_id=task_id,
            task_type=task_type,
            scene_id=self._scene_id,
            failed_step_skill=getattr(step, "skill", ""),
            failed_step_id=failed_step_id or getattr(step, "step_id", ""),
            error_category=observed_category or category,
            failure_reason=detailed_reason or failure_reason,
            failure_stage=getattr(execution_report, "failure_stage", "") or "execution",
            failure_details=details,
            prevention_hint=prevention,
            recovery_strategy=strategy,
            recovery_success=False,
            created_at=_utc_now(),
        )
        self._memory.add_failure_experience(self._user_id, experience)

    def _record_feedback(self, task_id: str, feedback: dict[str, Any]) -> None:
        entry = HumanFeedbackEntry(
            feedback_id=_make_id("fb"),
            user_id=self._user_id,
            task_id=task_id,
            feedback_type=feedback.get("type", "correction"),
            description=feedback.get("description", ""),
            affected_plan=feedback.get("affected_plan", ""),
            created_at=_utc_now(),
        )
        self._memory.add_human_feedback(self._user_id, entry)

    def _maybe_record_preference(self, task_type: str, feedback: dict[str, Any]) -> bool:
        """从人类反馈中启发式抽取用户偏好 (修复 v1 偏好永远写不进去)。

        显式 preference 类型反馈, 或描述命中启发式规则时写入。
        """
        description = (feedback.get("description") or "").strip()
        if not description:
            return False

        fb_type = feedback.get("type", "correction")
        category = ""
        if fb_type == "preference":
            category = "preference"
        else:
            for pattern, cat, _label in _PREFERENCE_RULES:
                if re.search(pattern, description):
                    category = cat
                    break
        if not category:
            return False

        entry = UserPreferenceEntry(
            preference_id=_make_id("pref"),
            user_id=self._user_id,
            category=category,
            description=description[:200],
            task_type=task_type if task_type != "unknown" else "",
            scene_id=self._scene_id,
            confidence=0.6,
            source="human_feedback",
        )
        return self._memory.add_preference(self._user_id, entry)


def _fallback_error_category(failure_reason: str) -> str:
    """无错误分类时的关键词兜底分类。"""
    reason = failure_reason or ""
    mapping = [
        ("不可见", "object_not_visible"),
        ("not visible", "object_not_visible"),
        ("不可达", "object_not_reachable"),
        ("不可抓", "object_not_graspable"),
        ("graspable", "object_not_graspable"),
        ("未持", "robot_not_holding_object"),
        ("holding", "robot_not_holding_object"),
        ("找不到", "object_not_found"),
        ("not found", "object_not_found"),
        ("前置条件", "precondition_failed"),
        ("precondition", "precondition_failed"),
    ]
    lowered = reason.lower()
    for keyword, category in mapping:
        if keyword in reason or keyword.lower() in lowered:
            return category
    return "execution_exception"
