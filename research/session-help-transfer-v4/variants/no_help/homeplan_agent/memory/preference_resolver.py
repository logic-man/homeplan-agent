"""PreferenceResolver — 在"子目标已定、动作参数未选定"处检索偏好。

检索按结构化条件匹配, 不引入向量数据库。解析优先级 (需求四):
  当前任务的明确要求 (task_temporary, task_id 匹配)
  → 对象特例 (object_ids 精确)
  → 类别/场景长期规则 (category / owner)
  → 已授权的共享默认规则 (shared_default)

权限边界: 只读取传入 user_id (可信会话/受益人) 的私有规则 + 共享规则,
绝不跨用户召回私有偏好。
"""

from __future__ import annotations

from typing import Any

from homeplan_agent.schemas.preference_schema import (
    PreferenceRule,
    DecisionPoint,
    PreferenceQueryResult,
    ObjectRef,
)


class PreferenceResolver:
    """结构化的偏好检索与优先级解析。"""

    def __init__(self, memory_manager: Any):
        self._memory = memory_manager

    # ------------------------------------------------------------------
    # 公开入口
    # ------------------------------------------------------------------

    def resolve(
        self,
        user_id: str,
        scene_id: str,
        activity: str,
        task_id: str,
        decision_point: DecisionPoint,
    ) -> PreferenceQueryResult:
        """为单个决策点解析偏好。"""
        base = PreferenceQueryResult(
            decision_type=decision_point.decision_type,
            object_id=decision_point.object_id,
            category=decision_point.category,
            owner=decision_point.owner,
        )

        candidates = self._collect_candidates(user_id, activity, decision_point, task_id, scene_id)
        if not candidates:
            base.note = "无命中规则, 沿用默认流程"
            return base

        # 按 tier 分组 (优先级从高到低)
        ranked = self._rank(candidates, task_id)
        top_tier = ranked[0][0] if ranked else None
        top = [r for tier, r in ranked if tier == top_tier]

        # 顶层仅一条 → 命中; 多条同 tier 且值不同 → 冲突需澄清
        if len(top) == 1:
            return self._to_result(base, top[0], top_tier)

        distinct_values = {_value_key(r.preference_value) for r in top}
        if len(distinct_values) <= 1:
            # 同 tier 值一致 → 不冲突, 取 confidence 最高
            best = max(top, key=lambda r: r.confidence)
            return self._to_result(base, best, top_tier)

        # 冲突: 只有当冲突会改变当前动作才请求澄清
        base.matched = True
        base.conflicts = [
            f"{r.rule_id}: {_value_repr(r.preference_value)}" for r in top
        ]
        base.needs_clarification = True
        base.note = "同等具体且有效的规则冲突"
        return base

    def resolve_all(
        self,
        user_id: str,
        scene_id: str,
        activity: str,
        task_id: str,
        decision_points: list[DecisionPoint],
    ) -> list[PreferenceQueryResult]:
        return [
            self.resolve(user_id, scene_id, activity, task_id, dp)
            for dp in decision_points
        ]

    def format_for_prompt(self, results: list[PreferenceQueryResult]) -> str:
        """把解析结果格式化为固定文本 (只进提示词, 不拼整份画像/聊天)。

        例: "对象 mug_07 (物主=xiaolin): 选择收纳目的地 → 厨房上柜 [长期规则, 依据: ...]"
        """
        if not results:
            return ""
        lines = ["### 用户偏好 (结构化解析结果)"]
        for r in results:
            obj_desc = r.object_id or r.category or "?"
            owner = f", 物主={r.owner}" if r.owner else ""
            if not r.matched:
                lines.append(f"  - 对象 {obj_desc}{owner}: 无适用偏好, 沿用默认流程")
                continue
            if r.needs_clarification:
                lines.append(
                    f"  - 对象 {obj_desc}{owner}: 存在冲突偏好, 需向用户澄清"
                    f" ({'; '.join(r.conflicts)})"
                )
                continue
            scope_label = {
                "task_temporary": "当前任务临时要求",
                "long_term": "长期规则",
                "shared_default": "家庭共享默认",
            }.get(r.scope, r.scope)
            lines.append(
                f"  - 对象 {obj_desc}{owner}: {_decision_label(r.decision_type)}"
                f" → {_value_repr(r.resolved_value)} [{scope_label}, 依据: {r.source_quote or '无'}]"
            )
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _collect_candidates(
        self,
        user_id: str,
        activity: str,
        dp: DecisionPoint,
        task_id: str,
        scene_id: str,
    ) -> list[PreferenceRule]:
        """收集候选规则: 当前用户私有 active + 共享 active。"""
        candidates: list[PreferenceRule] = []
        for rule in self._memory.get_user_rules(user_id, status="active"):
            candidates.append(rule)
        for rule in self._memory.get_shared_rules(status="active"):
            candidates.append(rule)

        matched: list[PreferenceRule] = []
        for rule in candidates:
            if rule.scene_id and rule.scene_id != scene_id:
                continue
            if rule.decision_type and rule.decision_type != dp.decision_type:
                continue
            if rule.activity and rule.activity != activity:
                continue
            if not self._object_matches(rule.object_ref, dp):
                continue
            # task_temporary 规则必须属于当前 task_id
            if rule.scope == "task_temporary" and rule.task_id != task_id:
                continue
            matched.append(rule)
        return matched

    @staticmethod
    def _object_matches(ref: ObjectRef, dp: DecisionPoint) -> bool:
        """对象范围匹配。object_ids 精确 > category(+owner) > owner。"""
        if ref.object_ids:
            # 特例: 精确 ID 必须命中
            return dp.object_id in ref.object_ids
        if ref.category:
            if ref.category.lower() != (dp.category or "").lower():
                return False
            if ref.owner and dp.owner and ref.owner != dp.owner:
                return False
            return True
        if ref.owner:
            return bool(dp.owner) and ref.owner == dp.owner
        return True  # 通配

    def _rank(self, candidates: list[PreferenceRule], task_id: str) -> list[tuple[int, PreferenceRule]]:
        """按优先级 tier 排序 (数值越小优先级越高)。"""
        ranked: list[tuple[int, PreferenceRule]] = []
        for r in candidates:
            ranked.append((self._tier(r, task_id), r))
        ranked.sort(key=lambda x: (x[0], -_specificity(x[1].object_ref), -x[1].confidence))
        return ranked

    @staticmethod
    def _tier(rule: PreferenceRule, task_id: str) -> int:
        if rule.scope == "task_temporary":
            return 0 if rule.task_id == task_id else 999
        if rule.scope == "shared_default":
            return 3
        # long_term: 对象特例 > 类别/owner
        if rule.object_ref.object_ids:
            return 1
        return 2

    @staticmethod
    def _to_result(base: PreferenceQueryResult, rule: PreferenceRule, tier: int) -> PreferenceQueryResult:
        base.matched = True
        base.resolved_value = dict(rule.preference_value)
        base.scope = rule.scope
        base.rule_id = rule.rule_id
        base.source_quote = _evidence_quote(rule)
        base.note = _tier_label(tier)
        return base


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _specificity(ref: ObjectRef) -> int:
    if ref.object_ids:
        return 4
    if ref.category and ref.owner:
        return 3
    if ref.category:
        return 2
    if ref.owner:
        return 1
    return 0


def _tier_label(tier: int) -> str:
    return {
        0: "当前任务明确要求",
        1: "对象特例",
        2: "类别/场景长期规则",
        3: "共享默认规则",
    }.get(tier, f"tier_{tier}")


def _decision_label(decision_type: str) -> str:
    return {
        "placement_target": "选择收纳目的地",
        "skip_object": "跳过该对象",
        "cleaning_order": "清洁顺序",
    }.get(decision_type, decision_type)


def _value_key(value: dict[str, Any]) -> str:
    return repr(sorted((k, repr(v)) for k, v in value.items()))


def _value_repr(value: dict[str, Any]) -> str:
    if not value:
        return "(空)"
    if value.get("skip"):
        return "跳过"
    parts = []
    if value.get("target_receptacle"):
        parts.append(f"收纳至 {value['target_receptacle']}")
    if value.get("target_receptacle_id"):
        parts.append(f"收纳至 {value['target_receptacle_id']}")
    if value.get("location"):
        parts.append(f"位置 {value['location']}")
    return "; ".join(parts) if parts else str(value)


def _evidence_quote(rule: PreferenceRule) -> str:
    if not rule.evidence:
        return ""
    quotes = [e.quote for e in rule.evidence if e.quote]
    return quotes[0] if quotes else ""
