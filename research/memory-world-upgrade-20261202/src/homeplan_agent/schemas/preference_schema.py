"""Pydantic schemas for structured, traceable user preferences.

把"偏好"建模为**有条件、可追溯的规则** (PreferenceRule), 而非自由文本:
- 属于谁 (user_id)
- 帮助规划器决定什么 (decision_type, 如 placement_target=选择收纳目的地)
- 适用于哪种活动和对象 (activity + object_ref)
- 偏好的结果 (preference_value)
- 有效范围 (scope: long_term / task_temporary / shared_default)
- 来源证据 (evidence → EvidenceEvent)
- 当前状态 (status: active / superseded / revoked / candidate)

字段命名沿用项目 snake_case 约定; 对象/房间/收纳位置已有稳定 ID 时直接引用 ID。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, Field


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 对象范围 (ObjectRef)
# ---------------------------------------------------------------------------

class ObjectRef(BaseModel):
    """规则/证据适用对象的范围。按具体度从高到低:
    object_ids(精确ID) > category+owner(类别+物主) > category(类别) > owner(物主) > 通配(全空)
    """
    object_ids: list[str] = Field(default_factory=list)  # 精确对象 ID (特例)
    category: str = ""      # 语义类别, 如 "Cup" / "Mug" / "马克杯"
    owner: str = ""         # 物主, 如 "xiaolin" (谁的东西)


# ---------------------------------------------------------------------------
# 证据事件 (EvidenceEvent)
# ---------------------------------------------------------------------------

class EvidenceRef(BaseModel):
    """规则对原始事件/对话的引用 (供纠正、撤销、排查)。"""
    event_id: str = ""
    kind: str = "utterance"  # utterance / correction / demonstration / choice
    quote: str = ""          # 原始话术摘录


class EvidenceEvent(BaseModel):
    """一次独立、可去重的用户证据事件。

    只有明确来自用户的事件才算证据 (发言陈述/主动纠正/独立示范/选择);
    机器人反复执行自己的旧计划不产生 EvidenceEvent。
    """
    event_id: str          # 去重键 (hash(user_id, task_id, quote))
    user_id: str           # 发言者 (可信会话确定, 不是模型填写)
    task_id: str = ""
    kind: str = "utterance"  # utterance / correction / demonstration / choice
    quote: str = ""
    scope_hint: str = ""     # 提取出的范围提示: long_term / task_temporary / unknown
    object_ref: ObjectRef = Field(default_factory=ObjectRef)
    decision_type: str = ""
    preference_value: dict[str, Any] = Field(default_factory=dict)
    processed: bool = False  # 是否已归纳进规则 (去重: 同一事件不重复计数)
    created_at: str = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# 偏好规则 (PreferenceRule)
# ---------------------------------------------------------------------------

class PreferenceRule(BaseModel):
    """一条有条件、可追溯的偏好规则。

    例: "小林整理餐桌时, 自己的马克杯放厨房上柜" =
        user_id=xiaolin + activity=tidy_up + object_ref(owner=xiaolin, category=Mug)
        + decision_type=placement_target + preference_value={target_receptacle: 上柜}
    """
    rule_id: str = ""
    user_id: str = ""                # 规则所有者 (可信会话确定)
    status: str = "active"           # active / superseded / revoked / candidate
    decision_type: str = "placement_target"  # 帮助规划器决定的点
    activity: str = ""               # 适用活动 (tidy_up / pick_and_place / ...; 空=不限)
    object_ref: ObjectRef = Field(default_factory=ObjectRef)
    preference_value: dict[str, Any] = Field(default_factory=dict)
    scope: str = "long_term"         # long_term / task_temporary / shared_default
    task_id: str = ""                # task_temporary 关联的任务 (暂停恢复仍有效)
    scene_id: str = ""
    evidence: list[EvidenceRef] = Field(default_factory=list)
    confidence: float = 0.5
    reinforce_count: int = 1
    supersedes: str = ""             # 替代的旧 rule_id
    superseded_by: str = ""          # 被哪个新规则替代
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# 决策点与查询结果
# ---------------------------------------------------------------------------

class DecisionPoint(BaseModel):
    """规划器"子目标已定、动作参数尚未选定"的决策点。

    例: 为某个杯子选择收纳目的地 → decision_type=placement_target, object_id=Cup_xxx
    """
    decision_type: str = "placement_target"
    object_id: str = ""
    category: str = ""
    owner: str = ""


class PreferenceQueryResult(BaseModel):
    """一次偏好查询的固定格式结果 (只进提示词, 不拼整份画像/原始聊天)。"""
    decision_type: str = ""
    object_id: str = ""
    category: str = ""
    owner: str = ""
    matched: bool = False
    resolved_value: dict[str, Any] = Field(default_factory=dict)
    scope: str = ""                  # long_term / task_temporary / shared_default
    rule_id: str = ""
    source_quote: str = ""           # 依据 (证据摘录)
    conflicts: list[str] = Field(default_factory=list)
    needs_clarification: bool = False
    # 说明性文本 (供规则回退/日志)
    note: str = ""


# ---------------------------------------------------------------------------
# LLM 提取的结构化变更建议 (经程序校验后才写入)
# ---------------------------------------------------------------------------

class PreferenceChangeSuggestion(BaseModel):
    """LLM 输出的偏好变更建议 (待校验)。

    owner 由可信会话确定, 不采用模型填写的身份。
    """
    change_type: str = ""            # add_long_term / add_temporary / revoke / supersede / none
    decision_type: str = "placement_target"
    activity: str = ""
    object_ids: list[str] = Field(default_factory=list)
    category: str = ""
    owner: str = ""                  # 忽略: 由可信会话覆盖
    preference_value: dict[str, Any] = Field(default_factory=dict)
    scope: str = ""                  # long_term / task_temporary
    supersedes_rule_id: str | None = ""
    reason: str = ""
    confidence: float = 0.5


__all__ = [
    "ObjectRef",
    "EvidenceRef",
    "EvidenceEvent",
    "PreferenceRule",
    "DecisionPoint",
    "PreferenceQueryResult",
    "PreferenceChangeSuggestion",
]
