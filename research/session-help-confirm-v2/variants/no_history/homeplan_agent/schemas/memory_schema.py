"""Pydantic schemas for persistent memory / cross-task learning.

v2.0 结构 (2026-11):
- RobotProfile: 机器人的版本化配置 (身份、交互风格、硬件能力)
- SkillDefinition: 机器人在模拟器中拥有的技能集及基本定义
- SceneMemory: 家庭场景与物体状态记忆 (房间/家具/物品稳定ID + 关系表)
- UserMemory: 按用户隔离的记忆 (偏好/成功计划/失败经验/人类反馈)

隔离规则:
- 机器人档案、技能注册表、场景记忆 → 全局共享
- 偏好、计划、失败经验、反馈 → 严格按 user_id 隔离
- 场景记忆 → 按 scene_id 隔离 (不同户型/楼层平面互不污染)
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from pydantic import BaseModel, Field

from homeplan_agent.schemas.preference_schema import PreferenceRule, EvidenceEvent


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# 机器人核心定义
# ---------------------------------------------------------------------------

class RobotProfile(BaseModel):
    """机器人的版本化配置档案。

    identity: 身份定义 (角色定位、服务对象、责任范围、称呼)
    interaction_style: 交互风格 (语气、语言、主动确认程度、隐私习惯)
    """
    robot_id: str = "robot_001"
    name: str = "HomePlan Robot"
    version: str = "1.0.0"
    identity: dict[str, Any] = Field(default_factory=dict)
    interaction_style: dict[str, Any] = Field(default_factory=dict)
    hardware_capabilities: list[str] = Field(default_factory=list)
    config_source: str = ""  # 加载来源文件路径
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)


class SkillDefinition(BaseModel):
    """机器人技能的基本定义 (从技能库注册，并记录使用统计)。"""
    skill: str
    description: str = ""
    required_args: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    effects: list[str] = Field(default_factory=list)
    risk_level: str = "low"
    version: str = "1.0"
    use_count: int = 0
    last_used_at: str = ""
    registered_at: str = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# 场景与物体状态记忆
# ---------------------------------------------------------------------------

class RoomState(BaseModel):
    """房间/区域的稳定状态。"""
    room_id: str
    name: str = ""
    room_type: str = ""
    privacy_level: str = "shared"
    contained_ids: list[str] = Field(default_factory=list)  # 该房间包含的家具/物体ID
    last_observed_at: str = Field(default_factory=_utc_now)


class SceneObjectState(BaseModel):
    """家具/物品的稳定状态记录 (含房间/家具/物品)。"""
    object_id: str          # 稳定ID (AI2-THOR objectId 或 scene graph node_id)
    name: str = ""
    object_type: str = ""   # 语义类别 (如 Cup / Fridge)
    node_type: str = "object"  # room / furniture / receptacle / object
    state: dict[str, Any] = Field(default_factory=dict)  # visible/pickupable/open...
    location: str = ""      # 当前所在容器/支撑面 ID
    room_id: str = ""       # 所属房间
    owner: str = ""         # 物主 (如 "xiaolin"); 从用户陈述/规则中学习, 用于偏好匹配
    last_observed_at: str = Field(default_factory=_utc_now)
    observation_source: str = "unknown"  # scene_graph_build / action_end / active_recheck
    observation_count: int = 1


class ObjectRelation(BaseModel):
    """物体关系表的一条边 (source --relation--> target)。"""
    source: str
    relation: str
    target: str
    properties: dict[str, Any] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=_utc_now)
    observation_source: str = "unknown"


class SceneMemory(BaseModel):
    """单个场景 (scene_id) 的完整状态记忆。"""
    scene_id: str
    home_id: str = ""
    rooms: dict[str, RoomState] = Field(default_factory=dict)
    objects: dict[str, SceneObjectState] = Field(default_factory=dict)
    relations: list[ObjectRelation] = Field(default_factory=list)
    last_updated: str = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# 用户隔离的记忆条目
# ---------------------------------------------------------------------------

class UserPreferenceEntry(BaseModel):
    preference_id: str = ""
    user_id: str = ""  # 归属用户 (必填，用于隔离)
    category: str = ""  # object_placement, cleaning_order, safety_threshold, interaction
    description: str = ""
    object_ids: list[str] = Field(default_factory=list)
    task_type: str = ""
    scene_id: str = ""
    confidence: float = 0.5
    created_at: str = Field(default_factory=_utc_now)
    updated_at: str = Field(default_factory=_utc_now)
    source: str = "human_feedback"  # human_feedback, inferred, initial
    reinforce_count: int = 1


class SuccessfulPlanTemplate(BaseModel):
    template_id: str = ""
    user_id: str = ""
    task_type: str = ""
    goal_description: str = ""
    skill_sequence: list[str] = Field(default_factory=list)
    step_args_pattern: list[dict] = Field(default_factory=list)
    scene_pattern: dict = Field(default_factory=dict)
    scene_id: str = ""
    success_count: int = 1
    last_success_at: str = Field(default_factory=_utc_now)
    average_confidence: float = 0.0


class FailureExperience(BaseModel):
    experience_id: str = ""
    user_id: str = ""
    task_id: str = ""
    task_type: str = ""
    scene_id: str = ""
    failed_step_skill: str = ""
    error_category: str = ""
    failure_reason: str = ""
    failure_stage: str = ""
    failed_step_id: str = ""
    failure_details: dict[str, Any] = Field(default_factory=dict)
    prevention_hint: str = ""
    recovery_strategy: str = ""
    recovery_success: bool = False
    created_at: str = Field(default_factory=_utc_now)


class HumanFeedbackEntry(BaseModel):
    feedback_id: str = ""
    user_id: str = ""
    task_id: str = ""
    feedback_type: str = ""  # correction, confirmation, preference
    description: str = ""
    affected_plan: str = ""
    created_at: str = Field(default_factory=_utc_now)


class UserMemory(BaseModel):
    """单个用户的隔离记忆桶。只有在 user_id 匹配时才会被读取。"""
    user_id: str
    profile: dict[str, Any] = Field(default_factory=dict)  # 昵称、首次交互时间等
    preferences: list[UserPreferenceEntry] = Field(default_factory=list)
    preference_rules: list[PreferenceRule] = Field(default_factory=list)  # 结构化可追溯规则
    successful_plans: list[SuccessfulPlanTemplate] = Field(default_factory=list)
    failure_experiences: list[FailureExperience] = Field(default_factory=list)
    human_feedback: list[HumanFeedbackEntry] = Field(default_factory=list)
    memory_notes: list[dict[str, Any]] = Field(default_factory=list)  # 长期记忆条目 (增量判断写入)
    last_active_at: str = Field(default_factory=_utc_now)


# ---------------------------------------------------------------------------
# 顶层存储
# ---------------------------------------------------------------------------

class MemoryStore(BaseModel):
    """持久记忆总存储 (v2.0)。

    - robot_profile / skill_registry: 全局 (与用户无关)
    - scenes: 按 scene_id 隔离的场景状态记忆
    - users: 按 user_id 隔离的用户记忆
    - shared_preference_rules: 获准的家庭共享默认偏好规则
    - evidence_events: 全局证据事件日志 (带 user_id, 用于归纳/去重/追溯)
    """
    version: str = "2.0"
    robot_profile: RobotProfile | None = None
    skill_registry: dict[str, SkillDefinition] = Field(default_factory=dict)
    scenes: dict[str, SceneMemory] = Field(default_factory=dict)
    users: dict[str, UserMemory] = Field(default_factory=dict)
    shared_preference_rules: list[PreferenceRule] = Field(default_factory=list)
    evidence_events: list[EvidenceEvent] = Field(default_factory=list)
    last_updated: str = Field(default_factory=_utc_now)
