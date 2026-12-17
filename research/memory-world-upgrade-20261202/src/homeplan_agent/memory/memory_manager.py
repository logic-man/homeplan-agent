"""Persistent memory manager with JSON-file backend (v2.0).

分层存储:
- 全局: RobotProfile (机器人核心定义) + SkillRegistry (技能集定义)
- 按 scene_id 隔离: SceneMemory (房间/家具/物品稳定ID + 关系表)
- 按 user_id 隔离: UserMemory (偏好/成功计划/失败经验/人类反馈)

写入采用临时文件 + 原子替换; 读取损坏时自动备份旧文件而非静默丢弃。
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from homeplan_agent.schemas.memory_schema import (
    MemoryStore,
    RobotProfile,
    SkillDefinition,
    SceneMemory,
    SceneObjectState,
    RoomState,
    ObjectRelation,
    UserMemory,
    UserPreferenceEntry,
    SuccessfulPlanTemplate,
    FailureExperience,
    HumanFeedbackEntry,
)
from homeplan_agent.schemas.preference_schema import (
    PreferenceRule,
    EvidenceEvent,
    EvidenceRef,
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _make_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


# v1 → v2 迁移: 旧全局记忆归入 "legacy" 用户桶, 避免直接丢弃
_LEGACY_USER_ID = "legacy"
_INSPECT_SKILLS = {"inspect_object", "scan_area", "detect_object"}


class MemoryManager:
    """Manages persistent memory storage with a JSON file backend.

    Memory is stored at a configurable path (default: outputs/memory.json).
    Corruption-resistant: backs up the corrupted file instead of wiping it.
    """

    def __init__(self, storage_path: str = "homeplan_agent/outputs/memory.json"):
        self._path = Path(storage_path)
        self._store: MemoryStore = self._load_or_create()

    # ---- Persistence ----

    def _load_or_create(self) -> MemoryStore:
        if self._path.exists():
            try:
                raw = json.loads(self._path.read_text("utf-8"))
                version = raw.get("version", "1.0")
                if str(version).startswith("1"):
                    return self._migrate_v1(raw)
                return MemoryStore.model_validate(raw)
            except Exception as e:
                # 损坏文件 → 备份后重建 (不再静默清零)
                backup = self._path.with_suffix(
                    self._path.suffix + f".corrupt-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}"
                )
                try:
                    self._path.rename(backup)
                    print(f"[MemoryManager] WARNING: memory file corrupted ({e}). "
                          f"Backed up to {backup} and starting fresh.")
                except OSError:
                    print(f"[MemoryManager] WARNING: memory file corrupted ({e}) and could not be backed up.")
        return MemoryStore(last_updated=_utc_now())

    @staticmethod
    def _migrate_v1(raw: dict[str, Any]) -> MemoryStore:
        """将 v1 全局记忆迁移到 v2: 用户相关条目归入 legacy 用户, 物体位置归入 legacy 场景。"""
        store = MemoryStore(last_updated=_utc_now())
        legacy_user = UserMemory(user_id=_LEGACY_USER_ID, profile={"origin": "v1_migration"})
        store.users[_LEGACY_USER_ID] = legacy_user

        for pref in raw.get("user_preferences", []) or []:
            entry = UserPreferenceEntry.model_validate(pref)
            entry.user_id = _LEGACY_USER_ID
            legacy_user.preferences.append(entry)
        for plan in raw.get("successful_plans", []) or []:
            entry = SuccessfulPlanTemplate.model_validate(plan)
            entry.user_id = _LEGACY_USER_ID
            entry.scene_id = "legacy"
            legacy_user.successful_plans.append(entry)
        for fail in raw.get("failure_experiences", []) or []:
            entry = FailureExperience.model_validate(fail)
            entry.user_id = _LEGACY_USER_ID
            legacy_user.failure_experiences.append(entry)
        for fb in raw.get("human_feedback", []) or []:
            entry = HumanFeedbackEntry.model_validate(fb)
            entry.user_id = _LEGACY_USER_ID
            legacy_user.human_feedback.append(entry)

        stable_positions = raw.get("stable_object_positions", {}) or {}
        if stable_positions:
            scene = SceneMemory(scene_id="legacy", home_id="")
            for obj_id, pos in stable_positions.items():
                pos = pos if isinstance(pos, dict) else {}
                scene.objects[obj_id] = SceneObjectState(
                    object_id=obj_id,
                    location=pos.get("location", ""),
                    state={"receptacle_id": pos.get("receptacle_id", "")},
                    last_observed_at=pos.get("last_seen", _utc_now()),
                    observation_source="v1_migration",
                )
            store.scenes["legacy"] = scene

        print(f"[MemoryManager] Migrated v1 memory: prefs={len(legacy_user.preferences)} "
              f"plans={len(legacy_user.successful_plans)} scenes={len(store.scenes)}")
        return store

    def save(self) -> None:
        self._store.last_updated = _utc_now()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # 原子写入: 先写临时文件再替换, 避免写一半损坏
        tmp_path = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self._store.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, self._path)

    # ---- 机器人核心定义 ----

    def register_robot_profile(self, profile: RobotProfile | dict[str, Any]) -> RobotProfile:
        """注册/更新机器人档案。版本变化时仅更新配置字段并刷新 updated_at。"""
        if isinstance(profile, dict):
            profile = RobotProfile.model_validate(profile)
        old = self._store.robot_profile
        if old is not None and old.robot_id == profile.robot_id:
            profile.created_at = old.created_at
        else:
            print(f"[MemoryManager] Robot profile registered: {profile.robot_id} v{profile.version}")
        self._store.robot_profile = profile
        return profile

    def get_robot_profile(self) -> RobotProfile | None:
        return self._store.robot_profile

    def get_robot_identity_summary(self) -> str:
        """机器人身份与交互风格的简短摘要 (供 prompt 注入)。"""
        p = self._store.robot_profile
        if p is None:
            return ""
        identity = p.identity or {}
        style = p.interaction_style or {}
        parts = [f"机器人: {p.name} (id={p.robot_id}, v{p.version})"]
        if identity.get("role"):
            parts.append(f"角色: {identity['role']}")
        if identity.get("service_target"):
            parts.append(f"服务对象: {identity['service_target']}")
        if style.get("tone"):
            parts.append(f"交互风格: {style.get('tone')}")
        if style.get("confirmation_level"):
            parts.append(f"确认程度: {style.get('confirmation_level')}")
        return "; ".join(parts)

    # ---- 技能注册表 ----

    def register_skills(self, skill_library: dict[str, Any] | list[dict[str, Any]]) -> dict[str, int]:
        """将技能库同步进记忆的技能注册表。

        skill_library: {skill_name: spec_dict} 或 [spec_dict, ...]
        返回 {"registered": n, "updated": m, "total": k}
        """
        specs: list[dict[str, Any]] = []
        if isinstance(skill_library, dict):
            for name, spec in skill_library.items():
                if isinstance(spec, dict):
                    d = spec
                elif hasattr(spec, "model_dump"):
                    d = spec.model_dump()
                else:
                    continue
                d = dict(d)
                d.setdefault("skill", name)
                specs.append(d)
        else:
            for s in skill_library:
                if isinstance(s, dict):
                    specs.append(s)
                elif hasattr(s, "model_dump"):
                    specs.append(s.model_dump())

        registered = updated = 0
        for spec in specs:
            name = spec.get("skill", "")
            if not name:
                continue
            existing = self._store.skill_registry.get(name)
            definition = SkillDefinition(
                skill=name,
                description=spec.get("description", ""),
                required_args=spec.get("required_args", []) or [],
                preconditions=spec.get("preconditions", []) or [],
                effects=spec.get("effects", []) or [],
                risk_level=spec.get("risk_level", "low"),
                version=spec.get("version", "1.0"),
            )
            if existing is not None:
                definition.registered_at = existing.registered_at
                definition.use_count = existing.use_count
                definition.last_used_at = existing.last_used_at
                updated += 1
            else:
                registered += 1
            self._store.skill_registry[name] = definition

        return {"registered": registered, "updated": updated,
                "total": len(self._store.skill_registry)}

    def get_skill_registry(self) -> dict[str, SkillDefinition]:
        return self._store.skill_registry

    def mark_skills_used(self, skills: list[str]) -> None:
        """任务成功后记录技能使用统计。"""
        for name in skills:
            definition = self._store.skill_registry.get(name)
            if definition is not None:
                definition.use_count += 1
                definition.last_used_at = _utc_now()

    # ---- 场景与物体状态记忆 ----

    def get_scene_memory(self, scene_id: str) -> SceneMemory | None:
        return self._store.scenes.get(scene_id)

    def get_object_catalog(self, scene_id: str) -> list[dict[str, Any]]:
        """从场景记忆提取物品目录 (供偏好提取/语义映射使用)。

        每项: {"object_id","name","category","aliases","node_type","owner"}
        """
        scene = self._store.scenes.get(scene_id)
        if scene is None:
            return []
        return [
            {
                "object_id": oid,
                "name": obj.name,
                "category": obj.object_type,
                "aliases": [obj.name] + ([obj.object_type] if obj.object_type else []),
                "node_type": obj.node_type,
                "owner": obj.owner,
            }
            for oid, obj in scene.objects.items()
        ]

    def update_scene_memory(
        self,
        graph: Any,  # HomeSceneGraph
        source: str = "scene_graph_build",
        home_id: str = "",
        scene_key: str | None = None,
    ) -> dict[str, int]:
        """从场景图更新场景记忆 (稳定ID + 关系表 + 物体状态)。

        source: scene_graph_build(初始构建) / action_end(动作结束) / active_recheck(主动复查)
        scene_key: 记忆桶键。缺省用 graph.scene_id; 规划与执行阶段场景图可能
                   使用不同标识 (home_id vs FloorPlan), 统一传 home_id 以合并为同一桶。
        返回 {"rooms": n, "objects_new": n, "objects_updated": m, "relations": k}
        """
        scene_id = scene_key or getattr(graph, "scene_id", "") or "unknown"
        scene = self._store.scenes.get(scene_id)
        if scene is None:
            scene = SceneMemory(scene_id=scene_id, home_id=home_id)
            self._store.scenes[scene_id] = scene
        if home_id:
            scene.home_id = home_id

        # 房间节点
        rooms_new = 0
        for node in getattr(graph, "nodes", []):
            if node.node_type == "room":
                room = scene.rooms.get(node.node_id)
                props = node.properties or {}
                if room is None:
                    scene.rooms[node.node_id] = RoomState(
                        room_id=node.node_id,
                        name=node.name,
                        room_type=props.get("room_type", ""),
                        privacy_level=props.get("privacy_level", "shared"),
                        last_observed_at=_utc_now(),
                    )
                    rooms_new += 1
                else:
                    room.name = node.name
                    room.last_observed_at = _utc_now()

        # 物体节点 (家具/容器/物品)
        objects_new = objects_updated = 0
        for node in getattr(graph, "nodes", []):
            if node.node_type in ("room", "robot", "human", "pet"):
                continue
            props = node.properties or {}
            existing = scene.objects.get(node.node_id)
            # 推断所在容器: 优先 on/inside 边
            location = ""
            for edge in getattr(graph, "edges", []):
                if edge.source == node.node_id and edge.relation in ("on", "inside"):
                    location = edge.target
                    break
            # 推断所属房间
            room_id = ""
            for edge in getattr(graph, "edges", []):
                if edge.target == node.node_id and edge.relation == "contains":
                    if edge.source in scene.rooms:
                        room_id = edge.source
                    break

            if existing is None:
                scene.objects[node.node_id] = SceneObjectState(
                    object_id=node.node_id,
                    name=node.name,
                    object_type=props.get("category", ""),
                    node_type=node.node_type,
                    state={
                        k: props[k] for k in (
                            "visible", "pickupable", "receptacle", "openable", "open",
                            "contains_liquid", "dirty", "temperature",
                        ) if k in props
                    },
                    location=location,
                    room_id=room_id,
                    last_observed_at=_utc_now(),
                    observation_source=source,
                )
                objects_new += 1
            else:
                existing.name = node.name
                existing.object_type = props.get("category", existing.object_type)
                existing.location = location or existing.location
                existing.room_id = room_id or existing.room_id
                existing.last_observed_at = _utc_now()
                existing.observation_source = source
                existing.observation_count += 1
                for k in ("visible", "pickupable", "open", "dirty", "contains_liquid"):
                    if k in props:
                        existing.state[k] = props[k]
                objects_updated += 1

        # 关系表: 以本次观测为准重建非房间包含关系, 合并 contains 边
        observed_keys = set()
        for edge in getattr(graph, "edges", []):
            key = (edge.source, edge.relation, edge.target)
            observed_keys.add(key)
            existing_edge = next(
                (r for r in scene.relations
                 if r.source == edge.source and r.relation == edge.relation and r.target == edge.target),
                None,
            )
            if existing_edge is None:
                scene.relations.append(ObjectRelation(
                    source=edge.source,
                    relation=edge.relation,
                    target=edge.target,
                    properties=dict(edge.properties or {}),
                    updated_at=_utc_now(),
                    observation_source=source,
                ))
            else:
                existing_edge.properties = dict(edge.properties or {})
                existing_edge.updated_at = _utc_now()
                existing_edge.observation_source = source

        # 机器人状态边 (visible/reachable/holding) 只反映瞬时观测, 移除未再观测到的
        ephemeral = {"visible", "reachable", "graspable", "holding"}
        scene.relations = [
            r for r in scene.relations
            if not (r.relation in ephemeral and (r.source, r.relation, r.target) not in observed_keys)
        ]

        scene.last_updated = _utc_now()
        return {"rooms": rooms_new, "objects_new": objects_new,
                "objects_updated": objects_updated, "relations": len(scene.relations)}

    # ---- 用户隔离记忆 ----

    def get_user_memory(self, user_id: str, create: bool = False) -> UserMemory | None:
        """获取用户记忆桶。user_id 不匹配时绝不返回其他用户的数据。"""
        user = self._store.users.get(user_id)
        if user is None and create:
            user = UserMemory(user_id=user_id, profile={"first_active_at": _utc_now()})
            self._store.users[user_id] = user
        if user is not None:
            user.last_active_at = _utc_now()
        return user

    def list_user_ids(self) -> list[str]:
        return list(self._store.users.keys())

    def get_relevant_preferences(
        self,
        user_id: str,
        task_type: str,
        object_ids: list[str] | None = None,
    ) -> list[UserPreferenceEntry]:
        """只读取指定用户的偏好 (用户隔离核心入口)。"""
        user = self.get_user_memory(user_id)
        if user is None:
            return []
        results: list[UserPreferenceEntry] = []
        for pref in user.preferences:
            if pref.task_type and pref.task_type != task_type:
                continue
            if object_ids and pref.object_ids:
                if not any(oid in pref.object_ids for oid in object_ids):
                    continue
            results.append(pref)
        results.sort(key=lambda p: p.confidence, reverse=True)
        return results

    def get_similar_successful_plan(
        self,
        user_id: str,
        task_type: str,
        goal_keywords: list[str] | None = None,
    ) -> SuccessfulPlanTemplate | None:
        user = self.get_user_memory(user_id)
        if user is None:
            return None
        best: SuccessfulPlanTemplate | None = None
        best_score = 0
        for plan in user.successful_plans:
            if plan.task_type != task_type:
                continue
            score = plan.success_count
            if goal_keywords and plan.goal_description:
                score += sum(1 for kw in goal_keywords if kw in plan.goal_description)
            if score > best_score:
                best_score = score
                best = plan
        return best

    def get_failure_patterns(
        self,
        user_id: str,
        task_type: str | None = None,
        skill: str | None = None,
        limit: int = 3,
    ) -> list[FailureExperience]:
        """读取用户自己的失败经验, 可按 task_type 或失败技能过滤 (修复 v1 空 skill 过滤死代码)。"""
        user = self.get_user_memory(user_id)
        if user is None:
            return []
        results = [
            exp for exp in user.failure_experiences
            if (task_type is None or not exp.task_type or exp.task_type == task_type)
            and (skill is None or not exp.failed_step_skill or exp.failed_step_skill == skill)
        ]
        results.sort(key=lambda x: x.created_at, reverse=True)
        return results[:limit]

    def get_failure_summaries(self, user_id, task_type, scene_id, *, stage=None, limit=5):
        summaries = {}
        for failure in self.get_failure_patterns(user_id, task_type=task_type, limit=100):
            if failure.scene_id != scene_id or (stage and failure.failure_stage != stage):
                continue
            key = (failure.failure_stage, failure.failed_step_skill, failure.error_category,
                   tuple(failure.failure_details.get("unsatisfied_preconditions", [])), failure.failure_reason)
            if key in summaries:
                summaries[key]["occurrences"] += 1
            else:
                summaries[key] = {**failure.model_dump(), "occurrences": 1}
        return list(summaries.values())[:limit]

    def get_stable_position(self, scene_id: str, object_name: str) -> dict[str, Any] | None:
        scene = self._store.scenes.get(scene_id)
        if scene is None:
            return None
        for obj_id, obj in scene.objects.items():
            if object_name in obj_id or object_name in obj.name:
                return {
                    "object_id": obj_id,
                    "location": obj.location,
                    "state": obj.state,
                    "last_observed_at": obj.last_observed_at,
                }
        return None

    def get_memory_context(
        self,
        user_id: str,
        scene_id: str,
        task_type: str,
        object_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """组装当前 (user_id, scene_id) 的记忆上下文 — 用户隔离 + 场景隔离。

        stable_positions 来自当前场景的物体状态记忆 (而非全局)。
        """
        prefs = self.get_relevant_preferences(user_id, task_type, object_ids)
        similar_plan = self.get_similar_successful_plan(user_id, task_type)
        stable_positions: dict[str, Any] = {}
        scene = self._store.scenes.get(scene_id)
        if scene is not None:
            for obj_id, obj in scene.objects.items():
                if obj.location and obj.location != "robot_gripper":
                    stable_positions[obj_id] = {
                        "location": obj.location,
                        "receptacle_id": obj.state.get("receptacle_id", obj.location),
                        "last_seen": obj.last_observed_at,
                    }
        return {
            "user_id": user_id,
            "scene_id": scene_id,
            "preferences": prefs[:5],  # top 5
            "similar_plan": similar_plan.model_dump() if similar_plan else None,
            "stable_positions": stable_positions,
        }

    # ---- 写入方法 (均带 user_id 归属) ----

    def add_preference(self, user_id: str, entry: UserPreferenceEntry) -> bool:
        """合并同 category+description 的偏好: confidence 累积增强 (上限1.0)。"""
        user = self.get_user_memory(user_id, create=True)
        assert user is not None
        entry.user_id = user_id
        for existing in user.preferences:
            if existing.category == entry.category and existing.description == entry.description:
                existing.confidence = min(1.0, existing.confidence + 0.2 * entry.reinforce_count)
                existing.reinforce_count += entry.reinforce_count
                existing.updated_at = _utc_now()
                if entry.object_ids:
                    existing.object_ids = list(set(existing.object_ids + entry.object_ids))
                return False  # merged
        if not entry.preference_id:
            entry.preference_id = _make_id("pref")
        user.preferences.append(entry)
        return True  # added

    def add_successful_plan(self, user_id: str, template: SuccessfulPlanTemplate) -> bool:
        user = self.get_user_memory(user_id, create=True)
        assert user is not None
        template.user_id = user_id
        for existing in user.successful_plans:
            if (
                existing.task_type == template.task_type
                and existing.skill_sequence == template.skill_sequence
            ):
                existing.success_count += 1
                existing.last_success_at = _utc_now()
                return False  # merged
        if not template.template_id:
            template.template_id = _make_id("tmpl")
        template.success_count = 1
        user.successful_plans.append(template)
        return True

    def add_failure_experience(self, user_id: str, experience: FailureExperience) -> None:
        user = self.get_user_memory(user_id, create=True)
        assert user is not None
        experience.user_id = user_id
        if not experience.experience_id:
            experience.experience_id = _make_id("fail")
        user.failure_experiences.append(experience)

    def add_memory_note(self, user_id: str, note: str, source_event: str = "") -> bool:
        """写入一条长期记忆条目 (增量判断器使用)。相同 note 去重。"""
        user = self.get_user_memory(user_id, create=True)
        assert user is not None
        for existing in user.memory_notes:
            if existing.get("note") == note:
                return False
        user.memory_notes.append({
            "note": note,
            "source_event": source_event,
            "created_at": _utc_now(),
        })
        return True

    def get_memory_notes(self, user_id: str) -> list[dict[str, Any]]:
        user = self.get_user_memory(user_id)
        if user is None:
            return []
        return user.memory_notes

    def add_human_feedback(self, user_id: str, entry: HumanFeedbackEntry) -> None:
        user = self.get_user_memory(user_id, create=True)
        assert user is not None
        entry.user_id = user_id
        if not entry.feedback_id:
            entry.feedback_id = _make_id("fb")
        user.human_feedback.append(entry)

    def prune(self, max_entries: int = 100) -> int:
        """Remove oldest entries beyond max_entries per category. Returns count pruned."""
        pruned = 0
        for user in self._store.users.values():
            for attr in ("failure_experiences", "human_feedback"):
                lst = getattr(user, attr)
                if len(lst) > max_entries:
                    sorted_list = sorted(lst, key=lambda x: getattr(x, "created_at", ""))
                    keep = sorted_list[-max_entries:]
                    pruned += len(lst) - len(keep)
                    setattr(user, attr, keep)
        return pruned

    # =========================================================================
    # 物主 (对象所有权)
    # =========================================================================

    def register_object_owner(self, scene_id: str, object_id: str, owner: str) -> bool:
        """登记对象物主 (从用户陈述/规则中学习)。返回是否有变化。"""
        scene = self._store.scenes.get(scene_id)
        if scene is None or object_id not in scene.objects:
            return False
        obj = scene.objects[object_id]
        if obj.owner == owner:
            return False
        obj.owner = owner
        return True

    def get_object_owner(self, scene_id: str, object_id: str) -> str:
        scene = self._store.scenes.get(scene_id)
        if scene is None:
            return ""
        obj = scene.objects.get(object_id)
        return (obj.owner if obj else "") or ""

    # =========================================================================
    # 结构化偏好规则 (可追溯, 按 user_id 隔离)
    # =========================================================================

    def get_user_rules(self, user_id: str, status: str = "active") -> list[PreferenceRule]:
        """只返回指定用户的规则 (用户隔离核心入口)。"""
        user = self.get_user_memory(user_id)
        if user is None:
            return []
        return [r for r in user.preference_rules if r.status == status]

    def get_shared_rules(self, status: str = "active") -> list[PreferenceRule]:
        return [r for r in self._store.shared_preference_rules if r.status == status]

    def get_rule(self, user_id: str, rule_id: str) -> PreferenceRule | None:
        user = self.get_user_memory(user_id)
        if user is None:
            return None
        for r in user.preference_rules:
            if r.rule_id == rule_id:
                return r
        return None

    def _find_same_scope_rule(
        self, user: UserMemory, rule: PreferenceRule
    ) -> PreferenceRule | None:
        """找到与 rule 同范围 (decision_type + activity + object_ref) 的现有规则。

        "以后我的马克杯都改放下柜" → 替代同范围旧规则; 但对象特例 (object_ids 非空)
        不与类别规则 (object_ids 空) 同范围, 从而"只有蓝杯放下柜"不覆盖"所有杯子"规则。
        """
        def scope_key(r: PreferenceRule) -> tuple:
            orf = r.object_ref
            return (
                r.decision_type,
                r.scene_id,
                r.scope,
                r.task_id if r.scope == "task_temporary" else "",
                r.activity,
                tuple(sorted(orf.object_ids)),
                orf.category,
                orf.owner,
            )
        target = scope_key(rule)
        for existing in user.preference_rules:
            if existing.status != "active":
                continue
            if scope_key(existing) == target:
                return existing
        return None

    def upsert_preference_rule(self, rule: PreferenceRule) -> tuple[str, str | None]:
        """写入/替代一条规则。

        返回 (action, superseded_rule_id)。
        action ∈ {"added", "replaced", "noop"}
        - 同范围 active 规则存在且 preference_value 不同 → 替代 (旧规则置 superseded)
        - 完全相同 → 强化 (confidence/reinforce_count 增强), 不重复计数
        - 否则 → 新增
        替代后旧规则 superseded, 后续检索不再命中 (缓存/索引失效)。
        """
        user = self.get_user_memory(rule.user_id, create=True)
        assert user is not None
        if not rule.rule_id:
            rule.rule_id = _make_id("rule")

        existing = self._find_same_scope_rule(user, rule)
        if existing is not None:
            if existing.preference_value == rule.preference_value:
                existing.confidence = min(1.0, existing.confidence + 0.2)
                existing.reinforce_count += 1
                existing.updated_at = _utc_now()
                existing.evidence = _merge_evidence(existing.evidence, rule.evidence)
                return "noop", None
            # 同范围但不同值 → 替代
            existing.status = "superseded"
            existing.superseded_by = rule.rule_id
            existing.updated_at = _utc_now()
            rule.supersedes = existing.rule_id
            user.preference_rules.append(rule)
            return "replaced", existing.rule_id

        user.preference_rules.append(rule)
        return "added", None

    def revoke_rule(self, user_id: str, rule_id: str) -> bool:
        """撤销规则 (用户纠正/撤销)。撤销后检索不再命中。"""
        user = self.get_user_memory(user_id)
        if user is None:
            return False
        for r in user.preference_rules:
            if r.rule_id == rule_id and r.status == "active":
                r.status = "revoked"
                r.updated_at = _utc_now()
                return True
        return False

    def add_shared_rule(self, rule: PreferenceRule) -> None:
        """登记一条获准的家庭共享默认规则。"""
        if not rule.rule_id:
            rule.rule_id = _make_id("shared_rule")
        rule.scope = "shared_default"
        self._store.shared_preference_rules.append(rule)

    # =========================================================================
    # 证据事件 (去重 + 归纳)
    # =========================================================================

    def record_evidence(self, event: EvidenceEvent) -> bool:
        """记录一次用户证据事件。同一 event_id 去重, 返回是否为新事件。"""
        for existing in self._store.evidence_events:
            if existing.event_id == event.event_id:
                return False
        self._store.evidence_events.append(event)
        return True

    def get_evidence(self, event_id: str) -> EvidenceEvent | None:
        for e in self._store.evidence_events:
            if e.event_id == event_id:
                return e
        return None

    def mark_evidence_processed(self, event_id: str) -> None:
        e = self.get_evidence(event_id)
        if e is not None:
            e.processed = True

    def get_unprocessed_evidence(self, user_id: str | None = None) -> list[EvidenceEvent]:
        return [
            e for e in self._store.evidence_events
            if not e.processed and (user_id is None or e.user_id == user_id)
        ]

    def get_user_choices(
        self, user_id: str, decision_type: str, kind: str = "choice"
    ) -> list[EvidenceEvent]:
        """用户某类决策的独立选择事件 (用于归纳候选)。"""
        return [
            e for e in self._store.evidence_events
            if e.user_id == user_id and e.decision_type == decision_type and e.kind == kind
        ]


def _merge_evidence(a: list[EvidenceRef], b: list[EvidenceRef]) -> list[EvidenceRef]:
    """合并证据引用, 去重 (按 event_id)。"""
    seen = {e.event_id for e in a if e.event_id}
    merged = list(a)
    for ref in b:
        if ref.event_id and ref.event_id not in seen:
            merged.append(ref)
            seen.add(ref.event_id)
    return merged
