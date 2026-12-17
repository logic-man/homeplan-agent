"""PreferenceExtractor — 按证据类型提取/更新用户偏好, 接入记忆。

职责:
- 从用户发言中区分长期习惯 vs 本次临时要求 vs 普通动作指令
- 用 LLM 输出结构化变更建议, 由程序校验后再写入 (owner 由可信会话确定)
- 证据事件去重 (同一对话不重复计数); 机器人自己执行不产生用户证据
- 支持纠正/撤销 (supersede / revoke), 撤销后旧规则不再命中

物品识别与中英文映射:
- 物品取自场景 (object_catalog), 不再硬编码物品列表
- 通过 SemanticObjectMapper 接口映射 (LLM 小模型 / 规则兜底可替换)

范围控制:
- "我的蓝杯放下柜" → 只作用于蓝杯 (object_ids 特例), 不泛化到所有杯子
- "以后只有蓝杯放下柜, 其他照旧" → 增加对象特例 (不覆盖类别规则)
- "以后我的马克杯都改放下柜" → 替代同范围旧规则
"""

from __future__ import annotations

import hashlib
import re
from typing import Any

from homeplan_agent.schemas.preference_schema import (
    PreferenceRule,
    EvidenceEvent,
    EvidenceRef,
    ObjectRef,
)
from homeplan_agent.memory.semantic_mapper import (
    SemanticObjectMapper,
    RuleObjectMapper,
)


# 范围提示关键词 (动作词, 非物品列表)
_LONG_TERM_HINTS = ["以后", "平时", "总是", "一直", "每次", "都", "习惯", "永远", "固定"]
_TEMPORARY_HINTS = ["今天", "这次", "暂时", "先留着", "现在", "这会儿", "临时", "就这次"]
_REVOKE_HINTS = ["别", "不要", "撤销", "取消", "收回", "不用", "算了", "别再"]
_SKIP_HINTS = ["留", "不动", "别收", "不用收", "别动", "放着"]


class PreferenceExtractor:
    """从用户发言提取偏好变更, 校验后写入记忆。"""

    def __init__(
        self,
        memory_manager: Any,
        llm_client: Any | None = None,
        object_mapper: SemanticObjectMapper | None = None,
    ):
        self._memory = memory_manager
        self._llm = llm_client
        # 物品语义映射器 (可注入自定义实现; 默认规则兜底)
        self._object_mapper = object_mapper or RuleObjectMapper()

    # ------------------------------------------------------------------
    # 主入口: 从用户发言提取
    # ------------------------------------------------------------------

    def extract(
        self,
        user_id: str,
        task_id: str,
        user_command: str,
        task_type: str = "",
        scene_id: str = "",
        context: dict[str, Any] | None = None,
        object_catalog: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """从一条用户发言提取偏好变更。

        object_catalog: 场景物品目录 (取自场景), 供物品识别与中英文映射。
        返回 summary: {"event": "new|duplicate", "rules_added": n, "rules_replaced": n,
                       "rules_revoked": n, "suggestion": {...}|None}
        """
        summary: dict[str, Any] = {
            "event": "new", "rules_added": 0, "rules_replaced": 0,
            "rules_revoked": 0, "suggestion": None,
        }
        catalog = object_catalog or []

        event_id = _event_id(user_id, task_id, user_command)
        if self._memory.get_evidence(event_id) is not None:
            # 去重: 同一条对话不重复处理
            summary["event"] = "duplicate"
            return summary

        scope_hint = _scope_hint(user_command)
        suggestion = None

        if self._llm is not None:
            # LLM 提取 (失败打印错误, 不降级到硬编码规则)
            suggestion = self._extract_with_llm(user_id, user_command, task_type, scope_hint, catalog)
        else:
            # 仅无 LLM 配置时使用规则回退
            suggestion = self._extract_with_rules(user_id, user_command, task_type, scope_hint, catalog)

        # 校验 + 写入 (复用 apply_suggestion)
        return self.apply_suggestion(
            user_id, task_id, scene_id, user_command, suggestion, catalog,
            summary=summary,
        )

    def apply_suggestion(
        self,
        user_id: str,
        task_id: str,
        scene_id: str,
        command: str,
        suggestion,
        object_catalog: list[dict[str, Any]] | None = None,
        summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """校验并写入一条偏好变更建议 (供 extract 内部与 MemoryJudge 复用)。"""
        if summary is None:
            summary = {
                "event": "new", "rules_added": 0, "rules_replaced": 0,
                "rules_revoked": 0, "suggestion": None,
            }
        catalog = object_catalog or []
        scope_hint = _scope_hint(command)

        validated = self._validate(suggestion, user_id, scope_hint)
        if validated is None:
            self._record_event(user_id, task_id, command, scope_hint, None, catalog)
            summary["suggestion"] = suggestion
            return summary
        # 程序级范围控制: "只有X...其他照旧" → 强制对象特例, 不泛化到类别
        if (validated.decision_type == "placement_target" and validated.change_type != "revoke"
                and validated.preference_value.get("skip") is not True
                and not any(isinstance(v, str) and v.strip() for v in validated.preference_value.values())):
            return summary
        validated = self._enforce_object_scope(validated, command, catalog)

        change_type = validated.change_type
        rule = None
        if change_type == "revoke":
            if validated.supersedes_rule_id:
                if self._memory.revoke_rule(user_id, validated.supersedes_rule_id):
                    summary["rules_revoked"] = 1
        elif change_type in ("add_long_term", "add_temporary", "supersede"):
            rule = self._suggestion_to_rule(validated, user_id, task_id, scene_id, command)
            if rule is None:
                self._record_event(user_id, task_id, command, scope_hint, None, catalog)
                return summary
            action, superseded_id = self._memory.upsert_preference_rule(rule)
            if action == "added":
                summary["rules_added"] = 1
            elif action == "replaced":
                summary["rules_replaced"] = 1
            if superseded_id:
                validated.supersedes_rule_id = superseded_id

        self._record_event(
            user_id, task_id, command, scope_hint,
            rule if change_type in ("add_long_term", "add_temporary", "supersede") else None,
            catalog,
        )
        summary["suggestion"] = validated.model_dump() if hasattr(validated, "model_dump") else None
        return summary

    # ------------------------------------------------------------------
    # 归纳候选 (多次一致选择)
    # ------------------------------------------------------------------

    def record_user_choice(
        self,
        user_id: str,
        task_id: str,
        decision_type: str,
        object_ref: ObjectRef,
        preference_value: dict[str, Any],
        quote: str = "",
    ) -> None:
        """记录用户一次独立选择/示范 (机器人自己执行不调用此方法)。"""
        event_id = _event_id(user_id, task_id, f"choice:{decision_type}:{quote}")
        if self._memory.get_evidence(event_id) is not None:
            return
        self._memory.record_evidence(EvidenceEvent(
            event_id=event_id,
            user_id=user_id,
            task_id=task_id,
            kind="choice",
            quote=quote,
            decision_type=decision_type,
            object_ref=object_ref,
            preference_value=preference_value,
        ))

    def induce_candidates(
        self, user_id: str, decision_type: str, threshold: int = 2
    ) -> list[PreferenceRule]:
        """从多次一致的独立选择中归纳候选规则 (status=candidate, 不自动生效)。"""
        choices = self._memory.get_user_choices(user_id, decision_type, kind="choice")
        buckets: dict[tuple, list[EvidenceEvent]] = {}
        for e in choices:
            key = _value_key(e.preference_value)
            buckets.setdefault(key, []).append(e)

        rules: list[PreferenceRule] = []
        for key, events in buckets.items():
            if len(events) < threshold:
                continue
            obj_ids = sorted({oid for ev in events for oid in ev.object_ref.object_ids})
            rule = PreferenceRule(
                rule_id="",
                user_id=user_id,
                status="candidate",
                decision_type=decision_type,
                object_ref=ObjectRef(object_ids=obj_ids),
                preference_value=dict(events[0].preference_value),
                scope="long_term",
                confidence=min(0.9, 0.4 + 0.2 * len(events)),
                reinforce_count=len(events),
                evidence=[EvidenceRef(event_id=e.event_id, kind="choice", quote=e.quote) for e in events],
            )
            rule.rule_id = _make_rule_id()
            rules.append(rule)
            user_mem = self._memory.get_user_memory(user_id, create=True)
            user_mem.preference_rules.append(rule)
        return rules

    # ------------------------------------------------------------------
    # 提取路径
    # ------------------------------------------------------------------

    def _extract_with_llm(self, user_id, command, task_type, scope_hint, catalog):
        from homeplan_agent.schemas.preference_schema import PreferenceChangeSuggestion
        system = (
            "你是家庭机器人偏好提取器。从用户发言中提取偏好变更, 输出 JSON。\n"
            "字段: change_type(add_long_term/add_temporary/revoke/supersede/none), "
            "decision_type(placement_target/skip_object/cleaning_order), activity(收纳类统一填 tidy_up), "
            "object_ids(引用场景目录中的 object_id, 无则空数组), category(场景英文类别如 Mug/Cup), "
            "preference_value(如 {target_receptacle: 位置} 或 {skip: true}), "
            "scope(long_term/task_temporary), supersedes_rule_id, reason, confidence。\n"
            "规则:\n"
            "1. '以后/平时/总是/习惯'=长期, '今天/这次/先留着/暂时'=临时; 普通动作指令 change_type=none。\n"
            "2. '只有X放Y, 其他照旧' → 仅对X建对象特例(object_ids=[X]), change_type=add_long_term, 不修改类别规则。\n"
            "3. '以后我的X都改放Y' → 替代同范围旧规则(change_type=supersede)。\n"
            "4. 物品尽量引用场景目录里的 object_id; 无法定位则用英文 category 表示类别。\n"
            "5. '留桌上/不用收/别动' → preference_value={skip:true}。\n"
            "6. 只归纳到证据支持的范围; owner 字段留空(由系统确定)。"
        )
        try:
            user_prompt = (
                f"[agent=preference_extractor]\n"
                f"发言: {command}\n任务类型: {task_type}\n范围提示: {scope_hint}\n"
                f"场景物品目录: {catalog if catalog else '（无场景目录）'}"
            )
            result = self._llm.chat_with_json(
                [{"role": "system", "content": system},
                 {"role": "user", "content": user_prompt}],
                temperature=0.0,
            )
            return PreferenceChangeSuggestion.model_validate(result)
        except Exception as e:
            print(f"[PreferenceExtractor] LLM extraction failed: {e}")
            return None

    def _extract_with_rules(self, user_id, command, task_type, scope_hint, catalog):
        from homeplan_agent.schemas.preference_schema import PreferenceChangeSuggestion

        # 撤销/纠正
        if any(h in command for h in _REVOKE_HINTS):
            return PreferenceChangeSuggestion(
                change_type="revoke", decision_type="placement_target",
                reason="用户明确撤销/纠正", confidence=0.7,
            )

        # 普通动作指令 (无长期/临时提示) 不写入长期规则
        if scope_hint not in ("long_term", "task_temporary"):
            return PreferenceChangeSuggestion(change_type="none", reason="普通动作指令, 不提取长期规则")

        # 用语义映射器识别物品 (物品取自场景, 中英文映射)
        mapped = self._object_mapper.map_mentions(command, catalog, task_type, user_id)
        if not mapped:
            return PreferenceChangeSuggestion(change_type="none", reason="未识别到对象")

        obj = mapped[0]
        object_ids, category = self._object_range(obj)

        # 跳过/留在原地
        if any(h in command for h in _SKIP_HINTS):
            return PreferenceChangeSuggestion(
                change_type="add_temporary" if scope_hint == "task_temporary" else "add_long_term",
                decision_type="placement_target",
                activity="tidy_up",
                object_ids=object_ids,
                category=category,
                preference_value={"skip": True},
                scope=scope_hint,
                reason="用户要求该对象跳过/留在原地", confidence=0.6,
            )

        # 收纳目的地
        target = _find_target(command)
        if target:
            return PreferenceChangeSuggestion(
                change_type="add_long_term" if scope_hint == "long_term" else "add_temporary",
                decision_type="placement_target",
                activity="tidy_up",
                object_ids=object_ids,
                category=category,
                preference_value={"target_receptacle": target},
                scope=scope_hint,
                reason="用户指定收纳目的地", confidence=0.6,
            )

        return PreferenceChangeSuggestion(change_type="none", reason="未匹配规则")

    # ------------------------------------------------------------------
    # 校验与写入
    # ------------------------------------------------------------------

    @staticmethod
    def _object_range(obj) -> tuple[list[str], str]:
        """从映射结果确定规则的对象范围 (object_ids 特例 / category 类别)。"""
        if obj.object_id:
            # 精确定位到场景实体 → 特例
            return [obj.object_id], obj.category
        if obj.mention and _is_specific_object(obj.mention):
            # 带颜色/限定词但未映射到实体 → 用中文提及作特例
            return [obj.mention], obj.category
        return [], obj.category

    def _validate(self, suggestion, user_id: str, scope_hint: str):
        if suggestion is None or suggestion.change_type in ("", "none"):
            return None
        if suggestion.change_type not in ("add_long_term", "add_temporary", "revoke", "supersede"):
            return None
        # owner 由可信会话确定, 忽略模型填写的身份
        suggestion.owner = user_id
        if suggestion.change_type == "add_temporary":
            suggestion.scope = "task_temporary"
        elif suggestion.change_type in ("add_long_term", "supersede"):
            suggestion.scope = "long_term"
        # 没有对象范围也没有类别 → 无法定位, 拒绝写入 (不泛化)
        if suggestion.change_type in ("add_long_term", "add_temporary", "supersede"):
            if not suggestion.object_ids and not suggestion.category:
                return None
            if not suggestion.preference_value:
                return None
        return suggestion

    def _enforce_object_scope(self, s, command: str, catalog):
        """程序级范围控制: "只有X...其他照旧" → 强制对象特例, 不泛化到类别。"""
        if "只有" in command and any(h in command for h in ["照旧", "照常", "其他"]):
            mapped = self._object_mapper.map_mentions(command, catalog, "", "")
            if mapped:
                object_ids, category = self._object_range(mapped[0])
                if object_ids:
                    s.object_ids = object_ids
                    s.category = category
                    if s.change_type == "supersede":
                        s.change_type = "add_long_term"
        return s

    def _suggestion_to_rule(self, s, user_id, task_id, scene_id, command) -> PreferenceRule | None:
        rule = PreferenceRule(
            rule_id=_make_rule_id(),
            user_id=user_id,
            status="active",
            decision_type=s.decision_type or "placement_target",
            activity=s.activity or "",
            object_ref=ObjectRef(
                object_ids=s.object_ids or [],
                category=s.category or "",
                owner=user_id,  # 物主默认 = 规则所有者 ("我的/自己的" 的物主)
            ),
            preference_value=dict(s.preference_value),
            scope=s.scope or "long_term",
            task_id=task_id if s.scope == "task_temporary" else "",
            scene_id=scene_id,
            evidence=[EvidenceRef(event_id=_event_id(user_id, task_id, command), kind="utterance", quote=command)],
            confidence=s.confidence or 0.6,
            supersedes=s.supersedes_rule_id or "",
        )
        return rule

    def _record_event(self, user_id, task_id, command, scope_hint, rule, catalog) -> None:
        mapped = self._object_mapper.map_mentions(command, catalog, "", user_id) if catalog else []
        object_ref = ObjectRef()
        if mapped:
            object_ids, category = self._object_range(mapped[0])
            object_ref = ObjectRef(object_ids=object_ids, category=category)
        event = EvidenceEvent(
            event_id=_event_id(user_id, task_id, command),
            user_id=user_id,
            task_id=task_id,
            kind="utterance",
            quote=command,
            scope_hint=scope_hint,
            object_ref=object_ref,
            decision_type=(rule.decision_type if rule else ""),
            preference_value=(dict(rule.preference_value) if rule else {}),
            processed=True,
        )
        self._memory.record_evidence(event)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _event_id(user_id: str, task_id: str, quote: str) -> str:
    raw = f"{user_id}|{task_id}|{quote}"
    return "evt_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _make_rule_id() -> str:
    import uuid
    return "rule_" + uuid.uuid4().hex[:8]


def _scope_hint(command: str) -> str:
    if any(h in command for h in _TEMPORARY_HINTS):
        return "task_temporary"
    if any(h in command for h in _LONG_TERM_HINTS):
        return "long_term"
    return "unknown"


def _is_specific_object(name: str) -> bool:
    # 带颜色/限定词 → 特例对象; 否则视为类别
    return bool(re.search(r"[蓝红绿黄白黑]|编号|那[个只]|这[个只]", name))


def _find_target(command: str) -> str:
    seps = ["放到", "放在", "放回", "放进", "收纳到", "归位到", "收进", "收在", "收到", "放"]
    for sep in seps:
        if sep in command:
            target = command.split(sep, 1)[1].strip()
            # 截断到第一个标点 (如"下柜，其他照旧" → "下柜")
            target = re.split(r"[，,。！？!?、]", target)[0].strip()
            target = re.sub(r"^(到|在|进|去)", "", target)
            for suffix in ["里", "上", "中", "内", "旁", "边", "吧", "去"]:
                if target.endswith(suffix) and len(target) > 1:
                    target = target[:-1]
            target = target.strip("了，。！？、 ")
            return target or ""
    return ""


def _value_key(value: dict[str, Any]) -> str:
    return repr(sorted((k, repr(v)) for k, v in value.items()))
