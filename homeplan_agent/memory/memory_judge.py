"""MemoryJudge — 增量记忆/偏好判断器 (KV-cache 友好)。

核心思路 (KV-cache 加速):
    每次产生新事件 (对话记录 / 任务规划路径 / 执行结果) 时, 用小模型判断
    "是否值得加入记忆 / 是否值得更新用户偏好"。

    KV-cache 复用关键在于**前缀稳定**:
        输入 = [固定 system + 记忆状态快照]  (前缀, 相对稳定, 可复用 KV cache)
             + [新增事件]                    (后缀, 每次变化, 仅需计算这部分)

    记忆状态快照是"已压缩的当前记忆" (活跃偏好规则 + 最近记忆摘要),
    而非"所有历史上下文" (后者会无限增长且使前缀频繁失效)。

    判断结果仍需程序校验 (owner 由可信会话覆盖 / 范围控制 / 去重),
    复用 PreferenceExtractor.apply_suggestion 写入偏好规则。
"""

from __future__ import annotations

import hashlib
from typing import Any

from pydantic import BaseModel, Field


class JudgeEvent(BaseModel):
    """一次待判断的新事件。"""
    event_type: str = "dialogue"  # dialogue / plan / execution_result / feedback
    task_id: str = ""
    content: str = ""             # 事件文本内容 (对话 / 规划路径摘要 / 执行结果摘要)
    extra: dict[str, Any] = Field(default_factory=dict)

    def event_id(self) -> str:
        raw = f"{self.event_type}|{self.task_id}|{self.content}"
        return "judge_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


class JudgeDecision(BaseModel):
    """小模型的判断结果 (写入前经程序校验)。"""
    worth_memory: bool = False
    memory_note: str = ""          # 值得记入长期记忆的一句话
    preference_status: str = ""
    worth_preference: bool = False
    preference_change: dict[str, Any] | None = None  # 复用 PreferenceChangeSuggestion 字段
    reason: str = ""


class MemoryJudge:
    """增量记忆判断器: 新事件 → 小模型判断 → 程序校验写入。"""

    def __init__(
        self,
        memory_manager: Any,
        llm_client: Any | None = None,
        preference_extractor: Any | None = None,
        backend: Any | None = None,
    ):
        from homeplan_agent.memory.prefix_cache_backend import OpenAICompatibleBackend
        self._memory = memory_manager
        self._llm = llm_client
        self._extractor = preference_extractor
        # 推理后端 (前缀 KV cache 抽象): 显式传入 backend, 或由 llm_client 构造默认实现
        self._backend = backend
        if self._backend is None and llm_client is not None:
            self._backend = OpenAICompatibleBackend(llm_client)
        # 前缀缓存: 状态快照 hash → 前缀 messages (避免重复构建; 真正 KV cache 由后端 prefix caching 提供)
        self._prefix_cache: dict[str, list[dict[str, str]]] = {}

    @property
    def has_llm(self) -> bool:
        """是否配置了推理后端 (无则跳过判断, 由上层回退到规则提取)。"""
        return self._backend is not None

    # ------------------------------------------------------------------
    # 前缀构建 (KV-cache 复用的关键)
    # ------------------------------------------------------------------

    def build_state_snapshot(self, user_id: str, scene_id: str) -> str:
        """构建用户记忆状态快照 (有界, 只含当前活跃规则 + 最近记忆摘要)。

        这是"前缀"的数据源。它变化时才需要重建前缀 (并触发 KV cache 失效);
        否则多次事件判断共享同一前缀, 只有后缀每次不同。
        """
        lines: list[str] = [f"用户 {user_id} 的当前记忆状态:"]

        # 活跃偏好规则 (结构化摘要)
        rules = self._memory.get_user_rules(user_id, status="active")
        if rules:
            lines.append("  已激活偏好规则:")
            for r in rules[-10:]:
                obj = r.object_ref
                obj_desc = obj.object_ids or obj.category or obj.owner or "?"
                val = r.preference_value
                lines.append(f"    - {r.decision_type} | {obj_desc} → {val} "
                             f"[{r.scope}] {r.rule_id}")
        else:
            lines.append("  无已激活偏好规则")

        # 最近成功计划 (top 5)
        user = self._memory.get_user_memory(user_id)
        if user is not None and user.successful_plans:
            lines.append("  最近成功计划:")
            for p in user.successful_plans[-5:]:
                lines.append(f"    - {p.task_type}: {' → '.join(p.skill_sequence[:6])}")

        # 最近失败经验 (top 3)
        if user is not None and user.failure_experiences:
            lines.append("  最近失败经验:")
            for f in user.failure_experiences[-3:]:
                lines.append(f"    - {f.task_type}/{f.failed_step_skill}: {f.error_category}")

        # 最近记忆条目 (top 5)
        notes = (user.memory_notes if user is not None else []) or []
        if notes:
            lines.append("  最近记忆条目:")
            for n in notes[-5:]:
                lines.append(f"    - {n.get('note', '')}")

        return "\n".join(lines)

    def build_prefix(self, user_id: str, scene_id: str) -> tuple[str, list[dict[str, str]]]:
        """构建前缀 messages, 返回 (cache_key, prefix_messages)。

        前缀 = system(判断规则) + user(状态快照)。
        状态快照不变时直接复用缓存的前缀 (文本级), 真正 token 级 KV cache
        由后端 (vLLM/SGLang prefix caching) 在共享前缀时自动复用。
        """
        snapshot = self.build_state_snapshot(user_id, scene_id)
        cache_key = hashlib.sha1(snapshot.encode("utf-8")).hexdigest()
        if cache_key not in self._prefix_cache:
            self._prefix_cache[cache_key] = [
                {"role": "system", "content": self._system_prompt()},
                {"role": "user", "content": snapshot},
            ]
        return cache_key, self._prefix_cache[cache_key]

    @staticmethod
    def _system_prompt() -> str:
        return (
            "你是家居机器人的记忆/偏好判断器。给定用户当前记忆状态和一条新事件, "
            "只在用户明确给出或改变具体取值时写入。按上次习惯执行不是新增偏好；缺少具体目的地不得写入 placement_target。\n"
            "判断该事件是否值得加入长期记忆、是否值得更新用户偏好。输出 JSON。\n"
            "字段: worth_memory(bool), memory_note(一句话记忆内容, 无则空), "
            "worth_preference(bool), preference_change(偏好变更建议, 无则 null), reason(理由)。\n"
            "preference_change 结构: {change_type: add_long_term/add_temporary/revoke/supersede/none, "
            "decision_type: placement_target/skip_object/cleaning_order, activity: 仅限用户明确指定的活动，否则空字符串, "
            "object_ids: [], category: 物体自身的英文类别（勿填任务类别或目的地类别）, preference_value: {target_receptacle: 位置} 或 {skip: true}, "
            "scope: long_term/task_temporary, supersedes_rule_id: 空, confidence: 0.0~1.0}。\n"
            "规则:\n"
            "1. 普通一次性指令不记忆; '以后/平时/总是'等=长期偏好, '今天/这次/先留着'=临时要求。\n"
            "2. 只归纳到证据支持的范围; 单对象不泛化到类别。\n"
            "3. 机器人重复执行自己的旧计划不构成新证据。\n"
            "4. 事件与已有记忆重复时不重复记忆。"
        )

    # ------------------------------------------------------------------
    # 判断入口
    # ------------------------------------------------------------------

    def judge(self, user_id: str, scene_id: str, event: JudgeEvent) -> JudgeDecision:
        """判断一个新事件是否值得记忆/更新偏好, 并落库。

        返回 JudgeDecision (同时副作用: 已写入记忆/偏好)。
        """
        decision = JudgeDecision()

        # 事件去重: 同一事件只判断一次
        eid = event.event_id()
        if self._memory.get_evidence(eid) is not None:
            decision.reason = "事件已处理 (去重)"
            return decision

        # 前缀 (复用缓存) + 后缀 (新事件)
        cache_key, prefix = self.build_prefix(user_id, scene_id)
        suffix = [{"role": "user", "content": _format_event(event)}]

        if self._backend is None:
            decision.reason = "无推理后端, 跳过判断"
            return decision

        try:
            # 通过前缀缓存后端完成推理 (vLLM/SGLang 会自动复用前缀 KV cache)
            result = self._backend.complete(prefix, suffix, prefix_key=cache_key)
            decision = JudgeDecision.model_validate(result)
        except Exception as e:
            print(f"[MemoryJudge] LLM judge failed: {e}")
            decision.reason = f"小模型判断失败: {e}"
            return decision

        # ---- 程序校验 + 写入 ----
        if decision.worth_memory and decision.memory_note:
            self._memory.add_memory_note(user_id, decision.memory_note, source_event=event.event_type)

        if (event.event_type in {"dialogue", "feedback"} and decision.worth_preference
                and decision.preference_change):
            decision.preference_status = self._apply_preference(user_id, scene_id, event, decision.preference_change)
            if decision.preference_status == "failed":
                self._memory.save()
                return decision

        # 记录事件已处理 (去重依据)
        from homeplan_agent.schemas.preference_schema import EvidenceEvent
        self._memory.record_evidence(EvidenceEvent(
            event_id=eid,
            user_id=user_id,
            task_id=event.task_id,
            kind=event.event_type,
            quote=event.content[:200],
            processed=True,
        ))
        self._memory.save()
        return decision

    def _apply_preference(self, user_id, scene_id, event, change: dict[str, Any]):
        from homeplan_agent.schemas.preference_schema import PreferenceChangeSuggestion
        try:
            suggestion = PreferenceChangeSuggestion.model_validate(change)
            if event.extra.get("declaration_only") and suggestion.change_type not in {"add_long_term", "supersede"}:
                return "unchanged"
            # owner 由可信会话确定 (不采用模型填写)
            suggestion.owner = user_id
            if self._extractor is not None:
                summary = self._extractor.apply_suggestion(
                    user_id=user_id, task_id=event.task_id, scene_id=scene_id,
                    command=event.content, suggestion=suggestion,
                    object_catalog=event.extra.get("object_catalog"),
                )
                return "saved" if any(summary.get(k) for k in ("rules_added", "rules_replaced", "rules_revoked")) else "unchanged"
            return "failed"
        except Exception as e:
            print(f"[MemoryJudge] Preference write failed: {e}")
            return "failed"


def _format_event(event: JudgeEvent) -> str:
    label = {
        "dialogue": "对话记录",
        "plan": "任务规划路径",
        "execution_result": "执行结果",
        "feedback": "人类反馈",
    }.get(event.event_type, event.event_type)
    return f"新事件 ({label}):\n{event.content}"


__all__ = ["JudgeEvent", "JudgeDecision", "MemoryJudge"]
