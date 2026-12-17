"""MemoryJudge 增量记忆/偏好判断器测试。

覆盖: 前缀构建与复用 (KV-cache 前提)、小模型判断、偏好写入、记忆条目写入、事件去重。
"""


import pytest

from homeplan_agent.memory import MemoryManager, MemoryJudge, JudgeEvent, PreferenceExtractor


class FakeJudgeLLM:
    """返回固定判断结果的小模型 (用于确定性测试)。"""

    def __init__(self, decision: dict):
        self._decision = decision
        self.calls: list[list[dict]] = []

    def chat_with_json(self, messages, temperature=0.0, **kwargs):
        self.calls.append(messages)
        return dict(self._decision)


@pytest.fixture
def manager(tmp_path) -> MemoryManager:
    return MemoryManager(storage_path=str(tmp_path / "memory.json"))


@pytest.fixture
def extractor(manager) -> PreferenceExtractor:
    return PreferenceExtractor(manager, llm_client=None)


def _make_judge(manager, extractor, decision) -> tuple[MemoryJudge, FakeJudgeLLM]:
    fake = FakeJudgeLLM(decision)
    judge = MemoryJudge(manager, llm_client=fake, preference_extractor=extractor)
    return judge, fake


def _pref_change() -> dict:
    return {
        "change_type": "add_long_term",
        "decision_type": "placement_target",
        "activity": "tidy_up",
        "object_ids": [],
        "category": "Mug",
        "preference_value": {"target_receptacle": "上柜"},
        "scope": "long_term",
        "confidence": 0.8,
    }


# ---------------------------------------------------------------------------
# 1. 前缀构建与 KV-cache 复用前提
# ---------------------------------------------------------------------------

def test_prefix_reused_when_state_unchanged(manager, extractor):
    judge, fake = _make_judge(manager, extractor, {
        "worth_memory": False, "worth_preference": False, "reason": "无",
    })
    e1 = JudgeEvent(event_type="dialogue", task_id="t1", content="你好")
    e2 = JudgeEvent(event_type="dialogue", task_id="t2", content="把杯子放桌上")

    judge.judge("xiaolin", "home", e1)
    judge.judge("xiaolin", "home", e2)

    # 状态未变 → 前缀缓存只有 1 个条目 (两次事件共享同一前缀)
    assert len(judge._prefix_cache) == 1


def test_prefix_rebuilt_after_preference_write(manager, extractor):
    judge, fake = _make_judge(manager, extractor, {
        "worth_memory": False, "worth_preference": True,
        "preference_change": _pref_change(), "reason": "长期偏好",
    })
    e = JudgeEvent(event_type="dialogue", task_id="t1", content="以后马克杯放上柜")

    judge.judge("xiaolin", "home", e)
    n_after_first = len(judge._prefix_cache)

    # 第二次判断: 状态已变 (新增了偏好规则) → 前缀重建
    judge.judge("xiaolin", "home", JudgeEvent(event_type="dialogue", task_id="t2", content="杯子放哪"))
    assert len(judge._prefix_cache) == n_after_first + 1


def test_snapshot_contains_active_rules(manager, extractor):
    judge, _ = _make_judge(manager, extractor, {"worth_memory": False, "worth_preference": False, "reason": ""})
    _ = judge
    # 写入一条规则后, 快照应包含它
    judge._memory.upsert_preference_rule(_rule("xiaolin"))
    snapshot = judge.build_state_snapshot("xiaolin", "home")
    assert "placement_target" in snapshot
    assert "上柜" in snapshot


# ---------------------------------------------------------------------------
# 2. 判断 → 写入
# ---------------------------------------------------------------------------

def test_judge_writes_preference_rule(manager, extractor):
    judge, fake = _make_judge(manager, extractor, {
        "worth_memory": False, "worth_preference": True,
        "preference_change": _pref_change(), "reason": "长期偏好",
    })
    decision = judge.judge("xiaolin", "home",
                           JudgeEvent(event_type="dialogue", task_id="t1", content="以后马克杯放上柜"))
    assert decision.worth_preference is True
    rules = manager.get_user_rules("xiaolin")
    assert len(rules) == 1
    assert rules[0].object_ref.category == "Mug"
    assert rules[0].preference_value == {"target_receptacle": "上柜"}


def test_judge_writes_memory_note(manager, extractor):
    judge, _ = _make_judge(manager, extractor, {
        "worth_memory": True, "memory_note": "用户偏好把杯子放上柜",
        "worth_preference": False, "reason": "",
    })
    judge.judge("xiaolin", "home",
                JudgeEvent(event_type="dialogue", task_id="t1", content="习惯把杯子放上柜"))
    notes = manager.get_memory_notes("xiaolin")
    assert len(notes) == 1
    assert notes[0]["note"] == "用户偏好把杯子放上柜"


def test_event_dedup_no_repeat(manager, extractor):
    judge, fake = _make_judge(manager, extractor, {
        "worth_memory": True, "memory_note": "值得记", "worth_preference": False, "reason": "",
    })
    event = JudgeEvent(event_type="dialogue", task_id="t1", content="把杯子放上柜")
    judge.judge("xiaolin", "home", event)
    n_calls = len(fake.calls)
    n_notes = len(manager.get_memory_notes("xiaolin"))

    # 同一事件再次判断 → 去重, 不重复调用 LLM, 不重复写记忆
    decision2 = judge.judge("xiaolin", "home", event)
    assert len(fake.calls) == n_calls
    assert len(manager.get_memory_notes("xiaolin")) == n_notes
    assert "去重" in decision2.reason


def test_judge_without_llm_skips(manager, extractor):
    judge = MemoryJudge(manager, llm_client=None, preference_extractor=extractor)
    assert judge.has_llm is False
    decision = judge.judge("xiaolin", "home",
                           JudgeEvent(event_type="dialogue", task_id="t1", content="x"))
    assert "无推理后端" in decision.reason
    assert manager.get_user_rules("xiaolin") == []


def _rule(user_id: str):
    from homeplan_agent.schemas.preference_schema import PreferenceRule, ObjectRef
    return PreferenceRule(
        user_id=user_id, decision_type="placement_target", activity="tidy_up",
        object_ref=ObjectRef(category="Mug", owner=user_id),
        preference_value={"target_receptacle": "上柜"}, scope="long_term",
    )


def test_absent_superseded_rule_is_valid_for_a_new_preference():
    from homeplan_agent.schemas.preference_schema import PreferenceChangeSuggestion
    suggestion = PreferenceChangeSuggestion(change_type="add_long_term", supersedes_rule_id=None)
    assert not suggestion.supersedes_rule_id
