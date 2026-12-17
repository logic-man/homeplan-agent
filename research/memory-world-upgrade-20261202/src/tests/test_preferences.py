"""偏好管理机制测试: 提取/归纳/存储/检索/注入 + 用户隔离。

覆盖需求七的 5 个验证场景, 同时检查存储结果与送入规划器的上下文。
"""


import pytest

from homeplan_agent.memory import MemoryManager, PreferenceResolver, PreferenceExtractor
from homeplan_agent.schemas.preference_schema import (
    PreferenceRule,
    ObjectRef,
    DecisionPoint,
)


@pytest.fixture
def manager(tmp_path) -> MemoryManager:
    return MemoryManager(storage_path=str(tmp_path / "memory.json"))


@pytest.fixture
def resolver(manager) -> PreferenceResolver:
    return PreferenceResolver(manager)


@pytest.fixture
def extractor(manager) -> PreferenceExtractor:
    # 无 LLM → 规则回退路径 (确定性测试)
    return PreferenceExtractor(manager, llm_client=None)


def _add_placement_rule(manager, user_id, target, category="Cup", owner="", object_ids=None, activity="tidy_up") -> PreferenceRule:
    rule = PreferenceRule(
        user_id=user_id,
        decision_type="placement_target",
        activity=activity,
        object_ref=ObjectRef(object_ids=object_ids or [], category=category, owner=owner),
        preference_value={"target_receptacle": target},
        scope="long_term",
        evidence=[],
    )
    manager.upsert_preference_rule(rule)
    return rule


# ---------------------------------------------------------------------------
# 场景 1: 不同用户各自目的地, 提示词不含对方私有数据
# ---------------------------------------------------------------------------

def test_user_isolation_placement(manager, resolver):
    _add_placement_rule(manager, "xiaolin", "厨房上柜", category="Cup", owner="xiaolin")
    _add_placement_rule(manager, "xiaozhou", "咖啡机旁", category="Cup", owner="xiaozhou")
    manager.save()

    r_lin = resolver.resolve("xiaolin", "home_01", "tidy_up", "t1",
                             DecisionPoint(object_id="mug_lin", category="Cup", owner="xiaolin"))
    r_zhou = resolver.resolve("xiaozhou", "home_01", "tidy_up", "t1",
                              DecisionPoint(object_id="mug_zhou", category="Cup", owner="xiaozhou"))

    assert r_lin.resolved_value == {"target_receptacle": "厨房上柜"}
    assert r_zhou.resolved_value == {"target_receptacle": "咖啡机旁"}

    # 送入规划器的上下文中, 小林的结果不含小周的私有目的地
    text_lin = resolver.format_for_prompt([r_lin])
    assert "厨房上柜" in text_lin
    assert "咖啡机旁" not in text_lin
    text_zhou = resolver.format_for_prompt([r_zhou])
    assert "咖啡机旁" in text_zhou
    assert "厨房上柜" not in text_zhou


# ---------------------------------------------------------------------------
# 场景 2: 本次例外 (临时要求) vs 长期规则, 暂停恢复/新任务
# ---------------------------------------------------------------------------

def test_temporary_exception_vs_long_term(manager, resolver, extractor):
    _add_placement_rule(manager, "xiaolin", "厨房上柜", category="Cup", owner="xiaolin")
    manager.save()

    # "这次蓝杯留桌上" → 临时 skip 要求 (关联任务 task_T1)
    summary = extractor.extract("xiaolin", "task_T1", "这次蓝杯留桌上", task_type="tidy_up")
    manager.save()
    assert summary["rules_added"] == 1

    dp = DecisionPoint(object_id="蓝杯", category="Cup", owner="xiaolin")

    # 当前任务 task_T1 (含暂停恢复): 临时要求仍有效
    r1 = resolver.resolve("xiaolin", "home_01", "tidy_up", "task_T1", dp)
    assert r1.matched and r1.resolved_value.get("skip") is True
    assert r1.scope == "task_temporary"

    # 新任务 task_T2: 恢复长期规则
    r2 = resolver.resolve("xiaolin", "home_01", "tidy_up", "task_T2", dp)
    assert r2.matched
    assert r2.resolved_value.get("target_receptacle") == "厨房上柜"
    assert r2.scope == "long_term"


# ---------------------------------------------------------------------------
# 场景 3: 对象特例优先于类别规则; 端咖啡不注入收纳偏好
# ---------------------------------------------------------------------------

def test_specific_over_category_and_serve(manager, resolver):
    _add_placement_rule(manager, "xiaolin", "上柜", category="Cup", owner="xiaolin")
    _add_placement_rule(manager, "xiaolin", "下柜", category="Cup", owner="xiaolin",
                        object_ids=["蓝杯"])
    manager.save()

    # 蓝杯 (特例) 优先于类别规则
    r_blue = resolver.resolve("xiaolin", "home_01", "tidy_up", "t1",
                              DecisionPoint(object_id="蓝杯", category="Cup", owner="xiaolin"))
    assert r_blue.resolved_value["target_receptacle"] == "下柜"

    # 其他马克杯仍用类别通用规则
    r_red = resolver.resolve("xiaolin", "home_01", "tidy_up", "t1",
                             DecisionPoint(object_id="红杯", category="Cup", owner="xiaolin"))
    assert r_red.resolved_value["target_receptacle"] == "上柜"

    # 端咖啡 (activity=serve) 不注入收纳偏好
    r_serve = resolver.resolve("xiaolin", "home_01", "serve", "t1",
                               DecisionPoint(object_id="蓝杯", category="Cup", owner="xiaolin"))
    assert not r_serve.matched


# ---------------------------------------------------------------------------
# 场景 4: 纠正/替代后立即生效; 重复对话不重复生成
# ---------------------------------------------------------------------------

def test_supersede_and_dedup(manager, resolver, extractor):
    rule = _add_placement_rule(manager, "xiaolin", "上柜", category="Mug", owner="xiaolin")
    rid = rule.rule_id
    manager.save()

    # "以后我的马克杯都改放下柜" → 替代同范围旧规则
    extractor.extract("xiaolin", "t1", "以后我的马克杯都改放下柜", task_type="tidy_up")
    manager.save()

    r = resolver.resolve("xiaolin", "home_01", "tidy_up", "t1",
                         DecisionPoint(object_id="马克杯", category="Mug", owner="xiaolin"))
    assert r.resolved_value["target_receptacle"] == "下柜"

    # 旧规则被替代 (superseded), 检索不再命中
    user = manager.get_user_memory("xiaolin")
    old = next(x for x in user.preference_rules if x.rule_id == rid)
    assert old.status == "superseded"
    assert manager.get_user_rules("xiaolin", status="active")[0].preference_value["target_receptacle"] == "下柜"

    # 重复处理同一条对话 → 去重, 不重复生成规则
    n_before = len(user.preference_rules)
    summary = extractor.extract("xiaolin", "t1", "以后我的马克杯都改放下柜", task_type="tidy_up")
    assert summary["event"] == "duplicate"
    assert len(user.preference_rules) == n_before


def test_revoke_rule(manager, resolver, extractor):
    rule = _add_placement_rule(manager, "xiaolin", "上柜", category="Cup", owner="xiaolin")
    manager.save()
    # 直接撤销 (用户纠正)
    assert manager.revoke_rule("xiaolin", rule.rule_id)
    r = resolver.resolve("xiaolin", "home_01", "tidy_up", "t1",
                         DecisionPoint(object_id="杯", category="Cup", owner="xiaolin"))
    assert not r.matched


# ---------------------------------------------------------------------------
# 场景 5: 切换用户 / 身份未知 / 代他人 → 不跨用户; 机器人动作不计数
# ---------------------------------------------------------------------------

def test_user_switch_no_cross_read(manager, resolver):
    _add_placement_rule(manager, "xiaolin", "上柜", category="Cup", owner="xiaolin")
    manager.save()

    # 切换用户: 小周读不到小林的私有规则
    r_zhou = resolver.resolve("xiaozhou", "home_01", "tidy_up", "t1",
                              DecisionPoint(object_id="mug", category="Cup", owner="xiaozhou"))
    assert not r_zhou.matched

    # 身份未知: 无私有偏好, 只可用共享 (这里共享也为空)
    r_unknown = resolver.resolve("", "home_01", "tidy_up", "t1",
                                 DecisionPoint(object_id="mug", category="Cup", owner=""))
    assert not r_unknown.matched


def test_shared_rule_visible_to_all_but_private_not(manager, resolver):
    _add_placement_rule(manager, "xiaolin", "上柜", category="Cup", owner="xiaolin")
    manager.add_shared_rule(PreferenceRule(
        user_id="home", decision_type="placement_target", activity="tidy_up",
        object_ref=ObjectRef(category="Bowl"),
        preference_value={"target_receptacle": "碗柜"}, scope="shared_default",
    ))
    manager.save()

    # 小周 (无私有碗规则) 命中共享规则
    r = resolver.resolve("xiaozhou", "home_01", "tidy_up", "t1",
                         DecisionPoint(object_id="bowl_1", category="Bowl", owner=""))
    assert r.matched and r.resolved_value["target_receptacle"] == "碗柜"
    assert r.scope == "shared_default"

    # 但共享规则不影响小林的杯子私有规则 (杯子用私有, 不用共享碗柜)
    r_cup = resolver.resolve("xiaolin", "home_01", "tidy_up", "t1",
                             DecisionPoint(object_id="cup_1", category="Cup", owner="xiaolin"))
    assert r_cup.resolved_value["target_receptacle"] == "上柜"


def test_robot_actions_do_not_inflate_evidence(manager, extractor):
    # 用户独立示范/选择事件才计入证据; 相同事件去重
    extractor.record_user_choice("xiaolin", "t1", "placement_target",
                                 ObjectRef(object_ids=["蓝杯"]),
                                 {"target_receptacle": "上柜"}, quote="用户示范: 蓝杯放上柜")
    extractor.record_user_choice("xiaolin", "t1", "placement_target",
                                 ObjectRef(object_ids=["蓝杯"]),
                                 {"target_receptacle": "上柜"}, quote="用户示范: 蓝杯放上柜")
    assert len(manager.get_user_choices("xiaolin", "placement_target")) == 1

    # 单次选择不足以归纳候选 (阈值 2)
    assert extractor.induce_candidates("xiaolin", "placement_target", threshold=2) == []

    # 第二次独立选择 (不同事件) 后归纳出候选规则, 且状态为 candidate (不自动生效)
    extractor.record_user_choice("xiaolin", "t2", "placement_target",
                                 ObjectRef(object_ids=["蓝杯"]),
                                 {"target_receptacle": "上柜"}, quote="再次示范: 蓝杯放上柜")
    candidates = extractor.induce_candidates("xiaolin", "placement_target", threshold=2)
    assert len(candidates) == 1
    assert candidates[0].status == "candidate"
    # candidate 不参与 active 检索
    assert manager.get_user_rules("xiaolin", status="active") == []


# ---------------------------------------------------------------------------
# 提取正确性 (规则回退路径)
# ---------------------------------------------------------------------------

def test_extract_long_term_rule(manager, extractor):
    summary = extractor.extract("xiaolin", "t1", "以后我的马克杯放到厨房上柜", task_type="tidy_up")
    assert summary["rules_added"] == 1
    rules = manager.get_user_rules("xiaolin")
    assert len(rules) == 1
    r = rules[0]
    assert r.decision_type == "placement_target"
    assert r.object_ref.category == "Mug"  # 马克杯 → Mug (中英文映射)
    assert r.object_ref.owner == "xiaolin"
    assert r.preference_value == {"target_receptacle": "厨房上柜"}
    assert r.scope == "long_term"
    # 证据可追溯
    assert r.evidence and r.evidence[0].quote == "以后我的马克杯放到厨房上柜"


def test_object_taken_from_scene_catalog(manager, extractor):
    """物品取自场景: 场景目录有"马克杯"别名 → 规则引用场景实体稳定ID, 不硬编码。"""
    catalog = [
        {"object_id": "Mug|1", "name": "Mug", "category": "Mug",
         "aliases": ["mug", "马克杯"], "node_type": "object"},
    ]
    extractor.extract("xiaolin", "t1", "以后我的马克杯放到上柜",
                      task_type="tidy_up", object_catalog=catalog)
    rules = manager.get_user_rules("xiaolin")
    assert len(rules) == 1
    assert rules[0].object_ref.object_ids == ["Mug|1"]  # 定位到场景实体
    assert rules[0].object_ref.category == "Mug"


def test_extract_plain_command_not_recorded(manager, extractor):
    # 普通动作指令 (无长期/临时提示) 不写规则
    summary = extractor.extract("xiaolin", "t1", "把杯子放到水槽里", task_type="pick_and_place")
    assert summary["rules_added"] == 0
    assert manager.get_user_rules("xiaolin") == []


# ---------------------------------------------------------------------------
# 注入链路: resolver → memory_context → builder → 送入规划器的 grounding 上下文
# ---------------------------------------------------------------------------

def test_preference_injected_into_planner_context(manager, resolver):
    from homeplan_agent.scene_graph.scene_grounding_context import SceneGroundingContextBuilder
    from homeplan_agent.schemas.scene_grounding import TaskRelevantSubgraph, RelevantNode
    from homeplan_agent.runtime.grounding_pipeline import build_grounding_prompt_section

    _add_placement_rule(manager, "xiaolin", "厨房上柜", category="Cup", owner="xiaolin")
    manager.save()

    subgraph = TaskRelevantSubgraph(
        scene_id="home_01", task_query="按我的习惯收杯子", task_type="tidy_up",
        source_candidates=[RelevantNode(
            node_id="mug_07", node_type="object", name="马克杯",
            properties={"category": "Cup"}, relevance_score=0.9,
        )],
    )
    dp = DecisionPoint(object_id="mug_07", category="Cup", owner="xiaolin")
    results = resolver.resolve_all("xiaolin", "home_01", "tidy_up", "t1", [dp])

    memory_context = {"preference_summary": resolver.format_for_prompt(results)}
    builder = SceneGroundingContextBuilder()
    ctx = builder.build(subgraph, memory_context=memory_context)
    prompt_text = build_grounding_prompt_section(ctx)

    # 最终送入规划器的上下文中包含解析后的偏好, 不含对方私有数据
    assert "厨房上柜" in prompt_text
    assert "mug_07" in prompt_text
    assert "咖啡机旁" not in prompt_text
