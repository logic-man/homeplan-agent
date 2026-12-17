"""Tests for v2.0 memory system: robot profile, skill registry, scene memory,
user isolation, defect fixes (preference chain / failure patterns / corruption backup).
"""

import json
from pathlib import Path

import pytest

from homeplan_agent.memory.memory_manager import MemoryManager
from homeplan_agent.memory.memory_updater import MemoryUpdater
from homeplan_agent.schemas.memory_schema import (
    UserPreferenceEntry,
    SuccessfulPlanTemplate,
)
from homeplan_agent.scene_graph.scene_graph_schema import (
    HomeSceneGraph,
    SceneNode,
    SceneEdge,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def store_path(tmp_path) -> Path:
    return tmp_path / "memory.json"


@pytest.fixture
def manager(store_path) -> MemoryManager:
    return MemoryManager(storage_path=str(store_path))


@pytest.fixture
def scene_graph() -> HomeSceneGraph:
    """厨房场景: 房间 + 冰箱 + 鸡蛋(在冰箱内) + 桌台 + 杯子(在桌台上)。"""
    nodes = [
        SceneNode(node_id="room_kitchen_1", node_type="room", name="厨房",
                  properties={"room_type": "kitchen", "privacy_level": "shared"}),
        SceneNode(node_id="Fridge|1", node_type="furniture", name="冰箱",
                  properties={"category": "Fridge", "openable": True, "open": False}),
        SceneNode(node_id="Egg|1", node_type="object", name="鸡蛋",
                  properties={"category": "Egg", "pickupable": True, "visible": True}),
        SceneNode(node_id="DiningTable|1", node_type="furniture", name="餐桌",
                  properties={"category": "DiningTable", "receptacle": True}),
        SceneNode(node_id="Cup|1", node_type="object", name="杯子",
                  properties={"category": "Cup", "pickupable": True, "visible": True}),
        SceneNode(node_id="robot_001", node_type="robot", name="AI2-THOR Agent",
                  properties={}),
    ]
    edges = [
        SceneEdge(source="room_kitchen_1", relation="contains", target="Fridge|1"),
        SceneEdge(source="room_kitchen_1", relation="contains", target="DiningTable|1"),
        SceneEdge(source="Egg|1", relation="inside", target="Fridge|1"),
        SceneEdge(source="Cup|1", relation="on", target="DiningTable|1"),
        SceneEdge(source="robot_001", relation="visible", target="Cup|1"),
    ]
    return HomeSceneGraph(scene_id="FloorPlan_Test", nodes=nodes, edges=edges)


# ---------------------------------------------------------------------------
# 1. 机器人核心定义
# ---------------------------------------------------------------------------

def test_robot_profile_registration_and_summary(manager):
    profile = {
        "robot_id": "robot_001",
        "name": "小家助",
        "version": "1.2.0",
        "identity": {"role": "家庭服务机器人", "service_target": "家庭成员"},
        "interaction_style": {"tone": "友好、简洁", "confirmation_level": "medium"},
        "hardware_capabilities": ["单臂抓取", "全屋导航"],
    }
    manager.register_robot_profile(profile)
    manager.save()

    # 重新加载, 档案持久化
    reloaded = MemoryManager(storage_path=manager._path.__str__())
    assert reloaded.get_robot_profile() is not None
    assert reloaded.get_robot_profile().name == "小家助"
    assert reloaded.get_robot_profile().version == "1.2.0"

    summary = reloaded.get_robot_identity_summary()
    assert "小家助" in summary and "家庭服务机器人" in summary


def test_skill_registry_registration_and_usage(manager):
    stats = manager.register_skills([
        {"skill": "navigate", "description": "导航", "required_args": ["target"],
         "preconditions": ["scene_loaded"], "effects": ["robot_at_target"], "risk_level": "low"},
        {"skill": "grasp", "description": "抓取", "required_args": ["object_id"],
         "preconditions": ["robot_close_to_object"], "effects": ["robot_holding_object"],
         "risk_level": "medium"},
    ])
    assert stats["registered"] == 2

    # 重复注册 → 更新而非重复添加
    stats2 = manager.register_skills([{"skill": "grasp", "description": "抓取物体"}])
    assert stats2["updated"] == 1
    assert len(manager.get_skill_registry()) == 2

    manager.mark_skills_used(["grasp"])
    assert manager.get_skill_registry()["grasp"].use_count == 1


# ---------------------------------------------------------------------------
# 2. 场景与物体状态记忆
# ---------------------------------------------------------------------------

def test_scene_memory_stable_ids_and_relations(manager, scene_graph):
    stats = manager.update_scene_memory(scene_graph, source="scene_graph_build", home_id="home_1")
    assert stats["objects_new"] == 4  # Fridge/Egg/Table/Cup (不含房间与机器人)
    assert stats["rooms"] == 1
    assert stats["relations"] == 5

    scene = manager.get_scene_memory("FloorPlan_Test")
    assert scene is not None
    # 稳定ID
    assert "Egg|1" in scene.objects and "Cup|1" in scene.objects
    # 位置 (来自 on/inside 边)
    assert scene.objects["Egg|1"].location == "Fridge|1"
    assert scene.objects["Cup|1"].location == "DiningTable|1"
    # 房间归属 (来自 contains 边)
    assert scene.objects["Fridge|1"].room_id == "room_kitchen_1"
    # 关系表
    assert any(r.relation == "inside" and r.source == "Egg|1" for r in scene.relations)

    # 动作结束更新: 鸡蛋被移到桌台上
    moved = HomeSceneGraph(
        scene_id="FloorPlan_Test",
        nodes=scene_graph.nodes,
        edges=[
            SceneEdge(source="room_kitchen_1", relation="contains", target="Fridge|1"),
            SceneEdge(source="room_kitchen_1", relation="contains", target="DiningTable|1"),
            SceneEdge(source="Egg|1", relation="on", target="DiningTable|1"),
            SceneEdge(source="Cup|1", relation="on", target="DiningTable|1"),
        ],
    )
    manager.update_scene_memory(moved, source="action_end")
    scene2 = manager.get_scene_memory("FloorPlan_Test")
    assert scene2.objects["Egg|1"].location == "DiningTable|1"
    assert scene2.objects["Egg|1"].observation_source == "action_end"
    assert scene2.objects["Egg|1"].observation_count == 2
    # 机器人瞬时观测边 (visible) 未再观测 → 被清除
    assert not any(r.relation == "visible" for r in scene2.relations)
    # 场景之间隔离: 其他场景不受影响
    assert manager.get_scene_memory("FloorPlan_Other") is None


def test_scene_key_unification(manager, scene_graph):
    """规划阶段 (home_id 键) 与执行阶段 (FloorPlan 键) 统一到同一场景桶。"""
    # 规划阶段: graph.scene_id = FloorPlan_Test, 记忆键用 home_id
    manager.update_scene_memory(scene_graph, source="scene_graph_build", scene_key="home_01")
    assert "FloorPlan_Test" not in manager._store.scenes
    scene = manager.get_scene_memory("home_01")
    assert scene is not None and "Egg|1" in scene.objects

    # 执行阶段: 同一物理场景的图 (scene_id=FloorPlan_Test) 也归入 home_01 桶
    manager.update_scene_memory(scene_graph, source="action_end", scene_key="home_01")
    assert len(manager._store.scenes) == 1  # 不产生第二个桶
    assert manager.get_scene_memory("home_01").objects["Egg|1"].observation_count == 2


# ---------------------------------------------------------------------------
# 3. 用户隔离
# ---------------------------------------------------------------------------

def test_user_memory_isolation(manager):
    manager.add_preference("user_a", UserPreferenceEntry(
        category="object_placement", description="杯子放在餐桌右侧", confidence=0.8))
    manager.add_successful_plan("user_a", SuccessfulPlanTemplate(
        task_type="pick_and_place", goal_description="拿鸡蛋",
        skill_sequence=["navigate", "grasp", "place"], scene_id="FloorPlan_Test"))
    manager.save()

    # user_b 完全看不到 user_a 的偏好/计划
    assert manager.get_relevant_preferences("user_b", "pick_and_place") == []
    assert manager.get_similar_successful_plan("user_b", "pick_and_place") is None
    assert manager.get_failure_patterns("user_b", "pick_and_place") == []
    assert manager.list_user_ids() == ["user_a"]

    # user_a 可以看到
    prefs = manager.get_relevant_preferences("user_a", "pick_and_place")
    assert len(prefs) == 1 and prefs[0].user_id == "user_a"
    assert manager.get_similar_successful_plan("user_a", "pick_and_place") is not None

    # 记忆上下文同样隔离
    ctx_a = manager.get_memory_context("user_a", "FloorPlan_Test", "pick_and_place")
    ctx_b = manager.get_memory_context("user_b", "FloorPlan_Test", "pick_and_place")
    assert len(ctx_a["preferences"]) == 1
    assert ctx_b["preferences"] == [] and ctx_b["similar_plan"] is None


def test_preference_confidence_accumulates(manager):
    for _ in range(3):
        manager.add_preference("user_a", UserPreferenceEntry(
            category="object_placement", description="杯子放在餐桌右侧"))
    user = manager.get_user_memory("user_a")
    assert len(user.preferences) == 1  # 合并
    # 初始0.5, 后续两次各增强0.2 → 0.9 (上限1.0)
    assert user.preferences[0].confidence == pytest.approx(0.9)
    assert user.preferences[0].reinforce_count == 3


# ---------------------------------------------------------------------------
# 4. 缺陷修复
# ---------------------------------------------------------------------------

def test_failure_patterns_filter_by_task_type_not_empty_skill(manager):
    """v1 缺陷: get_failure_patterns("") 按 skill='' 过滤永远为空 → 现在按 user+task_type 过滤。"""
    updater = MemoryUpdater(manager, user_id="user_a", scene_id="FloorPlan_Test")
    fake_report = _FakeReport()
    updater.update_after_task(
        final_result={"task_id": "t1", "task_type": "pick_and_place", "status": "FAILED",
                      "user_command": "拿鸡蛋"},
        execution_report=fake_report,
        error_classifications=[{"category": "object_not_visible", "recovery_strategy": "scan_area"}],
        record_plan=False,
    )
    patterns = manager.get_failure_patterns("user_a", task_type="pick_and_place")
    assert len(patterns) == 1
    assert patterns[0].error_category == "object_not_visible"  # 不再恒为 unknown
    assert patterns[0].user_id == "user_a"


def test_preference_extracted_from_human_feedback(manager):
    """v1 缺陷: 偏好永远写不进去 → 人类反馈现在会抽取为偏好。"""
    updater = MemoryUpdater(manager, user_id="user_a", scene_id="FloorPlan_Test")
    summary = updater.update_after_task(
        final_result={"task_id": "t1", "task_type": "pick_and_place", "status": "SUCCESS",
                      "user_command": "拿鸡蛋", "final_skill_sequence": ["navigate", "grasp"]},
        human_feedback={"type": "correction", "description": "以后不要把鸡蛋放冰箱门上，请放在冰箱内部"},
        record_plan=True,
    )
    assert summary["preferences_added"] == 1
    assert summary["feedback_recorded"] == 1
    prefs = manager.get_relevant_preferences("user_a", "pick_and_place")
    assert any("鸡蛋" in p.description for p in prefs)
    # 其他用户隔离
    assert manager.get_relevant_preferences("user_b", "pick_and_place") == []


def test_corrupted_memory_file_backed_up(store_path):
    """v1 缺陷: 损坏文件被静默清零 → 现在备份。"""
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text("{ not valid json !!", encoding="utf-8")

    manager = MemoryManager(storage_path=str(store_path))
    assert manager.get_robot_profile() is None  # 新空存储
    backups = list(store_path.parent.glob("memory.json.corrupt-*"))
    assert len(backups) == 1  # 损坏文件已备份


def test_v1_migration(store_path):
    """v1 记忆文件自动迁移到 v2 (legacy 用户桶), 不丢失。"""
    v1 = {
        "version": "1.0",
        "user_preferences": [{
            "preference_id": "pref_x", "category": "object_placement",
            "description": "旧偏好", "confidence": 0.7,
        }],
        "successful_plans": [{
            "template_id": "tmpl_x", "task_type": "pick_and_place",
            "goal_description": "test", "skill_sequence": ["navigate", "grasp", "place"],
            "success_count": 1,
        }],
        "failure_experiences": [],
        "human_feedback": [],
        "stable_object_positions": {
            "Cup|1": {"location": "Sink", "receptacle_id": "Sink", "last_seen": "2026-05-13"}
        },
        "last_updated": "2026-05-13",
    }
    store_path.parent.mkdir(parents=True, exist_ok=True)
    store_path.write_text(json.dumps(v1, ensure_ascii=False), encoding="utf-8")

    manager = MemoryManager(storage_path=str(store_path))
    legacy = manager.get_user_memory("legacy")
    assert legacy is not None
    assert len(legacy.preferences) == 1 and legacy.preferences[0].user_id == "legacy"
    assert len(legacy.successful_plans) == 1
    scene = manager.get_scene_memory("legacy")
    assert scene is not None and "Cup|1" in scene.objects
    # 新用户不受 legacy 数据影响
    assert manager.get_relevant_preferences("user_new", "pick_and_place") == []


class _FakeStep:
    step_id = "step_2"
    skill = "grasp"
    success = False


class _FakeReport:
    """模拟失败的执行报告。"""
    success = False
    failed_step_id = "step_2"
    failure_reason = "object 不可见: Egg|1 not visible"
    step_results = [_FakeStep()]
