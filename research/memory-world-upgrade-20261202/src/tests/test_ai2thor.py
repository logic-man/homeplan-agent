import pytest
import sys
from pathlib import Path

# 确保导入路径包含项目根目录
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder

pytestmark = pytest.mark.ai2thor


def test_sequential_actions_headless():
    print("=== 开始无头模式连续动作可行性测试 ===")
    
    # 1. 初始化控制器 (无头模式)
    # FloorPlan1 是典型的厨房场景，包含冰箱、苹果和刀
    cm = AI2ThorControllerManager(
        scene="FloorPlan1",
        headless=True,
        width=800,
        height=600
    )
    controller = cm.controller
    builder = AI2ThorSceneGraphBuilder(cm)
    
    try:
        # 2. 环境感知：构建初始场景图并查找目标
        graph = builder.build("FloorPlan1")
        
        # 辅助函数：根据类别获取对象 ID
        def get_obj_id(category):
            for node in graph.nodes:
                if node.properties.get("category") == category:
                    return node.node_id
            return None

        apple_id = get_obj_id("Apple")
        fridge_id = get_obj_id("Fridge")
        knife_id = get_obj_id("Knife")
        table_id = get_obj_id("TableTop") or get_obj_id("CounterTop")

        print(f"[感知] 苹果: {apple_id}, 冰箱: {fridge_id}, 刀: {knife_id}")

        # 3. 连续动作序列执行
        actions = [
            # 动作 A: 打开冰箱 (假设苹果在冰箱里，使用 forceAction 简化导航)
            {"action": "OpenObject", "objectId": fridge_id, "openness": 1.0, "forceAction": True},
            # 动作 B: 拿起苹果
            {"action": "PickupObject", "objectId": apple_id, "forceAction": True},
            # 动作 C: 关闭冰箱
            {"action": "CloseObject", "objectId": fridge_id, "forceAction": True},
            # 动作 D: 将苹果放在桌上 (切开前需要放置在表面)
            {"action": "PutObject", "objectId": table_id,  "forceAction": True},
            # 动作 E: 拿起刀
            {"action": "PickupObject", "objectId": knife_id, "forceAction": True},
            # 动作 F: 切开苹果 (AI2-THOR 中切开动作要求手里拿着刀类工具)
            {"action": "SliceObject", "objectId": apple_id, "forceAction": True}
        ]

        for i, cmd in enumerate(actions):
            action_name = cmd["action"]
            print(f"[步骤 {i+1}] 执行: {action_name} ...", end=" ")
            
            event = controller.step(**cmd)
            
            assert event.metadata["lastActionSuccess"], (action_name, event.metadata["errorMessage"])

        apple_obj = next((obj for obj in event.metadata["objects"] if obj["objectId"] == apple_id), None)
        assert apple_obj and apple_obj.get("isSliced"), "Apple was not sliced"
        assert event.frame is not None and event.frame.size > 0, "Missing rendered frame"
    finally:
        cm.stop()
        print("=== 控制器已关闭 ===")

if __name__ == "__main__":
    test_sequential_actions_headless()