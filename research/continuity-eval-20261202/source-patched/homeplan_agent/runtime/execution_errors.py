"""Error type constants and recovery recommendation builders for symbolic execution."""

from __future__ import annotations

from typing import Any


ERROR_CATEGORIES = {
    "object_not_visible": "目标物体不可见",
    "object_not_reachable": "目标物体不可达",
    "object_not_graspable": "目标物体不可抓取",
    "target_not_receptacle": "目标位置不是有效容器",
    "robot_not_holding_object": "机器人未抓取指定物体",
    "robot_hand_not_empty": "机器人手中已有物体",
    "payload_exceeded": "物体重量超过机器人物负载限制",
    "missing_inspection": "缺少搬运前检查步骤",
    "target_not_found": "目标物体不存在于场景中",
    "object_not_found": "物体不存在于场景中",
    "precondition_failed": "前置条件不满足",
}


def build_recovery_recommendations(
    step_id: str,
    skill: str,
    args: dict[str, Any],
    failed_preconditions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build recovery recommendations based on which preconditions failed."""
    recommendations: list[dict[str, Any]] = []

    failed_names = {pc["name"] for pc in failed_preconditions if not pc["success"]}

    for name in failed_names:
        if name in ("object_not_visible", "target_not_found", "object_not_found"):
            recommendations.append({
                "skill": "scan_area",
                "reason": "目标不存在或不可见，先扫描区域以发现物体。",
            })
            recommendations.append({
                "skill": "ask_human",
                "reason": "无法确定目标时，请求人类确认。",
            })
        elif name in ("object_not_reachable", "target_reachable"):
            recommendations.append({
                "skill": "navigate",
                "reason": "目标不可达，先导航到目标附近。",
            })
        elif name == "object_not_graspable":
            recommendations.append({
                "skill": "ask_human",
                "reason": "物体不可抓取，需要人类判断。",
            })
        elif name == "robot_hand_not_empty":
            held = args.get("object_id", "")
            if held:
                recommendations.append({
                    "skill": "place",
                    "reason": f"机器人手中已有物体，先放下 {held}。",
                })
            recommendations.append({
                "skill": "ask_human",
                "reason": "机器人手非空，需要人类确认如何处理。",
            })
        elif name == "robot_holding_object":
            recommendations.append({
                "skill": "grasp",
                "reason": "放置物体前，机器人必须先抓取该物体。",
            })
        elif name == "target_is_receptacle":
            recommendations.append({
                "skill": "ask_human",
                "reason": "目标位置不可放置，需要人类重新指定目标。",
            })
        elif name == "payload_not_exceeded":
            recommendations.append({
                "skill": "ask_human",
                "reason": "物体超重，需要人类确认是否继续。",
            })
        elif name == "inspection_done":
            recommendations.append({
                "skill": "inspect_object",
                "reason": "搬运液体容器前必须先检查液体状态。",
            })

    return recommendations
