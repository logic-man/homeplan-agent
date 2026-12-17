from __future__ import annotations

from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.runtime.object_resolver import resolve_object, transfer_arguments


class AffordanceAgent:
    """Resolves source/target objects from user command against the scene and checks affordances."""

    def __init__(self):
        self.agent_id = "affordance_agent"

    def run(self, user_command: str, task_type: str, scene: HomeScene) -> AgentMessage:
        if task_type == "pick_and_place":
            return self._resolve_pick_and_place(user_command, scene)
        if task_type == "search":
            return self._resolve_search(user_command, scene)
        if task_type == "tidy_up":
            return self._resolve_tidy_up(user_command, scene)
        return AgentMessage(
            agent_id=self.agent_id,
            status="HALT_FOR_HUMAN",
            confidence=0.0,
            current_context="无法确定目标物体或目标位置。",
            human_request={
                "question": "系统无法理解该任务类型，请问你想让机器人做什么？",
                "options": [],
                "reason": "任务类型未知，无法进行可供性分析。",
            },
        )

    def _resolve_pick_and_place(self, command: str, scene: HomeScene) -> AgentMessage:
        all_objects = scene.get_all_objects()

        graspable_objects = [o for o in all_objects if o.graspable]
        receptacle_objects = [o for o in all_objects if o.receptacle]

        source_query, target_query = transfer_arguments(command)
        source_obj = resolve_object(source_query, scene, candidates=graspable_objects)
        target_obj = resolve_object(target_query, scene, candidates=receptacle_objects)
        if source_obj and target_obj and source_obj.object_id == target_obj.object_id:
            target_obj = None

        # HALT if either cannot be resolved
        if source_obj is None or target_obj is None:
            return AgentMessage(
                agent_id=self.agent_id,
                status="HALT_FOR_HUMAN",
                confidence=0.0,
                current_context="系统无法确定目标物体或目标位置。",
                human_request={
                    "question": "系统无法确定要移动的物体或放置的目标位置，请明确指定。",
                    "options": [],
                    "reason": "任务存在歧义，无法生成可靠计划。",
                },
            )

        # Affordance checks
        checks: list[dict] = []
        checks.append(
            {"type": "object_visible", "target": source_obj.object_id, "success": source_obj.visible}
        )
        checks.append(
            {"type": "object_reachable", "target": source_obj.object_id, "success": source_obj.reachable}
        )
        checks.append(
            {"type": "object_graspable", "target": source_obj.object_id, "success": source_obj.graspable}
        )
        checks.append(
            {"type": "target_exists", "target": target_obj.object_id, "success": True}
        )
        checks.append(
            {"type": "target_reachable", "target": target_obj.object_id, "success": target_obj.reachable}
        )
        checks.append(
            {"type": "target_is_receptacle", "target": target_obj.object_id, "success": target_obj.receptacle}
        )

        # Weight check
        weight_ok = True
        if source_obj.estimated_weight_kg is not None and scene.robot.payload_limit_kg > 0:
            weight_ok = source_obj.estimated_weight_kg <= scene.robot.payload_limit_kg
        checks.append(
            {"type": "weight_within_limit", "target": source_obj.object_id, "success": weight_ok}
        )

        all_pass = all(c["success"] for c in checks)
        failed_checks = [c for c in checks if not c["success"]]

        if not all_pass:
            return AgentMessage(
                agent_id=self.agent_id,
                status="HALT_FOR_HUMAN",
                confidence=0.5,
                current_context=f"可供性检查失败：{failed_checks}",
                errors=[{"type": "affordance_failure", "message": f"检查未通过: {failed_checks}"}],
                human_request={
                    "question": f"物体 {source_obj.name} 的可供性检查未通过，请确认是否继续。",
                    "options": ["继续", "取消任务"],
                    "reason": "部分可供性条件不满足。",
                },
            )

        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.9,
            current_context=f"来源物体={source_obj.name} 目标={target_obj.name}",
            output_payload={
                "source_object": source_obj.model_dump(),
                "target_object": target_obj.model_dump(),
                "checks": checks,
                "success": True,
            },
        )

    def _resolve_search(self, command: str, scene: HomeScene) -> AgentMessage:
        target = resolve_object(command, scene, candidates=scene.get_all_objects())
        if target is None:
            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=0.5,
                current_context="未精确匹配搜索目标，将进行区域扫描。",
                output_payload={"search_target": None, "success": True},
            )
        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.8,
            current_context=f"搜索目标={target.name}",
            output_payload={"search_target": target.model_dump(), "success": True},
        )

    def _resolve_tidy_up(self, command: str, scene: HomeScene) -> AgentMessage:
        target = resolve_object(command, scene, candidates=scene.get_all_objects())
        payload = {"tidy_target": None, "success": True}
        if target:
            payload["tidy_target"] = target.model_dump()
        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.6,
            current_context="整理任务已记录。",
            output_payload=payload,
        )
