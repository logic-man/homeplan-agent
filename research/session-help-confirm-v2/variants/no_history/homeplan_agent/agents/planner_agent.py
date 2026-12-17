from __future__ import annotations

from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.task_graph import TaskGraph, TaskStep, TaskType
from homeplan_agent.schemas.skill_schema import SkillSpec, RiskLevel


class PlannerAgent:
    """Generates structured TaskGraph from parsed user command, affordance report, and skill library."""

    def __init__(self):
        self.agent_id = "planner_agent"

    def run(
        self,
        user_command: str,
        task_type: TaskType,
        risk_level: RiskLevel,
        skill_library: dict[str, SkillSpec],
        affordance_report: dict,
    ) -> AgentMessage:
        if task_type == "pick_and_place":
            return self._plan_pick_and_place(user_command, risk_level, skill_library, affordance_report)
        if task_type == "search":
            return self._plan_search(user_command, risk_level, skill_library, affordance_report)
        if task_type == "tidy_up":
            return self._plan_tidy_up(user_command, risk_level, skill_library, affordance_report)

        return AgentMessage(
            agent_id=self.agent_id,
            status="HALT_FOR_HUMAN",
            confidence=0.0,
            current_context="无法为未知任务类型生成计划。",
            human_request={
                "question": "系统无法为该任务类型生成计划，请明确指定任务。",
                "options": [],
                "reason": "任务类型未知。",
            },
        )

    def _plan_pick_and_place(
        self,
        command: str,
        risk_level: RiskLevel,
        skill_library: dict[str, SkillSpec],
        report: dict,
    ) -> AgentMessage:
        source = report.get("source_object", {})
        target = report.get("target_object", {})

        source_id = source.get("object_id")
        target_id = target.get("object_id")
        if not source_id or not target_id or source_id == target_id:
            return self._missing_object()
        source_loc = source.get("location", "unknown")
        target_loc = target.get("location", "unknown")

        steps: list[TaskStep] = []
        idx = 0

        # Prepare access while the hand is free. Shared enclosing containers open once.
        containers = dict.fromkeys([*source.get("closed_containers", []), *target.get("closed_containers", [])])
        open_at_destination = target_id in containers and target_id not in source.get("closed_containers", [])
        if open_at_destination:
            del containers[target_id]
        for container in containers:
            for skill, args in (("navigate", {"target": container}), ("open", {"object_id": container})):
                idx += 1
                steps.append(TaskStep(step_id=f"step_{idx:02d}", skill=skill, args=args))

        grasp_risk: RiskLevel = "medium" if source.get("fragile") else "low"
        if not source.get("held"):
            # Step 1: navigate to source
            idx += 1
            steps.append(TaskStep(
                step_id=f"step_{idx:02d}",
                skill="navigate",
                args={"target": source_id, "location": source_loc},
                preconditions=["scene_loaded"],
                expected_result=f"到达 {source_id} 所在位置 {source_loc}",
                risk_level="low",
            ))

            if source.get("contains_liquid") == "unknown":
                idx += 1
                steps.append(TaskStep(
                    step_id=f"step_{idx:02d}",
                    skill="inspect_object",
                    args={"object_id": source_id, "attribute": "contains_liquid"},
                    preconditions=[f"navigated_to_{source_id}"],
                    expected_result=f"检测 {source_id} 内液体状态",
                    risk_level="low",
                ))

            # Step 3: approach source
            idx += 1
            steps.append(TaskStep(
                step_id=f"step_{idx:02d}",
                skill="approach",
                args={"object_id": source_id},
                preconditions=[f"navigated_to_{source_id}"],
                expected_result=f"靠近 {source_id}",
                risk_level="low",
            ))

            # Step 4: grasp source
            idx += 1
            steps.append(TaskStep(
                step_id=f"step_{idx:02d}",
                skill="grasp",
                args={"object_id": source_id},
                preconditions=[f"approached_{source_id}", "object_visible", "object_reachable", "object_graspable"],
                expected_result=f"抓取 {source_id}",
                risk_level=grasp_risk,
            ))

        # Step 5: navigate to target
        idx += 1
        steps.append(TaskStep(
            step_id=f"step_{idx:02d}",
            skill="navigate",
            args={"target": target_id, "location": target_loc},
            preconditions=[f"holding_{source_id}"],
            expected_result=f"移动到 {target_id} 所在位置 {target_loc}",
            risk_level="low",
        ))

        if open_at_destination:
            idx += 1
            steps.append(TaskStep(step_id=f"step_{idx:02d}", skill="open", args={"object_id": target_id}))

        # Step 6: place source on target
        idx += 1
        place_risk: RiskLevel = "medium" if source.get("fragile") else "low"
        steps.append(TaskStep(
            step_id=f"step_{idx:02d}",
            skill="place",
            args={"object_id": source_id, "target": target_id},
            preconditions=[f"navigated_to_{target_id}", f"holding_{source_id}", "target_is_receptacle"],
            expected_result=f"将 {source_id} 放置到 {target_id}",
            risk_level=place_risk,
        ))

        # Validate all skills exist in library
        for step in steps:
            if step.skill not in skill_library:
                return AgentMessage(
                    agent_id=self.agent_id,
                    status="FAILED",
                    confidence=0.0,
                    current_context=f"技能 {step.skill} 不在技能库中。",
                    errors=[{"type": "missing_skill", "message": f"技能 {step.skill} 不存在于 skill_library。"}],
                )

        tg = TaskGraph(goal=command, task_type="pick_and_place", steps=steps)

        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.85,
            current_context=f"已生成 {len(steps)} 个步骤的 pick_and_place 计划。",
            task_type="pick_and_place",
            risk_level=risk_level,
            output_payload={"task_graph": tg.model_dump()},
        )

    def _missing_object(self):
        return AgentMessage(agent_id=self.agent_id, status="HALT_FOR_HUMAN", confidence=0,
                            current_context="需要场景中的具体对象。",
                            human_request={"question": "请明确任务对象或位置。", "options": []})

    def _plan_search(
        self,
        command: str,
        risk_level: RiskLevel,
        skill_library: dict[str, SkillSpec],
        report: dict,
    ) -> AgentMessage:
        steps: list[TaskStep] = []
        search_target = report.get("search_target")
        if not search_target or not search_target.get("object_id"):
            return self._missing_object()
        target_name = search_target["name"]
        area = search_target.get("location") or search_target["object_id"]

        steps.append(TaskStep(
            step_id="step_01",
            skill="navigate",
            args={"target": area},
            preconditions=["scene_loaded"],
            expected_result="到达搜索区域",
            risk_level="low",
        ))
        steps.append(TaskStep(
            step_id="step_02",
            skill="scan_area",
            args={"target": area},
            preconditions=[f"navigated_to_{area}"],
            expected_result=f"扫描区域寻找 {target_name}",
            risk_level="low",
        ))
        steps.append(TaskStep(
            step_id="step_03",
            skill="detect_object",
            args={"object_id": search_target["object_id"]},
            preconditions=["area_scanned"],
            expected_result=f"检测到 {target_name}" if search_target else "检测目标物体",
            risk_level="low",
        ))

        tg = TaskGraph(goal=command, task_type="search", steps=steps)

        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.8,
            current_context=f"已生成 {len(steps)} 个步骤的搜索计划。",
            task_type="search",
            risk_level=risk_level,
            output_payload={"task_graph": tg.model_dump()},
        )

    def _plan_tidy_up(
        self,
        command: str,
        risk_level: RiskLevel,
        skill_library: dict[str, SkillSpec],
        report: dict,
    ) -> AgentMessage:
        tidy_target = report.get("tidy_target")
        if not tidy_target or not tidy_target.get("object_id"):
            return self._missing_object()
        target_name = tidy_target["name"]
        area = tidy_target.get("location") or tidy_target["object_id"]

        steps: list[TaskStep] = []
        steps.append(TaskStep(
            step_id="step_01",
            skill="navigate",
            args={"target": area},
            preconditions=["scene_loaded"],
            expected_result=f"到达整理区域 {target_name}",
            risk_level="low",
        ))
        steps.append(TaskStep(
            step_id="step_02",
            skill="tidy",
            args={"area": area},
            preconditions=[f"navigated_to_{area}"],
            expected_result=f"整理 {target_name}",
            risk_level="low",
        ))

        tg = TaskGraph(goal=command, task_type="tidy_up", steps=steps)

        return AgentMessage(
            agent_id=self.agent_id,
            status="SUCCESS",
            confidence=0.7,
            current_context=f"已生成 {len(steps)} 个步骤的整理计划。",
            task_type="tidy_up",
            risk_level=risk_level,
            output_payload={"task_graph": tg.model_dump()},
        )
