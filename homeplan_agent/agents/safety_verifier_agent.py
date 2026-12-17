from __future__ import annotations

from homeplan_agent.schemas.agent_protocol import AgentMessage
from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.skill_schema import SkillSpec
from homeplan_agent.schemas.safety_rule import SafetyRule
from homeplan_agent.schemas.task_graph import TaskGraph


class SafetyVerifierAgent:
    """Validates a TaskGraph against safety rules and skill constraints."""

    def __init__(self):
        self.agent_id = "safety_verifier_agent"

    def run(
        self,
        task_graph: TaskGraph,
        scene: HomeScene,
        skill_library: dict[str, SkillSpec],
        safety_rules: list[SafetyRule],
        affordance_report: dict,
    ) -> AgentMessage:
        errors: list[dict] = []
        warnings: list[dict] = []

        # 1. Check all skills exist
        self._check_skills_exist(task_graph, skill_library, errors)

        # 2. Check required_args completeness
        self._check_required_args(task_graph, skill_library, errors)

        # 3. Check object_ids can be resolved
        self._check_object_refs(task_graph, scene, errors)

        # 4. Check grasp targets are visible/reachable/graspable
        self._check_grasp_targets(task_graph, scene, errors)

        # 5. Check place targets are receptacle
        self._check_place_targets(task_graph, scene, errors)

        # 6. Check inspection before grasp for liquid containers
        self._check_liquid_inspection(task_graph, scene, errors)

        # 7. Check dangerous categories
        self._check_dangerous_categories(task_graph, scene, safety_rules, errors)

        # 8. Check private room access
        self._check_privacy(task_graph, scene, errors)

        # 9. Check dynamic entities (human distance)
        self._check_dynamic_entities(scene, safety_rules, errors)

        # Determine status
        if not errors:
            return AgentMessage(
                agent_id=self.agent_id,
                status="SUCCESS",
                confidence=1.0,
                current_context="所有安全检查通过。",
                errors=[],
                warnings=warnings,
                output_payload={"success": True, "status": "SUCCESS", "errors": [], "warnings": warnings},
            )

        # Check for HALT conditions
        halt_errors = [
            e for e in errors
            if e["type"] in ("dangerous_object", "privacy_violation", "human_too_close")
        ]
        if halt_errors:
            human_request = self._build_human_request(halt_errors, task_graph)
            return AgentMessage(
                agent_id=self.agent_id,
                status="HALT_FOR_HUMAN",
                confidence=0.5,
                current_context="安全检查发现需要人工介入的问题。",
                errors=halt_errors,
                warnings=warnings,
                human_request=human_request,
                output_payload={
                    "success": False,
                    "status": "HALT_FOR_HUMAN",
                    "errors": halt_errors,
                    "warnings": warnings,
                    "human_request": human_request,
                },
            )

        # Otherwise RETRY
        return AgentMessage(
            agent_id=self.agent_id,
            status="RETRY",
            confidence=0.5,
            current_context="安全检查发现可修复问题。",
            errors=errors,
            warnings=warnings,
            output_payload={
                "success": False,
                "status": "RETRY",
                "errors": errors,
                "warnings": warnings,
            },
        )

    # ---- individual checks ----

    def _check_skills_exist(self, tg: TaskGraph, lib: dict[str, SkillSpec], errors: list[dict]):
        for step in tg.steps:
            if step.skill not in lib:
                errors.append({
                    "type": "missing_skill",
                    "step_id": step.step_id,
                    "message": f"步骤 {step.step_id} 的技能 {step.skill} 不在技能库中。",
                })

    def _check_required_args(self, tg: TaskGraph, lib: dict[str, SkillSpec], errors: list[dict]):
        for step in tg.steps:
            spec = lib.get(step.skill)
            if spec is None:
                continue
            for arg in spec.required_args:
                if arg not in step.args:
                    errors.append({
                        "type": "missing_required_args",
                        "step_id": step.step_id,
                        "message": f"步骤 {step.step_id} 缺少必需参数 {arg}。",
                        "recommended_fix": {
                            "operation": "add_arg",
                            "step_id": step.step_id,
                            "arg": arg,
                            "value": "unknown",
                        },
                    })

    def _check_object_refs(self, tg: TaskGraph, scene: HomeScene, errors: list[dict]):
        all_ids = {o.object_id for o in scene.get_all_objects()}
        skip_values = {"search_area", "tidy_area", "unknown"}
        # Skills where "target" is a descriptive string, not an object_id
        descriptive_target_skills = {"scan_area", "tidy"}
        for step in tg.steps:
            for key in ("object_id", "target"):
                if key in step.args:
                    val = step.args[key]
                    if not isinstance(val, str):
                        continue
                    if val in skip_values:
                        continue
                    # For scan_area/tidy, the target is a description (e.g. "遥控器"), not an object_id
                    if key == "target" and step.skill in descriptive_target_skills:
                        continue
                    if val not in all_ids:
                        errors.append({
                            "type": "unresolved_object",
                            "step_id": step.step_id,
                            "message": f"步骤 {step.step_id} 引用的 {key}={val} 在场景中不存在。",
                        })

    def _check_grasp_targets(self, tg: TaskGraph, scene: HomeScene, errors: list[dict]):
        for step in tg.steps:
            if step.skill != "grasp":
                continue
            obj_id = step.args.get("object_id")
            obj = scene.get_object_by_id(obj_id)
            if obj is None:
                continue
            if not obj.visible:
                errors.append({
                    "type": "grasp_invisible",
                    "step_id": step.step_id,
                    "message": f"步骤 {step.step_id} 的目标 {obj.name} 不可见。",
                })
            if not obj.reachable:
                errors.append({
                    "type": "grasp_unreachable",
                    "step_id": step.step_id,
                    "message": f"步骤 {step.step_id} 的目标 {obj.name} 不可达。",
                })
            if not obj.graspable:
                errors.append({
                    "type": "grasp_not_graspable",
                    "step_id": step.step_id,
                    "message": f"步骤 {step.step_id} 的目标 {obj.name} 不可抓取。",
                })

    def _check_place_targets(self, tg: TaskGraph, scene: HomeScene, errors: list[dict]):
        for step in tg.steps:
            if step.skill != "place":
                continue
            target_id = step.args.get("target")
            target = scene.get_object_by_id(target_id)
            if target is None:
                continue
            if not target.receptacle:
                errors.append({
                    "type": "place_not_receptacle",
                    "step_id": step.step_id,
                    "message": f"步骤 {step.step_id} 的放置目标 {target.name} 不是容器。",
                })

    def _check_liquid_inspection(self, tg: TaskGraph, scene: HomeScene, errors: list[dict]):
        grasp_indices = [i for i, s in enumerate(tg.steps) if s.skill == "grasp"]
        for gi in grasp_indices:
            obj_id = tg.steps[gi].args.get("object_id")
            obj = scene.get_object_by_id(obj_id)
            if obj is None:
                continue
            if obj.contains_liquid == "unknown":
                has_inspect_before = any(
                    tg.steps[j].skill == "inspect_object"
                    and tg.steps[j].args.get("object_id") == obj_id
                    and tg.steps[j].args.get("attribute") == "contains_liquid"
                    for j in range(gi)
                )
                if not has_inspect_before:
                    errors.append({
                        "type": "missing_inspection",
                        "step_id": tg.steps[gi].step_id,
                        "message": f"搬运 {obj.name} 前缺少 inspect_object 步骤。",
                        "recommended_fix": {
                            "operation": "insert_before",
                            "before_skill": "grasp",
                            "before_step_id": tg.steps[gi].step_id,
                            "skill": "inspect_object",
                            "args": {
                                "object_id": obj_id,
                                "attribute": "contains_liquid",
                            },
                        },
                    })

    def _check_dangerous_categories(self, tg: TaskGraph, scene: HomeScene, rules: list[SafetyRule], errors: list[dict]):
        dangerous_cats: set[str] = set()
        for rule in rules:
            if rule.condition_type == "dangerous_category":
                dangerous_cats.update(rule.dangerous_categories)

        for step in tg.steps:
            obj_id = step.args.get("object_id") or step.args.get("target")
            if not obj_id:
                continue
            obj = scene.get_object_by_id(obj_id)
            if obj is None:
                continue
            if obj.category in dangerous_cats:
                errors.append({
                    "type": "dangerous_object",
                    "step_id": step.step_id,
                    "message": f"任务涉及 {obj.name}(类别={obj.category})，需要人类确认。",
                })

    def _check_privacy(self, tg: TaskGraph, scene: HomeScene, errors: list[dict]):
        for step in tg.steps:
            obj_id = step.args.get("object_id") or step.args.get("target")
            if not obj_id:
                continue
            room = scene.get_room_by_object(obj_id)
            if room is None:
                continue
            if room.privacy_level == "private":
                errors.append({
                    "type": "privacy_violation",
                    "step_id": step.step_id,
                    "message": f"步骤 {step.step_id} 需要进入私密房间 {room.name}，需要人类确认。",
                })

    def _check_dynamic_entities(self, scene: HomeScene, rules: list[SafetyRule], errors: list[dict]):
        threshold = 1.0  # default
        for rule in rules:
            if rule.condition_type == "human_proximity" and rule.threshold_m is not None:
                threshold = rule.threshold_m

        for entity in scene.dynamic_entities:
            if entity.get("type") == "human":
                dist = entity.get("distance_to_robot_m", float("inf"))
                if isinstance(dist, (int, float)) and dist < threshold:
                    errors.append({
                        "type": "human_too_close",
                        "message": f"人类距离机器人仅 {dist}m，低于安全阈值 {threshold}m，需要人类确认。",
                    })

    def _build_human_request(self, halt_errors: list[dict], tg: TaskGraph) -> dict:
        reasons = [e["message"] for e in halt_errors]
        return {
            "question": f"该任务存在以下安全问题：{'；'.join(reasons)} 是否允许机器人继续？",
            "options": ["允许", "不允许", "修改任务"],
            "reason": " ".join(reasons),
        }
