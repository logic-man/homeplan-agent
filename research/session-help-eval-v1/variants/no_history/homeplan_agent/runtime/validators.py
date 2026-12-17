from __future__ import annotations

from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.skill_schema import SkillSpec
from homeplan_agent.schemas.safety_rule import SafetyRule
from homeplan_agent.schemas.task_graph import TaskGraph


class StaticValidator:
    """Static validation of task graphs without running the full orchestrator."""

    def __init__(
        self,
        scene: HomeScene,
        skill_library: dict[str, SkillSpec],
        safety_rules: list[SafetyRule],
    ):
        self.scene = scene
        self.skill_library = skill_library
        self.safety_rules = safety_rules

    def validate(self, task_graph: TaskGraph) -> dict:
        errors: list[dict] = []
        warnings: list[dict] = []

        self._check_skills(task_graph, errors)
        self._check_args(task_graph, errors)
        self._check_grasp(task_graph, errors)
        self._check_place(task_graph, errors)

        return {
            "success": len(errors) == 0,
            "status": "SUCCESS" if len(errors) == 0 else "FAILED",
            "errors": errors,
            "warnings": warnings,
        }

    def _check_skills(self, tg: TaskGraph, errors: list[dict]):
        for step in tg.steps:
            if step.skill not in self.skill_library:
                errors.append({
                    "type": "missing_skill",
                    "step_id": step.step_id,
                    "message": f"技能 '{step.skill}' 不在技能库中",
                })

    def _check_args(self, tg: TaskGraph, errors: list[dict]):
        for step in tg.steps:
            spec = self.skill_library.get(step.skill)
            if spec is None:
                continue
            for arg in spec.required_args:
                if arg not in step.args:
                    errors.append({
                        "type": "missing_required_args",
                        "step_id": step.step_id,
                        "message": f"步骤 {step.step_id} 缺少必需参数 '{arg}'",
                    })

    def _check_grasp(self, tg: TaskGraph, errors: list[dict]):
        for step in tg.steps:
            if step.skill != "grasp":
                continue
            obj_id = step.args.get("object_id")
            obj = self.scene.get_object_by_id(obj_id)
            if obj is None:
                errors.append({
                    "type": "object_not_found",
                    "step_id": step.step_id,
                    "message": f"grasp 目标 '{obj_id}' 不在场景中",
                })
                continue
            if not obj.visible:
                errors.append({
                    "type": "object_not_visible",
                    "step_id": step.step_id,
                    "message": f"grasp 目标 '{obj.name}' 不可见",
                })
            if not obj.reachable:
                errors.append({
                    "type": "object_not_reachable",
                    "step_id": step.step_id,
                    "message": f"grasp 目标 '{obj.name}' 不可达",
                })
            if not obj.graspable:
                errors.append({
                    "type": "object_not_graspable",
                    "step_id": step.step_id,
                    "message": f"grasp 目标 '{obj.name}' 不可抓取",
                })

    def _check_place(self, tg: TaskGraph, errors: list[dict]):
        for step in tg.steps:
            if step.skill != "place":
                continue
            target_id = step.args.get("target")
            target = self.scene.get_object_by_id(target_id)
            if target is None:
                errors.append({
                    "type": "target_not_found",
                    "step_id": step.step_id,
                    "message": f"place 目标 '{target_id}' 不在场景中",
                })
                continue
            if not target.receptacle:
                errors.append({
                    "type": "target_not_receptacle",
                    "step_id": step.step_id,
                    "message": f"place 目标 '{target.name}' 不是 receptacle",
                })
