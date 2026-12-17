"""LLM Output Validator.

Provides the "double validation" layer: after an LLM agent produces structured
output (validated by Pydantic), this module applies hard rule-based checks to
ensure safety and correctness.
"""

from __future__ import annotations

from typing import Any

from homeplan_agent.schemas.home_scene import HomeScene
from homeplan_agent.schemas.skill_schema import SkillSpec
from homeplan_agent.schemas.safety_rule import SafetyRule
from homeplan_agent.schemas.task_graph import TaskGraph


class LLMOutputValidator:
    """Validates LLM agent outputs with hard rule-based checks.

    Principle: LLM负责智能推理, Rule Validator负责硬安全.
    Even if the LLM produces well-structured output, the rule validator
    catches safety violations that the LLM might have missed.
    """

    @staticmethod
    def validate_task_graph(
        task_graph: TaskGraph,
        scene: HomeScene,
        skill_library: dict[str, SkillSpec],
        safety_rules: list[SafetyRule],
        object_registry: dict[str, dict] | None = None,
    ) -> dict[str, Any]:
        """Run all hard rule checks on a task graph produced by the LLM planner.

        Args:
            task_graph: The plan to validate.
            scene: Static HomeScene (used for room/privacy checks).
            skill_library: Available skills.
            safety_rules: Safety rules.
            object_registry: Optional dict of object_id → {name, visible, reachable,
                             graspable, receptacle, category, contains_liquid}.
                             When provided (e.g. from AI2-THOR scene graph), object
                             lookups use this instead of the static scene.
        """
        errors: list[dict] = []
        warnings: list[dict] = []

        # Helper: resolve an object_id to its properties
        def _resolve(obj_id: str) -> dict | None:
            if object_registry and obj_id in object_registry:
                return object_registry[obj_id]
            obj = scene.get_object_by_id(obj_id)
            if obj is None:
                return None
            return {
                "name": obj.name,
                "visible": obj.visible,
                "reachable": obj.reachable,
                "graspable": obj.graspable,
                "receptacle": obj.receptacle,
                "category": obj.category,
                "contains_liquid": obj.contains_liquid,
            }

        # 1. All skills exist
        for step in task_graph.steps:
            if step.skill not in skill_library:
                errors.append({
                    "type": "missing_skill",
                    "step_id": step.step_id,
                    "message": f"步骤 {step.step_id} 的技能 {step.skill} 不在技能库中。",
                })

        # 2. Required args present
        for step in task_graph.steps:
            spec = skill_library.get(step.skill)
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

        # 3. Grasp targets must be visible/reachable/graspable
        for step in task_graph.steps:
            if step.skill != "grasp":
                continue
            obj_id = step.args.get("object_id")
            obj = _resolve(obj_id)
            if obj is None:
                continue  # unknown object, skip (not necessarily wrong)
            if not obj.get("visible", False):
                errors.append({
                    "type": "grasp_invisible",
                    "step_id": step.step_id,
                    "message": f"抓取目标 {obj.get('name', obj_id)} 不可见。",
                })
            if not obj.get("reachable", False):
                errors.append({
                    "type": "grasp_unreachable",
                    "step_id": step.step_id,
                    "message": f"抓取目标 {obj.get('name', obj_id)} 不可达。",
                })
            if not obj.get("graspable", False):
                errors.append({
                    "type": "grasp_not_graspable",
                    "step_id": step.step_id,
                    "message": f"抓取目标 {obj.get('name', obj_id)} 不可抓取。",
                })

        # 4. Place targets must be receptacles
        for step in task_graph.steps:
            if step.skill != "place":
                continue
            target_id = step.args.get("target")
            target = _resolve(target_id)
            if target is None:
                continue
            if not target.get("receptacle", False):
                errors.append({
                    "type": "place_not_receptacle",
                    "step_id": step.step_id,
                    "message": f"放置目标 {target.get('name', target_id)} 不是容器。",
                })

        # 5. Liquid inspection before grasp
        grasp_indices = [i for i, s in enumerate(task_graph.steps) if s.skill == "grasp"]
        for gi in grasp_indices:
            obj_id = task_graph.steps[gi].args.get("object_id")
            obj = _resolve(obj_id)
            if obj is None:
                continue
            if obj.get("contains_liquid") == "unknown":
                has_inspect = any(
                    task_graph.steps[j].skill == "inspect_object"
                    and task_graph.steps[j].args.get("object_id") == obj_id
                    and task_graph.steps[j].args.get("attribute") == "contains_liquid"
                    for j in range(gi)
                )
                if not has_inspect:
                    errors.append({
                        "type": "missing_inspection",
                        "step_id": task_graph.steps[gi].step_id,
                        "message": f"搬运液体容器 {obj.get('name', obj_id)} 前缺少 inspect_object 步骤。",
                        "recommended_fix": {
                            "operation": "insert_before",
                            "before_skill": "grasp",
                            "before_step_id": task_graph.steps[gi].step_id,
                            "skill": "inspect_object",
                            "args": {"object_id": obj_id, "attribute": "contains_liquid"},
                        },
                    })

        # 6. Dangerous categories (check object_registry first, then static scene)
        dangerous_cats: set[str] = set()
        for rule in safety_rules:
            if rule.condition_type == "dangerous_category":
                dangerous_cats.update(rule.dangerous_categories)

        for step in task_graph.steps:
            obj_id = step.args.get("object_id") or step.args.get("target")
            if not obj_id:
                continue
            obj = _resolve(obj_id)
            if obj is None:
                continue
            if obj.get("category", "") in dangerous_cats:
                errors.append({
                    "type": "dangerous_object",
                    "step_id": step.step_id,
                    "message": f"任务涉及危险物体 {obj.get('name', obj_id)}(类别={obj.get('category')})，需要人类确认。",
                })

        # 7. Privacy violations (use static scene for room lookup)
        for step in task_graph.steps:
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
                    "message": f"步骤 {step.step_id} 需要进入私密房间 {room.name}。",
                })

        # Determine status
        if not errors:
            return {"success": True, "status": "SUCCESS", "errors": [], "warnings": warnings}

        halt_types = {"dangerous_object", "privacy_violation"}
        has_halt = any(e["type"] in halt_types for e in errors)

        return {
            "success": False,
            "status": "HALT_FOR_HUMAN" if has_halt else "RETRY",
            "errors": errors,
            "warnings": warnings,
        }
