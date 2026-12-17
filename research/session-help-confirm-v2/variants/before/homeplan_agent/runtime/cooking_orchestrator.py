"""Native fried-egg proxy: real LLM planning, PDDL and observed cooking goals.

AI2-THOR has no beating/mixing/folding. This verifies two eggs cooked in a pan,
with the stove off. It never uses CookObject or a hardcoded action sequence.
"""

from __future__ import annotations
import json
from pathlib import Path
import uuid
from homeplan_agent.runtime.failure_memory import PlanningRejected, repair_remembered_approach
from homeplan_agent.llm_agents.planner import LLMPlannerAgent
from homeplan_agent.llm_agents.plan_repair import LLMPlanRepairAgent
from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
from homeplan_agent.runtime.io_utils import load_json, save_json
from homeplan_agent.schemas.skill_schema import SkillSpec
from homeplan_agent.schemas.safety_rule import SafetyRule
from homeplan_agent.schemas.task_graph import TaskGraph
from homeplan_agent.simulators.ai2thor_scene_graph_builder import (
    AI2ThorSceneGraphBuilder,
)
from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor

_COOKING_INSTRUCTIONS = """
这是 AI2-THOR 原生双蛋煎蛋代理任务，不是真正具备搅拌/折叠的 omelet。
技能库中的 crack_egg、toggle_on、toggle_off、wait_until_cooked 是已实现技能，可以使用。
必须使用 recipe_roles 指定的两个鸡蛋、锅、炉灶、旋钮，不得改用其他同类物体。
先把空锅放在指定炉灶上；两个鸡蛋都放进锅并 crack_egg 后再开火。
crack_egg 参数 object_id=鸡蛋、target=锅；后续仍使用该蛋当前提供的 ID，原生后代由执行器绑定。
toggle_on/off 参数 object_id=旋钮、target=它控制的炉灶，必须导航到旋钮，双手空。
wait_until_cooked 参数 object_id=蛋、target=锅、heat_source=炉灶；必须导航到锅，火开启。
每颗蛋都必须有 wait_until_cooked 验证步骤，最后导航到旋钮并 toggle_off。
不要使用 CookObject 状态设置器，不要发明 stir/fold/pour/serve 等未实现技能。
本场景盘子的 PutObject 无有效摆放点，终点是两颗熟蛋保留在锅内，锅留在关闭的炉灶上。
不搬运装有食物的锅，不抓取开启炉灶上的物体，不加入未实现的调味或混合步骤。
重规划只输出从当前状态出发尚未完成的步骤；成功效果已在场景里，不得重放已完成的打蛋等动作。
"""



class _CookingOutputBudget:
    def _call_llm(self, system_prompt, user_prompt, temperature=0.0):
        return self.llm.chat_with_json(
            [
                {
                    "role": "system",
                    "content": system_prompt + "\n" + _COOKING_INSTRUCTIONS,
                },
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=8000,
        )


class CookingPlannerAgent(_CookingOutputBudget, LLMPlannerAgent):
    """Existing planner with an output budget sufficient for a long plan."""


class CookingRepairAgent(_CookingOutputBudget, LLMPlanRepairAgent):
    """Existing repair agent with the same native cooking constraints."""


def select_recipe_objects(graph) -> dict:
    nodes = graph.nodes
    pans = [
        n
        for n in nodes
        if n.properties.get("category") == "Pan"
        and not n.properties.get("receptacle_object_ids")
    ]
    if not pans:
        raise ValueError("Native cooking requires an empty pan.")
    pan = sorted(pans, key=lambda n: n.node_id)[0]

    def distance(node):
        a, b = node.properties["position"], pan.properties["position"]
        return (
            (a["x"] - b["x"]) ** 2
            + (a["z"] - b["z"]) ** 2
            + (2 if a["y"] < 0.85 else 0)
        )

    eggs = sorted(
        [
            n
            for n in nodes
            if n.properties.get("category") == "Egg" and n.properties.get("pickupable")
        ],
        key=lambda n: (distance(n), n.node_id),
    )
    if len(eggs) < 2:
        raise ValueError("The two-egg proxy requires two native eggs.")
    knobs = sorted(
        [
            n
            for n in nodes
            if n.properties.get("category") == "StoveKnob"
            and n.properties.get("toggled") is False
        ],
        key=lambda n: n.node_id,
    )
    for knob in knobs:
        for controlled in knob.properties.get("controlled_objects", []):
            burner = graph.get_node(controlled)
            if (
                burner
                and burner.properties.get("category") == "StoveBurner"
                and not burner.properties.get("receptacle_object_ids")
            ):
                return {
                    "egg_1": eggs[0].node_id,
                    "egg_2": eggs[1].node_id,
                    "pan": pan.node_id,
                    "burner": burner.node_id,
                    "knob": knob.node_id,
                }
    raise ValueError("No empty burner with an observed off, linked stove knob.")


def recipe_goals(roles: dict) -> list[dict]:
    return [
        *(
            {"id": f"cooked_{key}", "predicate": "object_cooked", "object": roles[key]}
            for key in ("egg_1", "egg_2")
        ),
        *(
            {
                "id": f"in_pan_{key}",
                "predicate": "object_at_target",
                "object": roles[key],
                "target": roles["pan"],
            }
            for key in ("egg_1", "egg_2")
        ),
        {
            "id": "pan_on_burner",
            "predicate": "object_at_target",
            "object": roles["pan"],
            "target": roles["burner"],
        },
        {"id": "stove_off", "predicate": "all_burners_off"},
        {"id": "hands_empty", "predicate": "not_holding"},
    ]


class CookingOrchestrator:
    def __init__(
        self, llm, manager, output_dir: str | Path, memory_context: dict | None = None
    ):
        self.manager = manager
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.planner = CookingPlannerAgent(llm)
        self.repairer = CookingRepairAgent(llm)
        self.validator = PDDLPlanValidator()
        self.builder = AI2ThorSceneGraphBuilder(manager)
        package = Path(__file__).resolve().parents[1]
        self.skills = {
            s.skill: s
            for s in (
                SkillSpec.model_validate(raw)
                for raw in load_json(package / "data/skill_library.cooking.json")
            )
        }
        self.rules = [
            SafetyRule.model_validate(raw)
            for raw in load_json(package / "data/safety_rules.sample.json")
        ]
        self.roles = None
        self.history = []
        self.memory_context = memory_context or {}

    def _plan(self, graph, user_command, previous_failure=None):
        goals = recipe_goals(self.roles)
        selected = set(self.roles.values())
        context = {
            "recipe_roles": self.roles,
            "independent_goals": goals,
            "objects": [
                n.model_dump()
                for n in graph.nodes
                if n.node_id in selected or n.properties.get("category") == "StoveKnob"
            ],
            "instructions": _COOKING_INSTRUCTIONS,
            "memory_context": self.memory_context,
        }
        message = self.planner.run(
            user_command=user_command,
            task_type="interact",
            risk_level="medium",
            skill_library=self.skills,
            affordance_report={"recipe_roles": self.roles},
            grounding_context=json.dumps(context, ensure_ascii=False),
            planning_mode="replanning" if previous_failure else "initial",
            replan_context=previous_failure,
        )
        if message.status != "SUCCESS":
            raise RuntimeError(
                f"LLM cooking planner did not produce a plan: {message.current_context}"
            )
        task_graph = TaskGraph.model_validate(message.output_payload["task_graph"])
        for attempt in range(4):
            validated_task = task_graph.model_dump()
            validation = self.validator.validate_task_graph(
                task_graph,
                graph,
                skill_library=self.skills,
                safety_rules=self.rules,
                goal_conditions=goals,
                artifact_dir=self.output
                / f"pddl_run_{len(self.history)}_repair_{attempt}",
            )
            save_json(
                {
                    "task_graph": task_graph.model_dump(),
                    "validation_report": validation,
                },
                self.output / f"plan_run_{len(self.history)}_repair_{attempt}.json",
            )
            print(
                "COOKING_VALIDATION",
                attempt,
                validation["status"],
                validation["errors"],
                flush=True,
            )
            if validation["success"]:
                return {
                    "task_id": uuid.uuid4().hex[:8],
                    "user_command": user_command,
                    "task_type": "interact",
                    "status": "SUCCESS",
                    "task_graph": task_graph.model_dump(),
                    "validation_report": validation,
                    "final_skill_sequence": [s.skill for s in task_graph.steps],
                }, goals
            if attempt == 3 or validation["status"] == "HALT_FOR_HUMAN":
                break
            recovered = repair_remembered_approach(task_graph.model_dump(), validation, self.memory_context)
            if recovered is not None:
                print("COOKING_MEMORY_REPAIR", flush=True)
                task_graph = TaskGraph.model_validate(recovered)
                continue
            repair = self.repairer.run(
                task_graph=task_graph,
                validation_report={
                    **validation,
                    "recipe_context": context,
                    "skill_library": {
                        k: v.model_dump() for k, v in self.skills.items()
                    },
                    "valid_object_ids": [n.node_id for n in graph.nodes],
                },
            )
            if repair.status != "SUCCESS" or "task_graph" not in repair.output_payload:
                break
            task_graph = TaskGraph.model_validate(repair.output_payload["task_graph"])
        raise PlanningRejected("cooking", validated_task, validation)

    def run(self, user_command: str, max_replans: int = 2) -> dict:
        graph = self.builder.build(self.manager.scene)
        if self.roles is None:
            self.roles = select_recipe_objects(graph)
        save_json(self.roles, self.output / "recipe_roles.json")
        previous_failure = None
        result = {
            "success": False,
            "semantic_scope": "Native two-fried-eggs proxy; no beating/mixing/folding or successful plating claimed.",
        }
        try:
            for attempt in range(max_replans + 1):
                graph = self.builder.build(self.manager.scene)
                plan, goals = self._plan(graph, user_command, previous_failure)
                save_json(plan, self.output / f"plan_{attempt}.json")
                print(
                    "COOKING_PLAN",
                    len(plan["task_graph"]["steps"]),
                    plan["final_skill_sequence"],
                    flush=True,
                )
                executor = AI2ThorSkillExecutor(
                    self.manager, self.builder, self.manager.scene
                )
                report = executor.execute_plan(
                    plan,
                    goal_conditions=goals,
                    skill_library=self.skills,
                    safety_rules=self.rules,
                )
                save_json(
                    report.model_dump(), self.output / f"execution_{attempt}.json"
                )
                for key, value in list(self.roles.items()):
                    self.roles[key] = report.object_bindings.get(value, value)
                self.history.append(
                    {
                        "attempt": attempt,
                        "plan": plan["task_graph"],
                        "execution_report": report.model_dump(),
                    }
                )
                result.update(
                    execution_status=report.status,
                    goal_success=report.goal_success,
                    executed_steps=sum(
                        len(h["execution_report"]["step_results"]) for h in self.history
                    ),
                    total_steps=len(plan["task_graph"]["steps"]),
                    pddl_status=report.validation_report.get("engine_status"),
                    recipe_roles=dict(self.roles),
                    goal_report=report.goal_check_report,
                )
                print(
                    "COOKING_EXECUTION",
                    report.status,
                    report.goal_success,
                    report.failure_reason,
                    flush=True,
                )
                if report.success and report.goal_success:
                    result["success"] = True
                    break
                previous_failure = {
                    "original_command": user_command,
                    "previous_plan": plan["task_graph"],
                    "failed_step_id": report.failed_step_id,
                    "error_message": report.failure_reason,
                    "current_recipe_roles": dict(self.roles),
                    "executed_step_count": report.executed_steps,
                    "remaining_goals": report.goal_check_report,
                }
        finally:
            # An aborted virtual cooking run must not leave a simulated burner on.
            cleanup = []
            try:
                objects = self.manager.get_metadata().get("objects", [])
            except Exception as exc:
                objects = []
                cleanup.append(
                    {"error": f"Cannot inspect switches during cleanup: {exc}"}
                )
            for obj in objects:
                if (
                    obj.get("objectType") == "StoveKnob"
                    and obj.get("isToggled") is not False
                ):
                    try:
                        event = self.manager.step(
                            action="ToggleObjectOff",
                            objectId=obj["objectId"],
                            forceAction=True,
                        )
                        observed = next(
                            (
                                o
                                for o in event.metadata.get("objects", [])
                                if o["objectId"] == obj["objectId"]
                            ),
                            {},
                        )
                        cleanup.append(
                            {
                                "objectId": obj["objectId"],
                                "success": bool(event.metadata.get("lastActionSuccess"))
                                and observed.get("isToggled") is False,
                            }
                        )
                    except Exception as exc:
                        cleanup.append(
                            {
                                "objectId": obj["objectId"],
                                "success": False,
                                "error": str(exc),
                            }
                        )
            result["abort_heat_cleanup"] = cleanup
            if any(not entry.get("success", False) for entry in cleanup):
                result["success"] = False
                result["cleanup_status"] = "FAILED_OR_UNKNOWN"
            save_json(
                {"result": result, "history": self.history},
                self.output / "cooking_result.json",
            )
        return result
