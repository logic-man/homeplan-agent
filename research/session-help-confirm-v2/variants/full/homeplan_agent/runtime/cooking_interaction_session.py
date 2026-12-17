"""Checkpointed cooking/serving experiment using the existing human/memory stack."""

from __future__ import annotations

import json
from pathlib import Path
import uuid

from homeplan_agent.runtime.failure_memory import PlanningRejected, planning_failure_report, repair_remembered_approach
from homeplan_agent.llm_agents.planner import LLMPlannerAgent
from homeplan_agent.llm_agents.plan_repair import LLMPlanRepairAgent
from homeplan_agent.runtime.cooking_orchestrator import (
    CookingOrchestrator,
    recipe_goals,
)
from homeplan_agent.runtime.cooking_dialogue import interpret_reply, recovery_prompt
from homeplan_agent.runtime.cooking_human_memory import CookingHumanMemory
from homeplan_agent.runtime.io_utils import save_json
from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker
from homeplan_agent.schemas.task_graph import TaskGraph
from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorExecutionReport
from homeplan_agent.simulators.ai2thor_skill_executor import (
    AI2ThorSkillExecutor,
    _BoundGraphResolver,
)

_SERVING_INSTRUCTIONS = """
这是保留原始装盘目标的人机协作阶段；熟蛋已由真实烹饪子任务产生。
只输出从当前观察状态恢复执行所需的剩余步骤，不重放烹饪，不改动目标，不假装失败动作成功。
必须遵守当前 independent_goals，使用当前 recipe_roles 和 inventory 中的精确ID。
若手中已持有失败放置的鸡蛋，先导航到目标并 place，不要再次 grasp。
允许根据真实人类反馈清理台面、移动空盘子或更换明确指定的盘子；仍需PDDL和原生执行验证。
记忆仅为历史经验，不能拿历史物体ID当本次参数，不能把临时许可当永久偏好。
不要发明未实现的搅拌、折叠、手工摆放或调味动作。
"""



class _ServingBudget:
    def _call_llm(self, system_prompt, user_prompt, temperature=0):
        return self.llm.chat_with_json(
            [
                {
                    "role": "system",
                    "content": system_prompt + "\n" + _SERVING_INSTRUCTIONS,
                },
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=8000,
        )


class ServingPlanner(_ServingBudget, LLMPlannerAgent):
    pass


class ServingRepairer(_ServingBudget, LLMPlanRepairAgent):
    pass


class CookingInteractionSession:
    def __init__(
        self, llm, manager, output_dir, memory_path, user_id="cooking_demo_user"
    ):
        self.manager = manager
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.task_id = "hitl_" + uuid.uuid4().hex[:8]
        preset = getattr(manager, "kitchen_preset", None)
        preset_key = preset if isinstance(preset, str) else "base"
        if preset is not None and not isinstance(preset, str):
            from hashlib import sha256
            preset_key = "custom-" + sha256(preset.model_dump_json().encode()).hexdigest()[:16]
        scene_key = f"{manager.scene}:{preset_key}:{getattr(manager, 'scene_seed', 42)}"
        self.bridge = CookingHumanMemory(memory_path, user_id, scene_key, llm)
        self.cooking = CookingOrchestrator(
            llm,
            manager,
            self.output / "cooking_phase",
            memory_context=self.bridge.context("cooking"),
        )
        self.planner = ServingPlanner(llm)
        self.repairer = ServingRepairer(llm)
        self.serving_skills = {
            k: v
            for k, v in self.cooking.skills.items()
            if k in {"navigate", "approach", "grasp", "place", "inspect_object"}
        }
        self.original_goal = "Two genuinely cooked eggs served on a plate, all stove knobs off, hands empty."
        self.original_command = ""
        self.mode = "plate"
        self.plate_id = None
        self.counter_id = None
        self.pending = None
        self.pending_stage = "cooking"
        self.feedback = []
        self.history = []
        save_json(self.bridge.context(), self.output / "retrieved_memory_before.json")

    def _graph(self):
        return self.cooking.builder.build(self.manager.scene)

    def _roles(self):
        return {
            **(self.cooking.roles or {}),
            "plate": self.plate_id,
            "serving_counter": self.counter_id,
        }

    def _goals(self):
        roles = self.cooking.roles
        if self.mode == "pan":
            return recipe_goals(roles)
        target = self.plate_id if self.mode == "plate" else self.counter_id
        return [
            *(
                {
                    "id": f"cooked_{key}",
                    "predicate": "object_cooked",
                    "object": roles[key],
                }
                for key in ("egg_1", "egg_2")
            ),
            *(
                {
                    "id": f"served_{key}",
                    "predicate": "object_at_target",
                    "object": roles[key],
                    "target": target,
                }
                for key in ("egg_1", "egg_2")
            ),
            {"id": "stove_off", "predicate": "all_burners_off"},
            {"id": "hands_empty", "predicate": "not_holding"},
        ]

    def _select_serving_objects(self):
        graph = self._graph()
        pan = graph.get_node(self.cooking.roles["pan"])

        def distance(node):
            a, b = node.properties["position"], pan.properties["position"]
            return (a["x"] - b["x"]) ** 2 + (a["z"] - b["z"]) ** 2

        plates = sorted(
            [
                n
                for n in graph.nodes
                if n.properties.get("category") == "Plate"
                and not n.properties.get("receptacle_object_ids")
            ],
            key=distance,
        )
        if not plates:
            raise ValueError("No empty native plate is available.")
        self.plate_id = plates[0].node_id
        counters = [
            n for n in graph.nodes if n.properties.get("category") == "CounterTop"
        ]
        self.counter_id = min(
            counters, key=lambda n: n.properties["position"]["x"]
        ).node_id

    @staticmethod
    def _planning_node(node):
        keys = {
            "category",
            "position",
            "pickupable",
            "receptacle",
            "parent_receptacles",
            "receptacle_object_ids",
            "toggled",
            "cooked",
            "open",
            "controlled_objects",
        }
        return {
            "node_id": node.node_id,
            "properties": {k: v for k, v in node.properties.items() if k in keys},
        }

    def _plan_serving(self, graph):
        goals = self._goals()
        context = {
            "recipe_roles": self._roles(),
            "independent_goals": goals,
            "objects": [self._planning_node(n) for n in graph.nodes],
            "inventory": self.manager.get_metadata().get("inventoryObjects", []),
            "human_feedback": self.feedback,
            "memory_context": self.bridge.context("serving"),
            "original_goal": self.original_goal,
            "effective_goal_mode": self.mode,
        }
        message = self.planner.run(
            user_command=self.original_goal,
            task_type="interact",
            risk_level="medium",
            skill_library=self.serving_skills,
            affordance_report={"recipe_roles": self._roles()},
            grounding_context=json.dumps(context, ensure_ascii=False),
        )
        if message.status != "SUCCESS":
            raise RuntimeError(message.current_context)
        task = TaskGraph.model_validate(message.output_payload["task_graph"])
        for attempt in range(3):
            validated_task = task.model_dump()
            validation = self.cooking.validator.validate_task_graph(
                task,
                graph,
                skill_library=self.serving_skills,
                safety_rules=self.cooking.rules,
                goal_conditions=goals,
                artifact_dir=self.output
                / f"serving_pddl_{len(self.history)}_{attempt}",
            )
            if validation["success"]:
                return {
                    "task_id": self.task_id,
                    "task_type": "interact",
                    "status": "SUCCESS",
                    "task_graph": task.model_dump(),
                    "validation_report": validation,
                }, goals
            if attempt == 2 or validation["status"] == "HALT_FOR_HUMAN":
                break
            recovered = repair_remembered_approach(validated_task, validation, context["memory_context"])
            if recovered is not None:
                task = TaskGraph.model_validate(recovered)
                continue
            repaired = self.repairer.run(
                task_graph=task,
                validation_report={
                    **validation,
                    "serving_context": context,
                    "valid_object_ids": [n.node_id for n in graph.nodes],
                    "skill_library": {
                        k: v.model_dump() for k, v in self.serving_skills.items()
                    },
                },
            )
            if (
                repaired.status != "SUCCESS"
                or "task_graph" not in repaired.output_payload
            ):
                break
            task = TaskGraph.model_validate(repaired.output_payload["task_graph"])
        raise PlanningRejected("serving", validated_task, validation)

    def _failed_report(self, exc):
        if isinstance(exc, PlanningRejected):
            return planning_failure_report(exc, self.task_id, self.manager.scene)
        return AI2ThorExecutionReport(
            task_id=self.task_id,
            scene_id=self.manager.scene,
            failure_reason=f"{type(exc).__name__}: {exc}",
        )

    def _request_human(self, report, stage):
        checkpoint = {
            "original_goal": self.original_goal,
            "effective_goal_mode": self.mode,
            "roles": self._roles(),
            "inventory": self.manager.get_metadata().get("inventoryObjects", []),
            "scene_graph": self._graph().model_dump(),
            "stage": stage,
        }
        self.pending = self.bridge.request_recovery(self.task_id, report, checkpoint)
        self.pending_stage = stage
        self.pending["feedback_path"] = str(
            self.output / ("human_feedback_" + self.pending["request_id"] + ".json")
        )
        save_json(self.pending, self.output / "human_request.json")
        self.history.append({"stage": stage, "report": report.model_dump()})
        save_json(self.history, self.output / "phase_history.json")
        print("HUMAN_INPUT_REQUIRED", self.pending["request_id"], flush=True)
        return self.pending

    def _serve(self):
        try:
            if self.plate_id is None:
                self._select_serving_objects()
            graph = self._graph()
            goals = self._goals()
            checked = GraphGoalChecker(
                graph, _BoundGraphResolver(graph)
            ).check_goal_conditions(goals)
            if checked["task_success"]:
                report = AI2ThorExecutionReport(
                    task_id=self.task_id,
                    scene_id=self.manager.scene,
                    status="SUCCESS",
                    success=True,
                    goal_success=True,
                    goal_condition_success=1,
                    goal_check_report=checked,
                )
            else:
                plan, goals = self._plan_serving(graph)
                save_json(plan, self.output / f"serving_plan_{len(self.history)}.json")
                report = AI2ThorSkillExecutor(
                    self.manager, self.cooking.builder, self.manager.scene
                ).execute_plan(
                    plan,
                    goal_conditions=goals,
                    skill_library=self.serving_skills,
                    safety_rules=self.cooking.rules,
                )
        except Exception as exc:
            report = self._failed_report(exc)
        save_json(report.model_dump(), self.output / "serving_execution.json")
        if not (report.success and report.goal_success):
            return self._request_human(report, "serving")
        original = self.mode == "plate"
        self.bridge.record_outcome(
            self.task_id,
            report,
            self.feedback,
            original,
            True,
            None if original else self.mode,
        )
        result = {
            "status": "SUCCESS" if original else "SUCCESS_WITH_APPROVED_GOAL_REVISION",
            "success": True,
            "original_goal_success": original,
            "effective_goal_success": True,
            "effective_goal_mode": self.mode,
            "human_interventions": len(self.feedback),
            "goal_report": report.goal_check_report,
            "recipe_roles": self._roles(),
        }
        save_json(result, self.output / "interaction_result.json")
        save_json(
            self.bridge.context(), self.output / "retrieved_memory_after_recovery.json"
        )
        return result

    def start(self, command):
        self.original_command = command
        return self._cook_and_continue()

    def _cook_and_continue(self):
        try:
            result = self.cooking.run(
                "将两颗鸡蛋在指定锅内煎熟，关闭全部炉灶并保持空手。烹饪子任务后还要继续装盘。"
            )
            if not result["success"]:
                report = AI2ThorExecutionReport.model_validate(
                    self.cooking.history[-1]["execution_report"]
                )
                return self._request_human(report, "cooking")
        except Exception as exc:
            return self._request_human(self._failed_report(exc), "cooking")
        return self._serve()

    def respond(self, request_id, text):
        """Accept a chat reply for the active request; clarify without resuming."""
        if not self.pending or request_id != self.pending["request_id"]:
            raise ValueError("Feedback must match the active request_id.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Actual human feedback is required.")
        base = recovery_prompt(
            self.pending["checkpoint"],
            self.pending_stage,
            self.pending["failure"].get("failure_reason") or "",
        )
        proposal = self.pending.pop("conversation_proposal", None)
        control, clarification = interpret_reply(
            text, proposal, self.pending["human_request"].get("choice_ids", [])
        )
        feedback = {
            "request_id": request_id,
            "description": text,
            "scope": "current_task",
        }
        if control == "stop":
            return self.resume({**feedback, "cancel": True})
        if control in ("keep_current", "guidance"):
            return self.resume(feedback)
        if (
            control == "use_counter"
            and self.pending_stage == "serving"
            and self.counter_id
        ):
            description = "用户确认仅本次改为将两颗熟蛋放到左侧台面。回复：" + text
            return self.resume(
                {
                    **feedback,
                    "description": description,
                    "goal_revision": "counter",
                    "allow_goal_change": True,
                }
            )
        if (
            control == "propose_counter"
            and self.pending_stage == "serving"
            and self.counter_id
        ):
            self.pending["conversation_proposal"] = "use_counter"
            base.update(
                question="你是说仅这次把两颗熟蛋放到左侧台面，把装盘要求改掉？",
                options=["确认", "保持当前目标", "停止任务"],
                choice_ids=["confirm", "keep_current", "stop"],
            )
        else:
            base["question"] = (
                f"{base['question']} {clarification or '可以保留当前目标，或选一个明确列出的选项。'}"
            )
        self.pending["human_request"].update(base)
        save_json(self.pending, self.output / "human_request.json")
        return self.pending

    def resume(self, feedback):
        if not self.pending or feedback.get("request_id") != self.pending["request_id"]:
            raise ValueError("Feedback must match the active request_id.")
        text = feedback.get("description", "").strip()
        if not text:
            raise ValueError("Actual human feedback is required.")
        revision = feedback.get("goal_revision")
        if revision not in (None, "pan", "counter"):
            raise ValueError("Unknown explicit goal revision.")
        if revision and feedback.get("allow_goal_change") is not True:
            raise ValueError("A goal revision requires explicit human permission.")
        scope = feedback.get("scope", "current_task")
        if scope not in ("current_task", "persistent"):
            raise ValueError("Invalid feedback scope.")
        plate = feedback.get("target_plate_id")
        if plate:
            node = self._graph().get_node(plate)
            if not node or node.properties.get("category") != "Plate":
                raise ValueError(
                    "target_plate_id must identify an observed native Plate."
                )
        self.bridge.record_feedback(self.task_id, text, scope, stage=self.pending_stage)
        self.feedback.append(dict(feedback))
        if revision:
            self.mode = revision
        if plate:
            self.plate_id = plate
        self.pending = None
        save_json(self.feedback, self.output / "human_feedback_history.json")
        save_json(
            self.bridge.context(), self.output / "retrieved_memory_after_feedback.json"
        )
        self.cooking.memory_context = {
            "memory": self.bridge.context("cooking"),
            "human_feedback": self.feedback,
        }
        if feedback.get("cancel") is True:
            result = {
                "status": "CANCELLED",
                "original_goal_success": False,
                "effective_goal_success": False,
            }
            save_json(result, self.output / "interaction_result.json")
            return result
        return (
            self._cook_and_continue()
            if self.pending_stage == "cooking"
            else self._serve()
        )
