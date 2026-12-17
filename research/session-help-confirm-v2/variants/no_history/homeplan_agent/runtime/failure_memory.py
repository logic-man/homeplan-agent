"""Keep failed plans inspectable and reuse verified state requirements."""
from __future__ import annotations

import re
from uuid import uuid4

from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorExecutionReport, AI2ThorStepResult


class PlanningRejected(RuntimeError):
    def __init__(self, stage, task_graph, validation):
        self.stage = stage
        self.task_graph = task_graph
        self.validation = validation
        messages = [str(e.get("message") or "") for e in validation.get("errors", [])]
        super().__init__("；".join(text for text in messages if text) or "计划校验失败")


def planning_failure_report(error, task_id, scene_id):
    validation = error.validation
    issue = next(iter(validation.get("errors") or []), {})
    step_id = issue.get("step_id")
    target = next((step for step in error.task_graph.get("steps", []) if step["step_id"] == step_id), None)
    steps = [
        AI2ThorStepResult(step_id=step_id, skill=target["skill"], args=target.get("args") or {},
                          error_type=issue.get("type"), error_message=issue.get("message"))
    ] if target else []
    return AI2ThorExecutionReport(
        task_id=task_id, scene_id=scene_id, failure_stage=error.stage,
        failed_step_id=step_id, failure_reason=str(error),
        step_results=steps,
        validation_report={
            "errors": validation.get("errors", []),
            "pddl": {"object_mapping": (validation.get("pddl") or {}).get("object_mapping", {})},
        },
    )


def summarize_failure(report, step):
    validation = getattr(report, "validation_report", None) or {}
    issue = next(iter(validation.get("errors") or []), {})
    message = issue.get("message") or getattr(step, "error_message", None) or getattr(report, "failure_reason", "") or ""
    native = [getattr(action, "error_message", None) for action in getattr(step, "low_level_actions", [])
              if not getattr(action, "success", False)]
    mapping = (validation.get("pddl") or {}).get("object_mapping") or {}
    predicates = []
    if match := re.search(r"Preconditions \[(.*?)\] of ", message):
        def bind(symbol):
            return mapping.get(symbol.group(), symbol.group())
        predicates = [re.sub(r"\bo[0-9]+\b", bind, item.strip()) for item in match[1].split(", ")]
    details = {
        "args": getattr(step, "args", {}) or {},
        "unsatisfied_preconditions": predicates,
        "native_errors": [item[:300] for item in native if item][-3:],
    }
    hint = ""
    if any(p.startswith("near(") for p in predicates):
        hint = "若当前绑定对象仍缺少接近条件，在相关动作前补足接近动作，再校验完整序列。"
    elif predicates:
        hint = "根据当前场景检查这些前置条件，保留已通过的动作前缀，再校验完整序列。"
    elif "No valid positions" in message or any("No valid positions" in item for item in native if item):
        hint = "重新核对当前持物与目标容器的可见性和可放置空间，避免原条件下重复派发放置。"
    return issue.get("type") or getattr(step, "error_type", None), message[:1500], details, hint


def repair_remembered_approach(plan, validation, context):
    """Only restore a missing near fact corroborated by the current validator."""
    issue = next(iter(validation.get("errors") or []), {})
    if issue.get("type") != "pddl_precondition_failed":
        return None
    match = re.match(r"Preconditions \[near\((o\d+)\)\] of ", issue.get("message") or "")
    if not match:
        return None
    target = (validation.get("pddl") or {}).get("object_mapping", {}).get(match[1])
    steps = plan.get("steps") or []
    index = next((i for i, step in enumerate(steps) if step["step_id"] == issue.get("step_id")), None)
    if target is None or index is None:
        return None
    skill = steps[index]["skill"]
    memory = context.get("memory", context)
    if skill not in {"place", "toggle_on", "toggle_off", "wait_until_cooked", "crack_egg", "inspect_object"} or not any(
        item.get("failed_step_skill") == skill
        and item.get("error_category") == "pddl_precondition_failed"
        and any(p.startswith("near(") for p in (item.get("failure_details") or {}).get("unsatisfied_preconditions", []))
        for item in memory.get("failure_patterns", [])
    ):
        return None
    approach = {"step_id": "remembered_near_" + uuid4().hex[:8], "skill": "navigate", "args": {"target": target}}
    return {**plan, "steps": [*steps[:index], approach, *steps[index:]]}
