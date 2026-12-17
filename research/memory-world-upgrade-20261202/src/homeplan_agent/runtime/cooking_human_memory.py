"""Adapter to existing HumanAgent, MemoryManager and MemoryUpdater interfaces."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import uuid

from homeplan_agent.llm_agents.human import LLMHumanAgent
from homeplan_agent.memory.memory_manager import MemoryManager
from homeplan_agent.memory.memory_updater import MemoryUpdater
from homeplan_agent.runtime.cooking_dialogue import recovery_prompt
from homeplan_agent.runtime.error_classifier import ErrorClassifier
from homeplan_agent.schemas.memory_schema import HumanFeedbackEntry


class CookingHumanMemory:
    task_type = "cooking_serving"

    def __init__(self, path, user_id, scene_id, llm=None):
        self.user_id = user_id
        self.scene_id = scene_id
        self.manager = MemoryManager(str(path))
        self.updater = MemoryUpdater(self.manager)
        self.updater.set_context(user_id=user_id, scene_id=scene_id)
        self.human = LLMHumanAgent(llm)

    def context(self, stage=None):
        context = self.manager.get_memory_context(
            self.user_id, self.scene_id, self.task_type
        )
        context["preferences"] = [
            p.model_dump()
            for p in context["preferences"]
            if not p.scene_id or p.scene_id == self.scene_id
        ]
        context["failure_patterns"] = self.manager.get_failure_summaries(
            self.user_id, self.task_type, self.scene_id, stage=stage,
        )
        notes = []
        for entry in self.manager.get_memory_notes(self.user_id):
            try:
                payload = json.loads(entry["note"])
            except (ValueError, KeyError, TypeError):
                continue
            if (
                payload.get("scene_id") == self.scene_id
                and payload.get("task_type") == self.task_type
                and (not stage or payload.get("stage") == stage)
            ):
                notes.append(payload)
        context["episode_reflections"] = notes[-5:]
        context["historical_ids_are_not_current_plan_arguments"] = True
        return context

    def _note(self, payload, event_id):
        payload = {
            "schema": "cooking_episode_summary_v1",
            "scene_id": self.scene_id,
            "task_type": self.task_type,
            **payload,
        }
        self.manager.add_memory_note(
            self.user_id, json.dumps(payload, ensure_ascii=False), source_event=event_id
        )
        self.manager.save()

    def request_recovery(self, task_id, report, checkpoint):
        stage = checkpoint.get("stage")
        if stage:
            report = report.model_copy(update={"failure_stage": stage})
        failed = next((s for s in report.step_results if not s.success), None)
        classification = ErrorClassifier().classify(
            failure_reason=report.failure_reason or "",
            error_type=failed.error_type if failed else None,
            failed_skill=failed.skill if failed else "",
        )
        self.updater.update_after_task(
            {"task_id": task_id, "task_type": self.task_type, "status": "FAILED"},
            execution_report=report,
            error_classifications=[classification.model_dump()],
            record_plan=False,
        )
        if stage in {"cooking", "serving"}:
            original = recovery_prompt(checkpoint, stage, report.failure_reason or "")
            human_request = self.human.ask(
                original["question"], original["options"], reason="等待你决定如何继续。"
            ).human_request
            human_request.update(
                original,
                failed_step_id=report.failed_step_id or "goal_check",
                failed_skill=failed.skill if failed else "verify_goal",
                error_classification=classification.model_dump(),
            )
        else:
            human_request = self.human.ask_recovery(
                failed_step_id=report.failed_step_id or "goal_check",
                failed_skill=failed.skill if failed else "verify_goal",
                error_message=report.failure_reason or "Original goal not achieved.",
                error_classification=classification.model_dump(),
            ).human_request
        request = {
            "request_id": uuid.uuid4().hex,
            "status": "HALT_FOR_HUMAN",
            "original_goal": checkpoint.get("original_goal"),
            "human_request": human_request,
            "checkpoint": checkpoint,
            "failure": report.model_dump(),
        }
        self._note(
            {
                "task_id": task_id,
                "outcome": "AWAITING_HUMAN",
                "stage": stage,
                "observed_failure": report.failure_reason,
                "failed_skill": failed.skill if failed else "",
                "human_feedback": None,
                "original_goal_success": False,
                "reuse_rule": "This is a contextual failure, not permission to change future goals.",
            },
            request["request_id"],
        )
        return request

    def record_feedback(self, task_id, text, scope="current_task", stage=None):
        if scope not in ("current_task", "persistent"):
            raise ValueError("Feedback scope must be explicit.")
        if scope == "persistent":
            self.updater.update_after_task(
                {
                    "task_id": task_id,
                    "task_type": self.task_type,
                    "status": "HALT_FOR_HUMAN",
                },
                human_feedback={"type": "preference", "description": text},
                record_plan=False,
            )
        else:
            self.manager.add_human_feedback(
                self.user_id,
                HumanFeedbackEntry(
                    feedback_id="fb_" + uuid.uuid4().hex[:8],
                    user_id=self.user_id,
                    task_id=task_id,
                    feedback_type="correction",
                    description=text,
                    affected_plan="cooking serving recovery",
                    created_at=datetime.now(timezone.utc).isoformat(),
                ),
            )
            self.manager.save()
        self._note(
            {
                "task_id": task_id,
                "outcome": "HUMAN_FEEDBACK_RECEIVED",
                "stage": stage,
                "human_feedback": text,
                "scope": scope,
                "reuse_rule": "One-off feedback does not authorize a permanent goal change.",
            },
            task_id,
        )

    def record_outcome(
        self,
        task_id,
        report,
        feedback,
        original_goal_success,
        effective_goal_success,
        goal_revision=None,
    ):
        for failure in self.manager.get_failure_patterns(
            self.user_id, task_type=self.task_type, limit=100
        ):
            if failure.task_id == task_id and failure.scene_id == self.scene_id:
                failure.recovery_success = bool(effective_goal_success)
                failure.recovery_strategy = "human_feedback_then_replan"
        self.updater.update_after_task(
            {
                "task_id": task_id,
                "task_type": self.task_type,
                "status": "SUCCESS" if original_goal_success else "HALT_FOR_HUMAN",
            },
            execution_report=report,
            record_plan=bool(original_goal_success),
        )
        self._note(
            {
                "task_id": task_id,
                "outcome": "RECOVERY_EVALUATED",
                "human_feedback": feedback,
                "original_goal_success": bool(original_goal_success),
                "effective_goal_success": bool(effective_goal_success),
                "goal_revision": goal_revision,
                "reuse_rule": "Retrieve the failure and recovery strategy under matching scene conditions; retain the next user goal unless explicitly revised.",
            },
            task_id,
        )
