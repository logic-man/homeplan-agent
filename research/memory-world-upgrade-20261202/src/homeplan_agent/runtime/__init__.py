from homeplan_agent.runtime.object_resolver import resolve_object
from homeplan_agent.runtime.validators import StaticValidator
from homeplan_agent.runtime.io_utils import load_json, save_json
from homeplan_agent.runtime.planning_precondition import (
    PlanningPreconditionGuard,
    PlanningPreconditionError,
    PreconditionResult,
)


def __getattr__(name):
    if name == "LLMHomePlanOrchestrator":
        from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator
        return LLMHomePlanOrchestrator
    if name == "run_grounding_pipeline":
        from homeplan_agent.runtime.grounding_pipeline import run_grounding_pipeline
        return run_grounding_pipeline
    if name == "build_grounding_prompt_section":
        from homeplan_agent.runtime.grounding_pipeline import build_grounding_prompt_section
        return build_grounding_prompt_section
    if name == "ErrorClassifier":
        from homeplan_agent.runtime.error_classifier import ErrorClassifier
        return ErrorClassifier
    if name == "EmbodiedExecutor":
        from homeplan_agent.runtime.embodied_executor import EmbodiedExecutor
        return EmbodiedExecutor
    if name == "MemoryManager":
        from homeplan_agent.memory import MemoryManager
        return MemoryManager
    if name == "MemoryUpdater":
        from homeplan_agent.memory import MemoryUpdater
        return MemoryUpdater
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LLMHomePlanOrchestrator",
    "resolve_object",
    "StaticValidator",
    "load_json",
    "save_json",
    "PlanningPreconditionGuard",
    "PlanningPreconditionError",
    "PreconditionResult",
    "run_grounding_pipeline",
    "build_grounding_prompt_section",
    "ErrorClassifier",
    "EmbodiedExecutor",
    "MemoryManager",
    "MemoryUpdater",
]
