"""Test successful symbolic execution of a pick_and_place task."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator
from mock_client import MockLLMClient

DATA_DIR = PROJECT_ROOT / "homeplan_agent" / "data"


def _data_path(filename: str) -> str:
    return str(DATA_DIR / filename)


class TestSymbolicExecutorSuccess:

    def test_full_pipeline_with_symbolic_execution(self):
        """Run full pipeline with --execute-symbolic and verify execution report."""
        llm = MockLLMClient()
        orch = LLMHomePlanOrchestrator(llm)
        result = orch.run(
            user_command="请把客厅桌上的杯子放到厨房水槽里",
            scene_path=_data_path("home_scene.sample.json"),
            skills_path=_data_path("skill_library.sample.json"),
            safety_path=_data_path("safety_rules.sample.json"),
            execute_symbolic=True,
        )

        # Planning should succeed
        assert result["status"] == "SUCCESS"
        assert result["task_type"] == "pick_and_place"

        # Symbolic execution should be present
        sym_exec = result.get("symbolic_execution")
        assert sym_exec is not None
        assert sym_exec["enabled"] is True
        assert sym_exec["success"] is True
        assert sym_exec["goal_success"] is True

        # Raw execution report should be present
        exec_report = result.get("_execution_report")
        assert exec_report is not None

        # Verify execution report specifics
        assert exec_report.success is True
        assert exec_report.goal_success is True
        assert exec_report.status == "SUCCESS"
        assert exec_report.executed_steps == exec_report.total_steps
        assert exec_report.failed_step_id is None
        assert exec_report.failure_reason is None

        # Verify final state: cup_01 should be at sink_01
        fs = exec_report.final_state_summary
        objects = fs.get("objects", {})
        assert "cup_01" in objects
        assert objects["cup_01"]["location"] == "sink_01"
        assert objects["cup_01"]["parent_receptacle"] == "sink_01"
        assert objects["cup_01"]["held"] is False

        # Robot should not be holding anything
        robot = fs.get("robot", {})
        assert robot["holding"] is None

        # All steps should have results
        assert len(exec_report.step_results) == exec_report.total_steps
        for sr in exec_report.step_results:
            assert sr.success is True
            assert sr.status == "SUCCESS"

    def test_skill_sequence_includes_inspection(self):
        """Verify inspect_object is present and executed in the sequence."""
        llm = MockLLMClient()
        orch = LLMHomePlanOrchestrator(llm)
        result = orch.run(
            user_command="请把客厅桌上的杯子放到厨房水槽里",
            scene_path=_data_path("home_scene.sample.json"),
            skills_path=_data_path("skill_library.sample.json"),
            safety_path=_data_path("safety_rules.sample.json"),
            execute_symbolic=True,
        )

        exec_report = result["_execution_report"]
        skills_executed = [sr.skill for sr in exec_report.step_results]
        assert "inspect_object" in skills_executed
        assert "grasp" in skills_executed
        assert "place" in skills_executed

        # inspect_object should be before grasp in execution order
        inspect_idx = skills_executed.index("inspect_object")
        grasp_idx = skills_executed.index("grasp")
        assert inspect_idx < grasp_idx
