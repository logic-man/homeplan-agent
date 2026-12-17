"""Regressions for execution outcomes and read-only scene queries."""
import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from homeplan_agent import main
from homeplan_agent.llm_agents.scene_qa import LLMSceneQAAgent
from homeplan_agent.runtime.embodied_executor import EmbodiedExecutor
from homeplan_agent.runtime.llm_orchestrator import LLMHomePlanOrchestrator
from homeplan_agent.runtime.studio_server import Studio
from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorExecutionReport
from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder
from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor


@pytest.mark.parametrize(("actions_ok", "goal_ok", "expected"), [
    (True, True, "SUCCESS"), (True, False, "FAILED"), (False, False, "FAILED"),
])
def test_embodied_outcome(monkeypatch, actions_ok, goal_ok, expected):
    monkeypatch.setattr(AI2ThorSceneGraphBuilder, "build", lambda *_: Mock())
    report = AI2ThorExecutionReport(task_id="t", scene_id="s", success=actions_ok,
        goal_success=goal_ok, status="SUCCESS" if actions_ok else "FAILED")
    monkeypatch.setattr(AI2ThorSkillExecutor, "execute_plan", lambda *a, **kw: report)
    result, _ = EmbodiedExecutor(None, max_replan=0).run_with_recovery({"status": "SUCCESS"})
    assert result["status"] == expected


def test_human_halt_prevents_automatic_retry(monkeypatch):
    monkeypatch.setattr(AI2ThorSceneGraphBuilder, "build", lambda *_: Mock())
    report = AI2ThorExecutionReport(task_id="t", scene_id="s", status="HALT_FOR_HUMAN",
                                    failure_reason="approval required")
    monkeypatch.setattr(AI2ThorSkillExecutor, "execute_plan", lambda *a, **kw: report)
    callback = Mock()
    result, _ = EmbodiedExecutor(None, replan_callback=callback).run_with_recovery({"status": "SUCCESS"})
    assert result["status"] == "HALT_FOR_HUMAN"
    callback.assert_not_called()


def test_cli_persists_scene_error_and_exits(monkeypatch, tmp_path):
    def unavailable(*args):
        raise RuntimeError("scene unavailable")

    monkeypatch.setattr(AI2ThorSceneGraphBuilder, "build", unavailable)
    monkeypatch.setattr(LLMHomePlanOrchestrator, "run", lambda *a, **kw: {"status": "SUCCESS"})
    output = tmp_path / "plan.json"
    args = SimpleNamespace(task="test", semantic_mapper_model=None, execute_symbolic=False,
        use_ai2thor=True, ai2thor_scene_id="s", scene_graph_output="scene.json",
        ai2thor_report_output="report.json")
    with pytest.raises(SystemExit) as error:
        main._run_task(args, Mock(), SimpleNamespace(scene_setup_report=None), None, None,
                       tmp_path / "home", "", "", output, tmp_path / "execution.json", tmp_path)
    assert error.value.code == 1
    saved = json.loads(output.read_text())
    assert saved["status"] == "FAILED"
    assert "scene unavailable" in saved["halt_reason"]


def test_studio_observes_worker_failure_after_finish(tmp_path):
    from homeplan_agent.runtime import studio_server
    from unittest.mock import patch

    studio = Studio(runs=tmp_path)
    studio.directory = tmp_path
    studio.worker = {"id": "world", "identity": "old", "pid": 123}
    (tmp_path / "events.jsonl").write_text("", encoding="utf-8")
    studio.event({"kind": "finish", "message": "execution ended"})
    with patch.object(studio_server, "worker_identity", return_value=None):
        state = studio.state()
        assert state["status"] == "scene_lost"
        assert state["can_reset"]
        assert not studio.start("不应自动重置")


def test_explicit_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        main._load_config(str(tmp_path / "missing.yaml"))


def test_qa_uses_object_to_parent_edges_and_counts_physical_objects():
    graph = HomeSceneGraph(scene_id="s", nodes=[
        {"node_id": "r", "node_type": "room", "name": "厨房"},
        {"node_id": "bot", "node_type": "robot", "name": "机器人"},
        {"node_id": "m", "node_type": "object", "name": "杯子"},
        {"node_id": "t", "node_type": "furniture", "name": "桌子"},
    ], edges=[{"source": "m", "relation": "on", "target": "t"}])
    context = LLMSceneQAAgent._build_scene_qa_context(graph, None)
    assert "杯子 --on--> 桌子" in context
    assert "物体总数: 2" in context


def test_terminal_goals_track_each_objects_last_manipulation():
    checker = GraphGoalChecker(HomeSceneGraph(scene_id="s"))
    steps = [
        {"skill": "place", "args": {"object_id": "cup", "target": "sink"}},
        {"skill": "place", "args": {"object_id": "plate", "target": "table"}},
        {"skill": "grasp", "args": {"object_id": "cup"}},
    ]
    goals = checker.infer_goal_conditions({"task_graph": {"steps": steps}})
    assert [(g["predicate"], g["object"]) for g in goals] == [
        ("object_at_target", "plate"), ("holding", "cup")]
    assert not checker.check_goal_conditions(checker.infer_goal_conditions({}))["task_success"]


def test_search_needs_observation_of_the_target():
    checker = GraphGoalChecker(HomeSceneGraph(scene_id="s"))
    goals = checker.infer_goal_conditions({"task_type": "search", "task_graph": {"steps": [
        {"skill": "detect_object", "args": {"object_id": "cup"}}]}})
    assert goals[0]["predicate"] == "object_detected"
    assert not checker.check_goal_conditions(goals)["task_success"]
