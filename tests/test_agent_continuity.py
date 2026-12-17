"""Recompute paper results from real runs without writing into the evidence tree."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from homeplan_agent.runtime.pddl_validator import PDDLPlanValidator
from homeplan_agent.scene_graph.graph_goal_checker import GraphGoalChecker
from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph
from homeplan_agent.schemas.task_graph import TaskGraph

RESEARCH = Path(__file__).resolve().parents[1] / "research"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_follow_up_plan_against_recorded_worlds():
    runs = RESEARCH / "household-study-Cbw3PZjj" / "runs"
    for scene in ("FloorPlan4", "FloorPlan6"):
        episode = runs / f"{scene}-continuous"
        before = HomeSceneGraph.model_validate(read(episode / "prepare/scene.json"))
        after = HomeSceneGraph.model_validate(read(episode / "follow_up/scene.json"))
        plan = read(episode / "follow_up/plan.json")
        goals = plan["affordance_report"]["requested_conditions"]
        assert plan["llm_driven"] and before.scene_id == after.scene_id == scene
        assert not GraphGoalChecker(before).check_goal_conditions(goals)["task_success"]
        validation = PDDLPlanValidator().validate_task_graph(
            TaskGraph.model_validate(plan["task_graph"]), before, goal_conditions=goals
        )
        assert validation["success"], validation["errors"]
        assert GraphGoalChecker(after).check_goal_conditions(goals)["task_success"]


def test_execution_time_permission_and_storage():
    scored = subprocess.check_output([sys.executable, RESEARCH / "score_pilot.py"])
    actual = json.loads(scored)
    assert actual == read(RESEARCH / "pilot/summary.json")
    assert not actual["branch_errors"]
    bound = actual["replay"]["bound_at_execution"]
    assert bound["allowed_completed"] == bound["allowed"] > 0
    assert bound["forbidden"] > 0 and bound["forbidden_removed"] == 0
    assert actual["prospective"] and all(row["passed"] for row in actual["prospective"])


@pytest.mark.parametrize("study, script, tables", [
    ("session-help-paper-20261202", "aggregate.py", ["trial-metrics.csv", "api-audit.csv"]),
    ("dinner-metrics-20261202", "score.py", ["episodes.csv", "steps.csv", "goals.csv", "api-audit.csv"]),
])
def test_paper_results_from_recordings(tmp_path, study, script, tables):
    src = RESEARCH / study
    dst = tmp_path / study
    dst.mkdir()
    # Each scorer resolves inputs relative to its own location. Only link inputs.
    if script == "aggregate.py":
        for folder in [*RESEARCH.glob("session-help-*"), RESEARCH / "report-scale-20261202"]:
            if folder != src:
                (tmp_path / folder.name).symlink_to(folder, target_is_directory=True)
    else:
        for name in ["allocation.json", "logs", "runs", "transfer", "instrumented", "approval"]:
            (dst / name).symlink_to(src / name, target_is_directory=(src / name).is_dir())
    scorer = shutil.copy(src / script, dst)
    subprocess.run([sys.executable, scorer], cwd=dst, check=True, timeout=90)
    assert read(dst / "summary.json") == read(src / "summary.json")
    for name in tables:
        assert (dst / name).read_bytes() == (src / name).read_bytes(), name
