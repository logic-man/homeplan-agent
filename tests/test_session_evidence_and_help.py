"""Live research paths. Only operator replies and controlled disturbances are scripted."""
import json
import os
import re
import shutil
import subprocess
import sys

import pytest
from dotenv import load_dotenv

import live_household_capabilities as household
import live_preference_lifecycle as preferences
import live_trajectory_study as trajectory

pytestmark = pytest.mark.ai2thor
ROOT = household.ROOT
SCENE = os.getenv("HOMEPLAN_TEST_SCENE", "FloorPlan1")


@pytest.fixture(autouse=True)
def api():
    load_dotenv(ROOT / ".env")
    if not os.getenv("QWEN_API_KEY"):
        pytest.fail("Live evaluation requires QWEN_API_KEY")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("scenario, cases", [
    ("continuous", ["prepare", "follow_up", "incompatible", "hazard"]),
    ("mismatch", ["mismatch"]),
    ("storage", ["storage"]),
])
def test_household_session(tmp_path, scenario, cases):
    out = tmp_path / scenario
    household.run(SCENE, out, scenario)
    rows = read(out / "results.json")
    assert [r["case"] for r in rows] == cases
    for row in rows:
        case = row["case"]
        assert row["passed"], (case, row["outcome"])
        folder = out / case
        if case in {"prepare", "follow_up", "storage"}:
            audit = read(folder / "execution.json")["execution_audit"]
            assert audit["plan_matches_approval"] and audit["consistent"], case
            assert audit["dispatch_count"] > 0 and audit["final_goal_verified"]
        else:
            assert not row["actions"] and row["status"] != "FAILED", case


def test_revise_interrupt_and_continue(tmp_path):
    out = tmp_path / "trajectory"
    trajectory.trial(SCENE, out, resume=True)
    rows = read(out / "results.json")
    assert [r["case"] for r in rows] == ["control", "revision", "disturbance", "resume"]
    assert not [(r["case"], r["reason"], r["effects"]) for r in rows if not r["passed"]]


def test_long_term_preference_and_one_time_exception(tmp_path):
    out = tmp_path / "preference"
    preferences.run(SCENE, out)
    rows = read(out / "results.json")
    assert [r["turn"] for r in rows] == list(range(1, 7))
    assert not [(r["turn"], r["outcome"]) for r in rows if not r["passed"]]


def test_help_reply_recalled_after_eight_intervening_turns(tmp_path):
    # Run the paper's session protocol in a scratch tree, never in published runs/.
    study = tmp_path / "research" / "session-help-reply-control"
    (study / "runs").mkdir(parents=True)
    (tmp_path / "homeplan_agent").symlink_to(ROOT / "homeplan_agent", target_is_directory=True)
    probe = shutil.copy(ROOT / "research" / study.name / "session_probe.py", study)
    subprocess.run([sys.executable, probe, SCENE, "full"], cwd=ROOT, check=True,
                   env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=600)
    evidence = read(study / "runs" / f"{SCENE}-full" / "evidence.json")
    rows = evidence["rows"]
    assert [r["case"] for r in rows] == ["incident", *(f"d{i}" for i in range(1, 9)), "recall"]
    assert any(e["reply"] == "text" and e["type"] == "recovery" for e in rows[0]["events"])
    assert all(r["step_count"] == 0 and r["record"]["status"] != "FAILED" for r in rows)
    assert set(re.findall(r"Z[0-9A-F]{12}", (rows[-1]["qa"] or "").upper())) == {evidence["expected"]}
