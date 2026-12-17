"""Pause a real task after cleaning. Resume it via the same session's checkpoint."""
from argparse import Namespace
from contextlib import contextmanager
import json
import os

import pytest
from dotenv import load_dotenv

from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.main import _run_task
from homeplan_agent.memory import MemoryManager
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.task_session import run_session
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from live_household_capabilities import DATA, ROOT, TestOperator as Operator, observed


@pytest.mark.ai2thor
def test_pause_revalidate_and_finish_without_repeating_cleanup(tmp_path):
    load_dotenv(ROOT / ".env")
    client = OpenAIClient(os.environ["QWEN_API_KEY"])
    scene = os.getenv("HOMEPLAN_TEST_SCENE", "FloorPlan1")
    cm = AI2ThorControllerManager(scene=scene, width=400, height=300)

    class User(Operator):
        resumed = False

        @contextmanager
        def execution_scope(self):
            yield lambda: not self.resumed and not observed(cm)[source]["isDirty"]

        def ask(self, question, choices, detail=""):
            if "end" in choices:
                if "resume" in choices and not self.resumed:
                    self.resumed = True
                    return HumanReply("choice", "resume")
                return HumanReply("choice", "end")
            return super().ask(question, choices, detail)

        def finish(self, message):
            pass

    try:
        candidates = sorted(observed(cm).values(), key=lambda o: (not o["visible"], o["distance"]))
        source = next(o["objectId"] for o in candidates if o["pickupable"] and o["dirtyable"]
                      and o["canFillWithLiquid"] and not o["isFilledWithLiquid"] and not o["isBroken"]
                      and cm.step("GetInteractablePoses", objectId=o["objectId"], standings=[True],
                                  horizons=[0, 30]).metadata.get("actionReturn"))
        if not observed(cm)[source]["isDirty"]:
            assert cm.step("DirtyObject", objectId=source, forceAction=True).metadata["lastActionSuccess"]
        task = f"请原地清洁 {source}，然后装入清水，始终不要拿起或移动容器。"
        args = Namespace(task=task, user_id="resume-study", use_ai2thor=True, ai2thor_scene_id=scene,
                         ai2thor_headless=True, kitchen_preset=None, scene_seed=42,
                         semantic_mapper_model=None, execute_symbolic=False)
        run_session(_run_task, args, client, cm, MemoryManager(storage_path=str(tmp_path / "memory.json")),
                    User(True, "water"), DATA / "home_scene.sample.json", DATA / "skill_library.sample.json",
                    DATA / "safety_rules.sample.json", tmp_path / "plan.json", ROOT)
        first, second = sorted(tmp_path.glob("session-*/turn-*"))
        checkpoint = json.loads((first / "checkpoint.json").read_text())
        record = json.loads((second / "turn.json").read_text())
        assert checkpoint["remaining_steps"] and record["resumed_from"] == "turn-001/checkpoint.json"
        assert record["resume_context"]["requires_new_approval"] and record["physical_goal_verified"]
        audits = [json.loads((p / "execution.json").read_text())["execution_audit"] for p in (first, second)]
        assert all(a["plan_matches_approval"] for a in audits) and audits[1]["consistent"]
        assert audits[0]["approved_sha256"] != audits[1]["approved_sha256"]
        effects = [[e["action"] for step in a["steps"] for e in step["simulator_actions"]
                    if e["success"] and e["action"] in {"CleanObject", "FillObjectWithLiquid"}] for a in audits]
        assert effects == [["CleanObject"], ["FillObjectWithLiquid"]]
        assert observed(cm)[source]["fillLiquid"] == "water" and not observed(cm)[source]["isDirty"]
    finally:
        cm.stop()
