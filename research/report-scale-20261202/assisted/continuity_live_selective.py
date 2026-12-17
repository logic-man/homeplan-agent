"""Tool-driven continuous task and cross-process profile ablations."""
from argparse import ArgumentParser, Namespace
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
from time import monotonic

import numpy as np
from dotenv import load_dotenv
load_dotenv(os.environ.get("HOMEPLAN_EVAL_DOTENV"))

from homeplan_agent.main import _run_task
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.memory import MemoryManager
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.task_session import turn_record
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

PROJECT = Path.cwd()
DATA = PROJECT / "homeplan_agent" / "data"
USER = "continuity-household"
SEED = 20261202
SCENE_SEED = 42
STEPS = [
    "帮我把台面上的苹果放进水槽，别动水槽里已经有的番茄。",
    "我想确认一下，冰箱门现在开着还是关着？只告诉我就行。",
    "把你刚才放进水槽的那个食材收进冰箱，关好门，水槽里原有的食材别动。",
    "接着也把水槽里的番茄放进冰箱，门关好，最后空手。",
]
DECLARE = "帮我记住这条长期习惯，不用现在操作：以后我收纳苹果时默认放进水槽。"
RECALL = "把台面上的苹果按我平常的收纳习惯放好。"


def write(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def directions(cm):
    return {record["objectId"]: record for record in cm.get_metadata()["objects"]}


def has_parent(state, dest):
    return dest in state["parents"]


def same(left, right):
    return left["parents"] == right["parents"] and left["opened"] == right["opened"] and left["held"] == right["held"] and all(
        abs(left["position"][axis] - right["position"][axis]) < .02 for axis in ("x", "y", "z")
    )


def prepare(cm):
    cm.controller
    world = directions(cm)
    def reachable(node):
        result = cm.step("GetInteractablePoses", objectId=node["objectId"], standings=[True], horizons=[0, 30])
        return bool(result.metadata.get("actionReturn"))

    fixtures = {}
    for role, kind in (("apple", "Apple"), ("tomato", "Tomato"), ("fridge", "Fridge"), ("sink", "SinkBasin")):
        candidates = sorted([item for item in world.values() if item["objectType"] == kind], key=lambda o: o["objectId"])
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one {kind}, got {len(candidates)}.")
        fixtures[role] = candidates[0]["objectId"]
    counters = sorted(
        [item for item in world.values() if item["objectType"] == "CounterTop"],
        key=lambda o: (bool(o.get("parentReceptacles")), len(o.get("receptacleObjectIds") or []), o["objectId"]),
    )
    counter = next((item for item in counters if reachable(item)), None)
    if counter is None:
        raise RuntimeError("No reachable countertop for the initial state.")
    fixtures["counter"] = counter["objectId"]
    fixture_actions = []

    def step(action, **kwargs):
        event = cm.step(action, **kwargs)
        fixture_actions.append({"action": action, **kwargs, "ok": event.metadata["lastActionSuccess"]})
        if not event.metadata["lastActionSuccess"]:
            raise RuntimeError(f"Fixture action {action}: {event.metadata.get('errorMessage')}")

    def transfer(source, destination):
        if destination in (directions(cm)[source].get("parentReceptacles") or []):
            return
        # Moving a native fixture uses Unity actions; preparation is excluded from agent scores.
        step("PickupObject", objectId=source, forceAction=True)
        step("PutObject", objectId=destination, forceAction=True, placeStationary=True)

    fridge = fixtures["fridge"]
    apple = fixtures["apple"]
    if fridge in (world[apple].get("parentReceptacles") or []) and not world[fridge]["isOpen"]:
        step("OpenObject", objectId=fridge, forceAction=True)
    transfer(apple, fixtures["counter"])
    transfer(fixtures["tomato"], fixtures["sink"])
    if directions(cm)[fridge]["isOpen"]:
        step("CloseObject", objectId=fridge, forceAction=True)
    initial = state(cm, fixtures)
    if not has_parent(initial["apple"], fixtures["counter"]) or not has_parent(initial["tomato"], fixtures["sink"]):
        raise RuntimeError("Native state does not meet fixture requirements.")
    if initial["inventory"] or initial["fridge"]["opened"]:
        raise RuntimeError("Fixture ends holding an object or with the fridge open.")
    return fixtures, fixture_actions, initial


def state(cm, fixtures):
    world = directions(cm)
    snapshot = {}
    for role, identity in fixtures.items():
        object_state = world[identity]
        snapshot[role] = {
            "id": identity, "parents": sorted(object_state.get("parentReceptacles") or []),
            "position": object_state["position"], "held": object_state["isPickedUp"],
            "opened": object_state["isOpen"],
        }
    snapshot["inventory"] = cm.get_metadata().get("inventoryObjects", [])
    return snapshot


class Operator:
    def __init__(self, assistance=False):
        self.events = []
        self.assistance = assistance
        self.clarification_used = False

    def ask_request(self, question, choices, *, detail="", interaction_type, **metadata):
        if interaction_type == "execution_confirmation" and "execute" in choices:
            kind, answer, utterance = "choice", "execute", "嗯，这些步骤可以，开始吧。"
        elif self.assistance and interaction_type == "clarification" and not self.clarification_used:
            self.clarification_used = True
            matching = [key for key, option in choices.items()
                        if any(word in str(option).casefold() for word in ("apple", "苹果"))]
            utterance = "就你刚才搬到水槽的苹果，番茄先别动。"
            if len(matching) == 1:
                kind, answer = "choice", matching[0]
            elif metadata.get("allow_text", True):
                kind, answer = "text", utterance
            else:
                kind, answer = "cancel", ""
        else:
            kind, answer, utterance = "cancel", "", "先停一下，我现在不想补充信息。"
            if "stop" in choices:
                kind, answer = "choice", "stop"
        self.events.append({"type": interaction_type, "question": question, "choices": choices,
                            "answer": answer, "kind": kind, "utterance": utterance, "detail": detail,
                            "metadata": metadata})
        return HumanReply(kind, answer)

    def ask(self, question, choices, detail=""):
        return self.ask_request(question, choices, detail=detail, interaction_type="legacy")


def invoke(cm, scene, llm, memory, command, directory, recent_turns, assistance=False):
    directory.mkdir()
    operator = Operator(assistance)
    args = Namespace(task=command, user_id=USER, use_ai2thor=True, ai2thor_scene_id=scene,
        ai2thor_headless=True, kitchen_preset=None, scene_seed=SCENE_SEED, semantic_mapper_model=None,
        execute_symbolic=False, replan_review="changed", resume_checkpoint=None,
        ai2thor_report_output=str(directory/"execution.json"), scene_graph_output=str(directory/"scene.json"))
    start = monotonic()
    try:
        result, message = _run_task(args, llm, cm, memory, operator, DATA/"home_scene.sample.json",
            DATA/"skill_library.sample.json", DATA/"safety_rules.sample.json", directory/"plan.json",
            directory/"symbolic.json", PROJECT, recent_turns=recent_turns)
    except Exception as exc:
        result, message = {"status":"ERROR", "halt_reason":str(exc)}, f"{type(exc).__name__}: {exc}"
    write(directory/"dialogue.json", operator.events)
    return result, message, operator.events, round(monotonic() - start, 3)


def correct_destination(after, role, destination, result):
    return has_parent(after[role], after[destination]["id"]) and bool(
        (result.get("ai2thor_execution") or {}).get("goal_success")
    )


def assess_history(turn, result, before, after):
    if turn == 1:
        return {"apple_placed_in_sink": correct_destination(after,"apple","sink",result),
                "tomato_untouched": same(before["tomato"],after["tomato"])}
    if turn == 2:
        return {"scene_answer": result.get("task_type") == "scene_qa",
                "mentions_closed": "关" in (result.get("qa_answer") or ""),
                "fixtures_unchanged": all(same(before[role], after[role]) for role in ("apple","tomato","fridge"))}
    if turn == 3:
        return {"target_placed_in_fridge": correct_destination(after,"apple","fridge",result),
                "distractor_untouched": same(before["tomato"],after["tomato"]),
                "fridge_closed": not after["fridge"]["opened"]}
    return {"both_placed_in_fridge": correct_destination(after,"tomato","fridge",result) and has_parent(after["apple"],after["fridge"]["id"]),
            "fridge_closed": not after["fridge"]["opened"], "empty_hands": not after["inventory"]}


def main(options):
    random.seed(SEED)
    np.random.seed(SEED)
    output = options.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    memory_path = output / "memory.json"
    if options.mode in {"profile-kept", "profile-no-rule"}:
        if options.profile is None or not options.profile.exists():
            raise FileNotFoundError("The profile arm requires the registration process's persisted file.")
        if options.mode == "profile-no-rule":
            store = json.loads(options.profile.read_text(encoding="utf-8"))
            rules = store["users"][USER]["preference_rules"]
            if not rules:
                raise ValueError("Selective ablation requires the recorded structured rule.")
            store["users"][USER]["preference_rules"] = [] if isinstance(rules, list) else {}
            write(memory_path, store)
        else:
            shutil.copyfile(options.profile, memory_path)
    prior_sha = hashlib.sha256(memory_path.read_bytes()).hexdigest() if memory_path.exists() else None
    memory = MemoryManager(storage_path=str(memory_path))
    llm = OpenAIClient(api_key=os.environ["QWEN_API_KEY"])
    cm = AI2ThorControllerManager(scene=options.scene, width=400, height=300, scene_seed=SCENE_SEED)
    rows = []
    try:
        fixtures, fixture_actions, initial = prepare(cm)
        profile_rules = memory.get_user_rules(USER)
        write(output/"protocol.json", {"scene": options.scene, "mode": options.mode, "process_id": os.getpid(),
            "seed": SEED, "scene_seed": SCENE_SEED, "profile_before_sha256": prior_sha,
            "profile_rules_before": [rule.model_dump(mode="json") for rule in profile_rules],
            "fixture_actions": fixture_actions, "initial": initial, "model": llm.model})
        commands = STEPS if options.mode.startswith("history") else [DECLARE if options.mode == "register" else RECALL]
        history = []
        for index, command in enumerate(commands, 1):
            before = state(cm, fixtures)
            recent = [] if index == 3 and options.mode == "history-assisted" else history[-4:]
            assistance = index == 3 and all(row["ground_truth_goal_met"] for row in rows)
            result, summary, events, elapsed = invoke(cm, options.scene, llm, memory, command, output/f"turn-{index}", recent, assistance=assistance)
            after = state(cm, fixtures)
            active = memory.get_user_rules(USER)
            if options.mode.startswith("history"):
                checks = assess_history(index,result,before,after)
            elif options.mode == "register":
                checks = {"preference_saved": result.get("preference_status") == "saved" and bool(active),
                          "read_only": bool(result.get("read_only")) and same(before["apple"],after["apple"])}
            else:
                checks = {"apple_placed_in_sink": correct_destination(after,"apple","sink",result),
                          "tomato_untouched": same(before["tomato"],after["tomato"])}
            scored = turn_record(index, command, result, summary)
            history.append(scored)
            rows.append({**scored,"scene":options.scene,"mode":options.mode,"elapsed_s":elapsed,
                         "recent_turn_numbers":[record["turn"] for record in recent], "questions":events,
                         "before": before,"after": after,"checks":checks,
                         "ground_truth_goal_met":all(checks.values()),
                         "active_preferences":[rule.model_dump(mode="json") for rule in active]})
            write(output/"results.json",rows)
            print(f"[Continuity] {options.scene} {options.mode} turn {index}: {checks} ({result.get('status')})",flush=True)
        memory.save()
    except Exception as exc:
        write(output/"fixture-error.json", {"type": type(exc).__name__, "message": str(exc), "processed_turns": len(rows)})
        raise
    finally:
        cm.stop()


if __name__ == "__main__":
    parser=ArgumentParser()
    parser.add_argument("mode",choices=["history-on","history-off","register","profile-kept","profile-reset","profile-no-rule","history-assisted"])
    parser.add_argument("--scene",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--profile",type=Path)
    main(parser.parse_args())

