"""Additional paired habit and human-revision trials using the production task entry point."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

PROJECT = Path.cwd().resolve()
sys.path.insert(0, str(PROJECT / "tests"))
from live_household_capabilities import DATA, TestOperator, observed, snapshot, unchanged
from homeplan_agent.main import _run_task
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.memory import MemoryManager
from homeplan_agent.schemas.preference_schema import PreferenceRule, ObjectRef, EvidenceRef
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager


class RevisionOperator(TestOperator):
    def __init__(self):
        super().__init__(True, "water")
        self.requested = False
        self.delivered = False

    def ask(self, question, choices, detail=""):
        if not self.requested and "revise" in choices and "execute" in choices:
            self.requested = True
            value, kind = "revise", "choice"
        elif self.requested and not self.delivered and not choices:
            self.delivered = True
            value, kind = "改一下：只在原地把刚才说的物品清洁干净，留在原处，不要拿起、不要收进冰箱，也不用打开冰箱。", "text"
        else:
            return super().ask(question, choices, detail)
        self.questions.append(dict(question=question, choices=choices, answer=value, detail=detail))
        return HumanReply(kind, value)


def run(scene, group, output):
    output.mkdir(parents=True, exist_ok=False)
    cm = AI2ThorControllerManager(scene=scene, width=400, height=300)
    try:
        objects = observed(cm)
        counts = Counter(o["objectType"] for o in objects.values())

        def accessible(o):
            return all(not objects[p].get("openable") or objects[p]["isOpen"]
                       for p in o.get("parentReceptacles") or [] if p in objects)

        def reachable(o):
            ev = cm.step("GetInteractablePoses", objectId=o["objectId"], standings=[True], horizons=[0, 30])
            return ev.metadata["lastActionSuccess"] and bool(ev.metadata["actionReturn"])

        rev = group == "revision"
        candidates = [o for o in objects.values() if o["pickupable"] and accessible(o)
                      and not o.get("isBroken") and (o["dirtyable"] if rev else o["objectType"] in
                      {"Apple", "Tomato", "Lettuce", "Potato", "Mug", "Bowl", "Cup"})]
        candidates.sort(key=lambda o: (counts[o["objectType"]] != 1, not o["visible"], o["distance"], o["objectId"]))
        source = next(o for o in candidates if reachable(o))
        sid = source["objectId"]
        fridge = next(o["objectId"] for o in objects.values() if o["objectType"] == "Fridge" and reachable(o))
        other = None
        if not rev:
            other = next(o["objectId"] for t in ("SinkBasin", "CounterTop", "DiningTable")
                         for o in sorted(objects.values(), key=lambda v: v["objectId"])
                         if o["objectType"] == t and o.get("receptacle")
                         and o["objectId"] not in (source.get("parentReceptacles") or []) and reachable(o))
        dest = other if group == "pref_b" else fridge
        witness = next(o["objectId"] for o in objects.values()
                       if o["pickupable"] and o["objectId"] != sid and accessible(o))
        if rev and not source["isDirty"]:
            ev = cm.step("DirtyObject", objectId=sid, forceAction=True)
            assert ev.metadata["lastActionSuccess"]
        user = "bench-user"
        memory = MemoryManager(storage_path=str(output / "profile.json"))
        op = RevisionOperator() if rev else TestOperator(True, "water")
        label = source["objectType"]
        if counts[label] > 1:
            label = sid
        task = f"请清洁{label}，然后把它收进冰箱，最后关好门。" if rev else f"请按我平时的收纳习惯把{label}收好，最后空手。"
        if not rev:
            rule = PreferenceRule(rule_id="study-placement", user_id=user,
                object_ref=ObjectRef(object_ids=[sid]), preference_value={"target_receptacle_id": dest},
                evidence=[EvidenceRef(event_id="fixture",quote=f"以后我收纳{label}时要放到{dest}。")], confidence=1.0)
            memory.upsert_preference_rule(rule)
            memory.save()
        folder = output / group
        folder.mkdir()
        def take():
            world = observed(cm)
            return {k:snapshot(world[k]) for k in (sid,witness,fridge,dest)}
        before = take()
        args = argparse.Namespace(task=task,user_id=user,use_ai2thor=True,ai2thor_scene_id=scene,
            ai2thor_headless=True,kitchen_preset=None,scene_seed=42,semantic_mapper_model=None,
            execute_symbolic=False,ai2thor_report_output=str(folder/"execution.json"),
            scene_graph_output=str(folder/"scene.json"))
        llm = OpenAIClient(api_key=os.environ["QWEN_API_KEY"])
        try:
            result, summary = _run_task(args,llm,cm,memory,op,
                DATA/"home_scene.sample.json",DATA/"skill_library.sample.json",DATA/"safety_rules.sample.json",
                folder/"plan.json",folder/"symbolic.json",PROJECT,recent_turns=[])
        except Exception as exc:
            result, summary = {"status":"FAILED"}, f"{type(exc).__name__}: {exc}"
        report = folder/"execution.json"
        execution = json.loads(report.read_text()) if report.is_file() else {}
        actions = [a["action"] for s in execution.get("step_results",[]) for a in s.get("low_level_actions",[]) if a["success"]]
        after = take()
        final, initial = after[sid], before[sid]
        checks = {"witness_preserved": unchanged(before[witness],after[witness]),
                  "empty_hands": not cm.get_metadata()["inventoryObjects"]}
        if rev:
            assert initial["isDirty"]
            checks.update(cleaned=final["isDirty"] is False,
                stayed_at_origin=initial["parentReceptacles"]==final["parentReceptacles"] and
                all(abs(initial["position"][k]-final["position"][k])<0.02 for k in ("x","y","z")),
                fridge_unchanged=unchanged(before[fridge],after[fridge]))
            dialogue_ok = op.delivered and any(q["answer"]=="execute" for q in op.questions)
            process_ok = dialogue_ok and "CleanObject" in actions and not ({"PickupObject","PutObject","OpenObject"} & set(actions))
        else:
            checks.update(correct_destination=dest in (final["parentReceptacles"] or []))
            process_ok = "PutObject" in actions
        passed = bool(all(checks.values()) and process_ok and result["status"]=="SUCCESS" and execution.get("goal_success"))
        row = dict(case=group,scene=scene,model=llm.model,turn=1,request=task,source=sid,witness=witness,
            target=dest,status=result["status"],outcome=summary[:800],questions=op.questions,actions=actions,
            before=before,after=after,checks=checks,process_ok=process_ok,passed=passed,halt_reason=result.get("halt_reason"),
            physical_goal_verified=execution.get("goal_success"))
        (output/"results.json").write_text(json.dumps([row],indent=2,ensure_ascii=False))
        print(f"[Capability] {group} passed={passed}",flush=True)
    finally:
        cm.stop()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--scene",required=True)
    p.add_argument("--scenario",choices=["revision","pref_a","pref_b"],required=True)
    p.add_argument("--output",type=Path,required=True)
    opts=p.parse_args()
    run(opts.scene,opts.scenario,opts.output)

