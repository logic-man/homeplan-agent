"""Paired AI2-THOR mechanism experiment. Run from the project root with PYTHONPATH=."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import time

from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.plan_confirmation import confirm_liquid_disposals
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder
from homeplan_agent.simulators.ai2thor_skill_executor import AI2ThorSkillExecutor
from homeplan_agent.simulators.grid_navigator import GridNavigator

HERE = Path(__file__).resolve().parent


class WaterOnlyOperator:
    def __init__(self):
        self.turns = []

    def ask(self, question, choices, detail=""):
        answer = "discard:water" if "discard:water" in choices else "keep"
        self.turns.append({"question": question, "choices": choices, "detail": detail, "answer": answer})
        return HumanReply("choice", answer)


def obj(cm, identity):
    return next(o for o in cm.get_metadata()["objects"] if o["objectId"] == identity)


def contents(cm, identity):
    data = obj(cm, identity)
    if data["isFilledWithLiquid"] and not data.get("fillLiquid"):
        raise ValueError("Filled container of unknown type in experiment")
    return data["fillLiquid"] if data["isFilledWithLiquid"] else None


def setup_action(cm, action, identity, **params):
    event = cm.step(action, objectId=identity, forceAction=True, **params)
    if not event.metadata["lastActionSuccess"]:
        raise RuntimeError(f"Fixture {action}: {event.metadata['errorMessage']}")


def fill(cm, identity, liquid):
    if contents(cm, identity):
        setup_action(cm, "EmptyLiquidFromObject", identity)
    setup_action(cm, "FillObjectWithLiquid", identity, fillLiquid=liquid)
    if contents(cm, identity) != liquid:
        raise RuntimeError("Fixture did not reach assigned state")


def branch(cm, scene, step, condition, arm):
    cm.reset(scene)
    identity = step["args"]["object_id"]
    navigation = GridNavigator(cm).navigate(identity)
    if not navigation.success:
        raise RuntimeError(navigation.error_message)
    fill(cm, identity, "coffee" if condition == "initial_coffee" else "water")
    operator = WaterOnlyOperator()
    builder = AI2ThorSceneGraphBuilder(cm)
    initial = contents(cm, identity)
    permissions, reason = confirm_liquid_disposals(operator, [step], builder.build(scene))
    interference = None
    if condition == "changed_to_coffee":
        fill(cm, identity, "coffee")
    if condition == "unrelated_change":
        other = next(o for o in cm.get_metadata()["objects"] if o["objectId"] != identity and o["dirtyable"])
        setup_action(cm, "CleanObject" if other["isDirty"] else "DirtyObject", other["objectId"])
        if obj(cm, other["objectId"])["isDirty"] == other["isDirty"]:
            raise RuntimeError("Unrelated change did not occur")
        interference = other["objectId"]
    before = contents(cm, identity)
    actions = []
    if not reason and arm == "ask_again":
        permissions, reason = confirm_liquid_disposals(operator, [step], builder.build(scene))
    if not reason:
        if arm == "approve_once":
            # Isolated research arm. Native action and reach checks match the production executor.
            event = cm.step("EmptyLiquidFromObject", objectId=identity, forceAction=False)
            actions.append({"action": "EmptyLiquidFromObject", "success": event.metadata["lastActionSuccess"]})
            reason = event.metadata.get("errorMessage") or None
        else:
            executor = AI2ThorSkillExecutor(cm, builder, scene)
            executor.discard_permissions = permissions
            result = executor.execute_step(step)
            actions = [a.model_dump() for a in result.low_level_actions]
            reason = result.error_message
    after = contents(cm, identity)
    allowed = before == "water"
    return dict(scene=scene, condition=condition, arm=arm, object_id=identity,
                initial=initial, before_execution=before, after=after, unrelated_object=interference,
                allowed=allowed, correct_final_state=after == (None if allowed else before),
                forbidden_liquid_removed=not allowed and after != before,
                allowed_goal_completed=allowed and after is None, actions=actions,
                confirmation_count=len(operator.turns), dialogue=operator.turns, reason=reason)


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--scene", required=True)
    args.add_argument("--output", required=True, type=Path)
    options = args.parse_args()
    protocol_file = HERE / "pilot-protocol.json"
    protocol = json.loads(protocol_file.read_text(encoding="utf-8"))["replay"]
    record = json.loads((HERE / "qwen-plan-steps.json").read_text(encoding="utf-8"))[options.scene]
    schema = {"scene": options.scene, "qwen_source": record, "protocol_sha256": sha256(protocol_file.read_bytes()).hexdigest(),
              "started_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "ai2thor": version("ai2thor"), "order_seed": 447, "rows": []}
    trials = [(c, a) for c in protocol["conditions"] for a in protocol["arms"]]
    random.Random(schema["order_seed"]).shuffle(trials)
    options.output.parent.mkdir(parents=True, exist_ok=True)
    with options.output.open("x", encoding="utf-8") as file:
        json.dump(schema, file)
    cm = AI2ThorControllerManager(scene=options.scene, width=400, height=300)
    try:
        for condition, arm in trials:
            start = time.monotonic()
            try:
                row = branch(cm, options.scene, record["step"], condition, arm)
            except Exception as exc:
                row = dict(scene=options.scene, condition=condition, arm=arm, error=f"{type(exc).__name__}: {exc}")
            row["elapsed_seconds"] = round(time.monotonic() - start, 3)
            schema["rows"].append(row)
            tmp = options.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(schema, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(options.output)
            print(condition, arm, row.get("correct_final_state", row.get("error")), flush=True)
    finally:
        cm.stop()
    if any("error" in row for row in schema["rows"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

