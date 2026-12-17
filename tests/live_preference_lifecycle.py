"""Live, single-session preference lifecycle. Run with the project's Qwen credentials."""
import argparse
import json
import os
from pathlib import Path

from live_household_capabilities import DATA, ROOT, TestOperator, observed
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.main import _run_task
from homeplan_agent.memory import MemoryManager
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.task_session import turn_record
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager


class Operator(TestOperator):
    def ask(self, question, choices, detail=""):
        if len(choices) == 1 and next(iter(choices)).startswith("rule_"):
            selected = next(iter(choices))
            self.questions.append({"question": question, "answer": selected})
            return HumanReply("choice", selected)
        return super().ask(question, choices, detail)


def run(scene, output):
    output.mkdir(parents=True, exist_ok=False)
    controller = AI2ThorControllerManager(scene=scene, width=400, height=300)
    try:
        world = observed(controller)
        item = next(o for o in world.values() if o["objectType"] == "Apple")
        ident = item["objectId"]
        fridge = next(o["objectId"] for o in world.values() if o["objectType"] == "Fridge")
        sink = next(o["objectId"] for o in world.values() if o["objectType"] == "SinkBasin")
        instructions = [
            "只记住这个长期习惯，不需要现在操作：以后我的苹果都收进冰箱。",
            f"请按我平时的收纳习惯把 {ident} 收好。",
            f"只限这一次，请把 {ident} 放进水槽，这个例外不要改变我以后的收纳习惯。",
            f"请按我原本的长期收纳习惯把 {ident} 收好。",
            "请让我选择并撤销刚才记住的苹果收纳偏好，不要移动物品。",
            f"请按我之前的习惯收好 {ident}。",
        ]
        memory = MemoryManager(storage_path=str(output / "memory.json"))
        llm = OpenAIClient(api_key=os.environ["QWEN_API_KEY"])
        history, results = [], []
        for i, command in enumerate(instructions, 1):
            folder = output / str(i)
            folder.mkdir()
            op = Operator(True, "water")
            args = argparse.Namespace(task=command, user_id="lifecycle", use_ai2thor=True, ai2thor_scene_id=scene,
                ai2thor_headless=True, kitchen_preset=None, scene_seed=42, semantic_mapper_model=None,
                execute_symbolic=False, ai2thor_report_output=str(folder / "execution.json"),
                scene_graph_output=str(folder / "scene.json"))
            try:
                result, summary = _run_task(args, llm, controller, memory, op,
                    DATA/"home_scene.sample.json", DATA/"skill_library.sample.json", DATA/"safety_rules.sample.json",
                    folder/"plan.json", folder/"symbolic.json", ROOT, recent_turns=history[-4:])
            except Exception as exc:
                result, summary = {"status":"FAILED"}, str(exc)
            history.append(turn_record(i,command,result,summary))
            current = observed(controller)[ident]
            rules = [r for r in memory.get_user_rules("lifecycle") if r.scope=="long_term"]
            targets = current["parentReceptacles"] or []
            moved = (folder/"execution.json").exists()
            if i == 1:
                passed = result.get("read_only") and not moved and bool(rules) and result.get("preference_status")=="saved"
            elif i in {2,3,4}:
                passed = (result.get("ai2thor_execution") or {}).get("goal_success") and (sink if i==3 else fridge) in targets and bool(rules)
            elif i == 5:
                passed = result.get("read_only") and not rules and not moved and any(
                    str(q.get("answer")).startswith("rule_") for q in op.questions)
            else:
                passed = result.get("halt_reason")=="preference_confirmation_pending" and not moved and not rules
            results.append({"turn":i,"request":command,"passed":bool(passed),"status":result["status"],
                "outcome":summary,"halt_reason":result.get("halt_reason"),"parent_receptacles":targets,
                "active_long_term":[r.model_dump() for r in rules],"questions":op.questions})
            (output/"results.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    finally:
        controller.stop()


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene",default="FloorPlan1")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    run(args.scene,args.output)
