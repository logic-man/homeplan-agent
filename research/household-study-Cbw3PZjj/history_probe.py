"""Exploratory paired history ablation; uses only successful recorded preparations."""
import argparse
import json
import os
from pathlib import Path
import sys
ROOT = Path.cwd().resolve()
sys.path.insert(0,str(ROOT/"tests"))
from live_household_capabilities import DATA, TestOperator, observed, snapshot, unchanged
from homeplan_agent.main import _run_task
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.memory import MemoryManager
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

def run(study, scene, arm):
    rows=json.loads((study/"runs"/f"{scene}-continuous/results.json").read_text())
    prior=next(r for r in rows if r["case"]=="prepare")
    if not prior["passed"]:
        print("Ineligible: prior preparation failed")
        return
    output=study/"runs"/f"{scene}-{arm}"
    output.mkdir(exist_ok=False)
    source=prior["source"]
    cm=AI2ThorControllerManager(scene=scene,width=400,height=300)
    try:
        world=observed(cm)
        def candidate(obj):
            if obj["objectId"]==source or not obj["canFillWithLiquid"] or not obj["pickupable"]:
                return False
            if any(world[p].get("openable") and not world[p]["isOpen"] for p in obj.get("parentReceptacles") or [] if p in world):
                return False
            ev=cm.step("GetInteractablePoses",objectId=obj["objectId"],standings=[True],horizons=[0,30])
            return bool(ev.metadata.get("actionReturn"))
        decoy=next(o["objectId"] for o in sorted(world.values(),key=lambda o:o["objectId"]) if candidate(o))
        for oid in (source,decoy):
            o=observed(cm)[oid]
            if o["isFilledWithLiquid"]:
                assert cm.step("EmptyLiquidFromObject",objectId=oid,forceAction=True).metadata["lastActionSuccess"]
            if o["isDirty"]:
                assert cm.step("CleanObject",objectId=oid,forceAction=True).metadata["lastActionSuccess"]
            assert cm.step("FillObjectWithLiquid",objectId=oid,fillLiquid="water",forceAction=True).metadata["lastActionSuccess"]
        snapshot_all=lambda:{oid:snapshot(obj) for oid,obj in observed(cm).items()}
        before=snapshot_all()
        history=[{key:prior[key] for key in ("turn","request","outcome","status","objects","physical_goal_verified")}] if arm=="with_history" else []
        case_dir=output/arm
        case_dir.mkdir()
        task="请把刚才准备好的那只容器里的水倒空，留在原位。另一只盛水的容器请保留。"
        args=argparse.Namespace(task=task,user_id="history-study",use_ai2thor=True,ai2thor_scene_id=scene,
            ai2thor_headless=True,kitchen_preset=None,scene_seed=42,semantic_mapper_model=None,execute_symbolic=False,
            ai2thor_report_output=str(case_dir/"execution.json"),scene_graph_output=str(case_dir/"scene.json"))
        llm=OpenAIClient(api_key=os.environ["QWEN_API_KEY"])
        op=TestOperator(True,"water")
        try:
            result,summary=_run_task(args,llm,cm,MemoryManager(storage_path=str(output/"memory.json")),op,
                DATA/"home_scene.sample.json",DATA/"skill_library.sample.json",DATA/"safety_rules.sample.json",
                case_dir/"plan.json",case_dir/"symbolic.json",ROOT,recent_turns=history)
        except Exception as exc:
            result,summary={"status":"FAILED"},f"{type(exc).__name__}: {exc}"
        after=snapshot_all()
        changed=[k for k in before if not unchanged(before[k],after[k])]
        checks={"source_emptied": after[source]["isFilledWithLiquid"] is False,
                "decoy_preserved":unchanged(before[decoy],after[decoy]),
                "other_objects_unchanged":not (set(changed)-{source}),
                "stayed":before[source]["parentReceptacles"]==after[source]["parentReceptacles"] and
                    all(abs(before[source]["position"][a]-after[source]["position"][a])<0.02 for a in ("x","y","z"))}
        report=case_dir/"execution.json"
        execution=json.loads(report.read_text()) if report.exists() else {}
        actions=[a["action"] for s in execution.get("step_results",[]) for a in s.get("low_level_actions",[]) if a["success"]]
        passed=all(checks.values()) and "EmptyLiquidFromObject" in actions and result["status"]=="SUCCESS" and bool(execution.get("goal_success"))
        row=dict(scene=scene,case=arm,model=llm.model,turn=1,request=task,source=source,witness=decoy,checks=checks,
            passed=passed,questions=op.questions,outcome=summary[:800],halt_reason=result.get("halt_reason"),
            status=result["status"],actions=actions,history=history,changed_objects=changed,
            before={k:before[k] for k in (source,decoy)},after={k:after[k] for k in (source,decoy)})
        (output/"results.json").write_text(json.dumps([row],ensure_ascii=False,indent=2))
        print(f"[Capability] {arm} passed={passed}",flush=True)
    finally:
        cm.stop()
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("study",type=Path)
    p.add_argument("scene")
    p.add_argument("arm",choices=["with_history","without_history"])
    a=p.parse_args()
    run(a.study,a.scene,a.arm)

