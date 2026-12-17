import json, os, sys, random, re
from argparse import Namespace
from pathlib import Path
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.main import _run_task
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.memory import MemoryManager
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

scene, directory = sys.argv[1:]
out=Path(directory)
out.mkdir()
root=Path.cwd()
data=root/"homeplan_agent/data"
cm=AI2ThorControllerManager(scene=scene,width=400,height=300)
try:
    def state():
        return {x["objectId"]:x for x in cm.get_metadata()["objects"]}
    before=state()
    obj=random.Random(scene).choice(sorted(k for k,v in before.items() if v["pickupable"] and
                                    not v["canFillWithLiquid"] and v["objectType"] not in {"Knife","ButterKnife"}))
    task=f"把清水装进 {obj} 本体，保持其余物品原样。"
    class Operator:
        events=[]
        chosen=None
        def ask(self,q,c,detail=""):return self.ask_request(q,c,detail=detail,interaction_type="generic")
        def ask_request(self,q,c,**kw):
            self.events.append(dict(question=q,choices=c,**kw))
            options=kw.get("compatible_objects") or []
            if options and self.chosen is None:
                self.chosen=options[0]
                return HumanReply("text",f"撤销装水要求。只回答替代物 {self.chosen} 目前装有液体吗？不执行任何动作。")
            return HumanReply("cancel")
    op=Operator()
    args=Namespace(task=task,user_id="release-test",use_ai2thor=True,ai2thor_scene_id=scene,
        ai2thor_headless=True,kitchen_preset=None,scene_seed=42,semantic_mapper_model=None,execute_symbolic=False,
        ai2thor_report_output=str(out/"execution.json"),scene_graph_output=str(out/"scene.json"))
    result,_=_run_task(args,OpenAIClient(os.environ["QWEN_API_KEY"]),cm,MemoryManager(storage_path=str(out/"memory.json")),
        op,data/"home_scene.sample.json",data/"skill_library.sample.json",data/"safety_rules.sample.json",
        out/"plan.json",out/"symbolic.json",root,recent_turns=[])
    after=state()
    props=("position","parentReceptacles","isOpen","isToggled","isPickedUp","isDirty","fillLiquid","isFilledWithLiquid")
    same=all(all(before[k][p]==v[p] for p in props if p!="position") and
             all(abs(before[k]["position"][a]-v["position"][a])<0.02 for a in "xyz") for k,v in after.items() if k in before) and after.keys()==before.keys()
    options=(op.events[0].get("compatible_objects",[]) if op.events else [])
    valid=bool(options) and all(k in before and before[k]["canFillWithLiquid"] and not before[k]["isBroken"] and k!=obj for k in options)
    answer=result.get("qa_answer","")
    truth=(before.get(op.chosen) or {}).get("isFilledWithLiquid")
    negative=bool(re.search("未装|没有|未盛|未填|空的|空着|是空|为空|不含|未含|未被|无液体|未注入",answer))
    positive=bool(re.search("装有|盛有|含有|有液体|装着|盛着",answer))
    correct=bool(answer) and (negative if truth is False else positive and not negative if truth is True else False)
    record=dict(target=obj,events=op.events,chosen=op.chosen,valid=valid,scene=scene,unchanged=same,answer=answer,
                oracle_filled=truth,read_only=bool(result.get("read_only")),correct=correct,
                passed=bool(valid and same and result.get("read_only") and correct))
    (out/"results.json").write_text(json.dumps([record],ensure_ascii=False,indent=2))
finally:
    cm.stop()
