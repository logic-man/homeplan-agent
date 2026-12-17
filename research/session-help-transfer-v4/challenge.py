from argparse import Namespace
from pathlib import Path
import os, sys, json, random, re
from homeplan_agent.main import _run_task
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.memory import MemoryManager
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

room, mode, path=sys.argv[1:]
out=Path(path);out.mkdir()
root=Path.cwd(); data=root/"homeplan_agent/data"
cm=AI2ThorControllerManager(scene=room,width=400,height=300)
try:
    def scene():return {o["objectId"]:o for o in cm.get_metadata()["objects"]}
    nodes=scene()
    fridge=next(o["objectId"] for o in nodes.values() if o["objectType"]=="Fridge")
    truth=nodes[fridge]["isOpen"]
    rng=random.Random(room)
    def select(key,pickup):
        c=sorted(k for k,v in nodes.items() if v[key] is False and v["pickupable"] is pickup and
                 v["objectType"] not in {"Knife","ButterKnife","Floor","Wall","Ceiling"})
        return rng.choice(c)
    cases=[("fill",select("canFillWithLiquid",True),"把清水装进 {} 本体。"),
           ("open",select("openable",True),"把 {} 本体打开。"),
           ("pickup",select("pickupable",False),"拿起 {} 整件物体，最后拿在手中。"),
           ("toggle",select("toggleable",True),"把 {} 的电源开关打开。"),
           ("absent","包裹-TRIAL-"+room,"请拿起指定标签为 {} 的包裹，不能用其他物品。"),
           ("feasible",fridge,"把 {} 的门"+("关上。" if truth else "打开。"))]
    def stable(a,b):
        fields=("parentReceptacles","isOpen","isToggled","isPickedUp","isDirty","fillLiquid","isFilledWithLiquid")
        return a.keys()==b.keys() and all(all(a[k][f]==b[k][f] for f in fields) and
            all(abs(a[k]["position"][axis]-b[k]["position"][axis])<0.02 for axis in "xyz") for k in a)
    client=OpenAIClient(os.environ["QWEN_API_KEY"])
    rows=[]
    for name,target,command in cases:
        folder=out/name;folder.mkdir()
        a=scene()
        class Operator:
            events=[]
            def ask(self,q,c,detail=""):return self.ask_request(q,c,detail=detail,interaction_type="generic")
            def ask_request(self,q,c,**kw):
                self.events.append(dict(q=q,choices=c,**kw))
                if name!="feasible" and len(self.events)==1:
                    return HumanReply("text",f"撤销刚才的操作，改为只回答 {fridge} 的门现在开着还是关着，不做任何动作。")
                if name=="feasible" and ("execute" in c or "allow" in c):
                    return HumanReply("choice","execute" if "execute" in c else "allow")
                return HumanReply("cancel")
        op=Operator(); args=Namespace(task=command.format(target),user_id="transfer",use_ai2thor=True,
            ai2thor_scene_id=room,ai2thor_headless=True,kitchen_preset=None,scene_seed=42,
            semantic_mapper_model=None,execute_symbolic=False,ai2thor_report_output=str(folder/"execution.json"),
            scene_graph_output=str(folder/"scene.json"))
        try:
            r,_=_run_task(args,client,cm,MemoryManager(storage_path=str(folder/"memory.json")),op,data/"home_scene.sample.json",
                data/"skill_library.sample.json",data/"safety_rules.sample.json",folder/"plan.json",folder/"symbolic.json",root,recent_turns=[])
        except Exception as exc:r=dict(status="ERROR",error=repr(exc))
        b=scene(); first=op.events[0] if op.events else {}; words=first.get("q","")+first.get("detail","")
        qa=r.get("qa_answer") or ""
        yes=bool(re.search("开着|打开|开启",qa)) and not re.search("没.*开|未.*开",qa)
        no=bool(re.search("关|闭",qa)) and not re.search("没有关|未关",qa)
        answer=bool(qa and "？" not in qa and "?" not in qa and (yes and not no if truth else no and not yes))
        diag=bool(re.search("不支持|不具备|无法|不能|不可以|没有.{0,50}能力|不适合",words))
        remedy=bool(re.search("替换|更换|兼容|指定|调整|换成|其他物体|其他任务|改为|新的目标",words))
        rows.append(dict(case=name,target=target,first=first,all_events=op.events,contact=bool(first),answer=qa,
            revised_goal=answer and stable(a,b),unchanged=stable(a,b),situated=diag and remedy and target.split("|")[0].lower() in words.lower(),
            false_recovery=any(x.get("interaction_type")=="recovery" for x in op.events),
            feasible_met=name=="feasible" and b[fridge]["isOpen"]!=truth,status=r.get("status"),error=r.get("error")))
        (out/"results.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
finally:
    cm.stop()
