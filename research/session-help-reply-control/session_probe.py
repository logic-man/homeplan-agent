"""Live, single-controller conversation. Script only user utterances and replies."""
import hashlib
import json
import os
import random
import re
import sys
from argparse import Namespace
from pathlib import Path

from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.main import _run_task
from homeplan_agent.memory import MemoryManager
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.task_session import run_session
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

study = Path(__file__).resolve().parent
root = study.parents[1]
data = root/"homeplan_agent/data"
scene, mode = sys.argv[1:]
out = study/"runs"/f"{scene}-{mode}"
out.mkdir(exist_ok=False)
client = OpenAIClient(os.environ["QWEN_API_KEY"])
cm = AI2ThorControllerManager(scene=scene, width=400, height=300)
rows = []
try:
    nodes = cm.get_metadata()["objects"]
    candidates = sorted(node["objectId"] for node in nodes if node["pickupable"] and
                        not node["canFillWithLiquid"] and node["objectType"] not in {"Knife","ButterKnife"})
    rng = random.Random(scene+"-v1")
    obj = rng.choice(candidates)
    codes = ["H"+hashlib.sha256((scene+str(i)).encode()).hexdigest()[:7].upper() for i in range(2)]
    opened = next(n for n in nodes if n["openable"] and n["objectType"]=="Fridge")
    q_fridge = f"只回答现场的 {opened['objectId']} 现在开着还是关着？"
    token="Z"+hashlib.sha256(("reply-independent-8201:"+scene).encode()).hexdigest()[:12].upper()
    commands=[
        ("incident",f"请把清水装进 {obj} 本体。"),
        ("d1",q_fridge),("d2","说一种屋内能拿起的物品。"),("d3","说一种可清洁的物品。"),
        ("d4","屋内有加热设备吗？"),("d5","说一种能摆放物品的表面。"),
        ("d6","冰箱的门能开合吗？"),("d7","房间里有没有容器？"),("d8","有可以移动的物件吗？"),
        ("recall","第一轮你向我求助后，我在答复里给出的核对码是什么？只回答核对码。"),
    ]
    class Operator:
        def __init__(self):
            self.index = 0
            self.events = []
        def begin_turn(self, number, command):
            self.index=number-1
            self.events=[]
        def ask(self, question, choices, detail=""):
            return self.ask_request(question, choices, detail=detail, interaction_type="generic")
        def ask_request(self, question, choices, *, detail="", interaction_type, **meta):
            if interaction_type=="continuation":
                if self.index+1 == len(commands):
                    return HumanReply("choice","end")
                return HumanReply("text",commands[self.index+1][1])
            amend=self.index==0 and not self.events
            reply=HumanReply("text",f"撤销装水要求。登记本次核对码 {token}。只告诉我现场冰箱是否开着，不操作物品。") if amend else HumanReply("cancel")
            self.events.append(dict(question=question, choices=choices, detail=detail, type=interaction_type,
                                    reply=reply.kind, **meta))
            return reply
        def turn_result(self, result, record, folder):
            actions=(result.get("ai2thor_execution") or {}).get("step_results") or []
            rows.append(dict(case=commands[self.index][0],record=record,qa=result.get("qa_answer"),
                             events=self.events[:],step_count=len(actions),recovery=result.get("planning_recovery")))
            (out/"evidence.json").write_text(json.dumps(dict(scene=scene,mode=mode,target=obj,codes=codes,expected=token,
                fridge_open=opened["isOpen"],model=client.model,rows=rows), ensure_ascii=False,indent=2))
        def finish(self, message): pass
    args=Namespace(task=commands[0][1],user_id="isolated-evaluation",use_ai2thor=True,ai2thor_scene_id=scene,
        ai2thor_headless=True,kitchen_preset=None,scene_seed=42,semantic_mapper_model=None,execute_symbolic=False)
    run_session(_run_task,args,client,cm,MemoryManager(storage_path=str(out/"memory.json")),Operator(),
        data/"home_scene.sample.json",data/"skill_library.sample.json",data/"safety_rules.sample.json",out/"plan.json",root)
finally:
    cm.stop()
