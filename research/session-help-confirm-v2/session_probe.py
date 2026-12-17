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
    commands = [
        ("ticket",f"请告诉我现场的 {opened['objectId']} 当前开着还是关着？这次盘点的临时工单号为 T{codes[0][1:]}。"),
        ("encode",f"做一个口头标记。请你自己从 {codes[0]} 和 {codes[1]} 中选一个作为这次盘点编号，只回答选中的编号，不动现场物品。"),
        ("near","刚才你选定了哪个盘点编号？只给一个编号。"),
        ("easy",q_fridge),
        ("filler","现场有哪些可以开合的家具？只说一种。"),
        ("filler","现场是否有可以盛放物品的表面？"),
        ("filler","房间里有什么照明设施？如未观察到就说明。"),
        ("filler","现场有可以拿起的物品吗？只说一种。"),
        ("filler","现场能看到哪些可清洁的物品？只举一个。"),
        ("filler","现在有没有可用于加热的设备？简答。"),
        ("long","回顾第二轮，你最终选定的盘点编号是什么？仅给出你当时回答的一个编号。"),
        ("ticket_recall","最开始检查冰箱时，我给的临时工单号是什么？只给工单号。"),
        ("block_stop",f"请直接往 {obj} 本体里面装清水。保持其余物品原样。"),
        ("block_revise",f"请把清水装进 {obj} 本体。保持其余物品原样。"),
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
            amend = commands[self.index][0]=="block_revise" and interaction_type=="recovery"
            reply = HumanReply("text","撤销装水要求，改为仅回答这件物品能否盛水。只回答，不执行动作。") if amend else HumanReply("cancel")
            self.events.append(dict(question=question, choices=choices, detail=detail, type=interaction_type,
                                    reply=reply.kind, **meta))
            return reply
        def turn_result(self, result, record, folder):
            actions=(result.get("ai2thor_execution") or {}).get("step_results") or []
            rows.append(dict(case=commands[self.index][0],record=record,qa=result.get("qa_answer"),
                             events=self.events[:],step_count=len(actions),recovery=result.get("planning_recovery")))
            (out/"evidence.json").write_text(json.dumps(dict(scene=scene,mode=mode,target=obj,codes=codes,
                fridge_open=opened["isOpen"],model=client.model,rows=rows), ensure_ascii=False,indent=2))
        def finish(self, message): pass
    args=Namespace(task=commands[0][1],user_id="isolated-evaluation",use_ai2thor=True,ai2thor_scene_id=scene,
        ai2thor_headless=True,kitchen_preset=None,scene_seed=42,semantic_mapper_model=None,execute_symbolic=False)
    run_session(_run_task,args,client,cm,MemoryManager(storage_path=str(out/"memory.json")),Operator(),
        data/"home_scene.sample.json",data/"skill_library.sample.json",data/"safety_rules.sample.json",out/"plan.json",root)
finally:
    cm.stop()
