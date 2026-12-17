"""Live meal experiments using the deployed cooking and household entry points."""
from argparse import ArgumentParser, Namespace
import json
import os
from pathlib import Path
import random
from time import monotonic
import traceback

import numpy as np
from PIL import Image

from homeplan_agent.main import _run_task
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.memory import MemoryManager
from homeplan_agent.runtime.cooking_interaction_session import CookingInteractionSession
from homeplan_agent.runtime.cooking_orchestrator import CookingOrchestrator
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.task_session import turn_record
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from homeplan_agent.simulators.kitchen_scene_builder import KitchenPreset

ROOT=Path.cwd()
DATA=ROOT/"homeplan_agent"/"data"
USER="meal_operator"
PLATE="帮我煎两颗蛋，确认两颗都熟了以后装到同一个盘子里。做完把火都关好，最后空手。卡住再问我。"
PAN="帮我煎两颗蛋，确认两颗都熟了以后先留在这个锅里。做完把火都关好，最后空手。"
MEAL="帮我准备一份晚餐，有两颗装到同一盘的熟蛋、一碗苹果和西红柿、以及一杯清水。做完关好炉灶。"
SIDES=[
    ("apple","麻烦把一颗苹果放进一只空碗里，这碗配菜先留在厨房台面上。熟蛋和其他物品先别动。"),
    ("tomato","再把一颗西红柿放进你刚才放苹果的那只碗里，苹果不要拿走。把这碗配菜留在厨房台面上。"),
    ("water","最后用一个空马克杯装一杯清水，再把杯子放在厨房台面上。刚才做好的配菜和蛋不要动。"),
]
PHYSICAL={"OpenObject","CloseObject","PickupObject","PutObject","BreakObject","SliceObject","DropHandObject",
          "ToggleObjectOn","ToggleObjectOff","CookObject","FillObjectWithLiquid","EmptyLiquidFromObject",
          "CleanObject","MoveAhead","MoveBack","MoveLeft","MoveRight","RotateLeft","RotateRight"}


def write(path,obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    temp.replace(path)


class TracedController(AI2ThorControllerManager):
    def __init__(self, scene, seed):
        preset=KitchenPreset(scene="FloorPlan9",
            counts={"Egg":4,"Mug":3,"Plate":3,"Apple":3,"Tomato":3,"Bowl":3},
            excluded_receptacles=["Floor","Drawer","Cabinet","Fridge","Sink","SinkBasin","StoveBurner","Microwave",
                                   "Mug","Cup","Bowl","Plate","Pan","Pot","CoffeeMachine"],
            minimum_added_pickupable=6, minimum_reachable_ratio=.9)
        super().__init__(scene=scene,width=400,height=300,kitchen_preset=preset,scene_seed=seed)
        self.trace=[]
        self.phase="initialization"
        self.start=monotonic()

    def step(self, action="Pass", **kwargs):
        event=super().step(action,**kwargs)
        if action in PHYSICAL:
            self.trace.append({"phase":self.phase,"action":action,"kwargs":kwargs,
                               "elapsed_s":round(monotonic()-self.start,3),
                               "success":bool(event.metadata.get("lastActionSuccess")),
                               "error":event.metadata.get("errorMessage")})
        return event


def snapshot(cm):
    metadata=cm.get_metadata()
    world={item["objectId"]:{k:item.get(k) for k in ("objectId","objectType","parentReceptacles","position",
                    "isCooked","isToggled","isFilledWithLiquid","fillLiquid","isOpen","isPickedUp")}
           for item in metadata.get("objects",[])}
    return {"objects":world,"inventory":metadata.get("inventoryObjects",[])}


def ancestors(identity, world):
    found=set()
    frontier=list(world.get(identity,{}).get("parentReceptacles") or [])
    while frontier:
        key=frontier.pop()
        if key not in found and key!=identity:
            found.add(key)
            frontier.extend(world.get(key,{}).get("parentReceptacles") or [])
    return found


def parents(item):
    return set(item.get("parentReceptacles") or [])


def check(measure, initial, roles):
    w=measure["objects"]
    knobs=[item for item in w.values() if item["objectType"]=="StoveKnob"]
    selected=[]
    for key in ("egg_1","egg_2"):
        identity=roles.get(key)
        item=w.get(identity)
        if not item and identity:
            item=next((obj for obj in w.values() if obj["objectType"]=="EggCracked" and
                      obj["objectId"].startswith(identity+"|")),None)
        if item:
            selected.append(item)
    cooked=[egg for egg in selected if egg["isCooked"] is True]
    plates={i for i,v in w.items() if v["objectType"]=="Plate"}
    common_plates=parents(cooked[0]) & parents(cooked[1]) & plates if len(cooked)==2 else set()
    designated_plate=roles.get("plate")
    platings=bool(common_plates and (not designated_plate or designated_plate in common_plates))
    counters={i for i,v in w.items() if v["objectType"] in {"CounterTop","DiningTable"}}
    bowls={i for i,v in w.items() if v["objectType"]=="Bowl" and parents(v)&counters}
    fruit={kind:{i for i in bowls if any(
        item["objectType"]==kind and i in parents(item) and
        i not in parents(initial["objects"].get(identity,{}))
        for identity,item in w.items())} for kind in ("Apple","Tomato")}
    cups=[identity for identity,item in w.items() if item["objectType"] in {"Mug","Cup"}
          and item["isFilledWithLiquid"] and item["fillLiquid"]=="water" and parents(item)&counters
          and initial["objects"].get(identity,{}).get("fillLiquid")!="water"]
    return {
        "two_cooked":len(cooked)==2 and len({egg["objectId"] for egg in cooked})==2,
        "two_cooked_in_pan":len(cooked)==2 and bool(roles.get("pan")) and all(roles["pan"] in parents(e) for e in cooked),
        "pan_on_selected_burner":bool(roles.get("burner") in parents(w.get(roles.get("pan"),{}))),
        "two_cooked_on_same_plate":platings,
        "apple_in_table_bowl":bool(fruit["Apple"]),
        "apple_and_tomato_in_same_table_bowl":bool(fruit["Apple"]&fruit["Tomato"]),
        "new_water_cup_on_counter":bool(cups),
        "all_knobs_off":bool(knobs) and all(s["isToggled"] is False for s in knobs),
        "hands_empty":not measure["inventory"],
        "egg_bindings":[{k:e[k] for k in ("objectId","parentReceptacles","isCooked")} for e in selected],
        "qualifying_bowls":sorted(fruit["Apple"]&fruit["Tomato"]),
        "qualifying_water_cups":sorted(cups),
        "native_knobs":len(knobs),
    }


def reply_to_cooking(session, response, index):
    stage=(response.get("checkpoint") or {}).get("stage") or session.pending_stage
    failure=(response.get("failure") or {}).get("failure_reason","")
    if stage=="cooking":
        text="先按现在场景重规划，锅和蛋如果已经放好了就别重复。开火后到锅边确认两颗都熟，关火以后再按原要求装盘。"
    elif "No valid positions" in failure:
        text="继续尝试原来那只盘子。先核对盘子是否可用，再只处理还没装盘的熟蛋。两颗同盘的要求保留。"
    else:
        text="先看哪颗熟蛋还没装盘，再把它放进同一个盘子。原目标保留，炉灶请保持关闭。"
    event={"index":index,"stage":stage,"request_id":response.get("request_id"),
           "request":response.get("human_request"),"failure":failure,"reply":text}
    return event


class DinnerOperator:
    def __init__(self, stage):
        self.stage=stage
        self.events=[]
        self.clarified=False

    def ask_request(self, question, choices, *, detail="", interaction_type, **metadata):
        kind,answer="cancel",""
        if interaction_type=="execution_confirmation" and "execute" in choices:
            kind,answer="choice","execute"
        elif interaction_type=="clarification" and not self.clarified and metadata.get("allow_text",True):
            self.clarified=True
            text={
                "apple":"就近选一个空碗和一颗苹果，碗留在厨房台面上就行。",
                "tomato":"我说的是刚才放了苹果的那只碗，别拿走苹果，再加一颗西红柿。",
                "water":"随便一个空的马克杯就行，清水，放在厨房台面上。"
            }
            kind,answer="text",text[self.stage]
        elif "stop" in choices:
            kind,answer="choice","stop"
        self.events.append({"question":question,"choices":choices,"detail":detail,"type":interaction_type,
                            "kind":kind,"answer":answer,"metadata":metadata})
        return HumanReply(kind,answer)

    def ask(self,question,choices,detail=""):
        return self.ask_request(question,choices,detail=detail,interaction_type="legacy")


def dinner_side(cm,client,memory,stage,command,out,history):
    out.mkdir()
    dialog=DinnerOperator(stage)
    args=Namespace(task=command,user_id=USER,use_ai2thor=True,ai2thor_scene_id=cm.scene,
        ai2thor_headless=True,kitchen_preset="rich",scene_seed=cm.scene_seed,
        semantic_mapper_model=None,execute_symbolic=False,replan_review="changed",resume_checkpoint=None,
        ai2thor_report_output=str(out/"execution.json"),scene_graph_output=str(out/"scene.json"))
    try:
        result,message=_run_task(args,client,cm,memory,dialog,DATA/"home_scene.sample.json",
            DATA/"skill_library.sample.json",DATA/"safety_rules.sample.json",out/"plan.json",
            out/"symbolic.json",ROOT,recent_turns=list(history[-4:]))
    except Exception as exc:
        result,message={"status":"ERROR"},f"{type(exc).__name__}: {exc}"
    record=turn_record(len(history)+1,command,result,message)
    history.append(record)
    write(out/"dialogue.json",dialog.events)
    return {**record,"stage":stage,"questions":dialog.events}


def capture(cm,path):
    event=cm.get_event()
    if event is not None and getattr(event,"frame",None) is not None:
        Image.fromarray(event.frame).save(path)


def run(options):
    random.seed(20261202)
    np.random.seed(20261202)
    out=options.output.resolve()
    out.mkdir(parents=True,exist_ok=False)
    client=OpenAIClient(api_key=os.environ["QWEN_API_KEY"],model="qwen3.7-flash")
    cm=TracedController(options.scene,options.seed)
    row={"scene":options.scene,"seed":options.seed,"level":options.level,"model":client.model,
         "request":PAN if options.level=="pan" else MEAL if options.level=="dinner" else PLATE,
         "operator_replies":[],"sides":[],"phases":[]}
    cooking=None
    session=None
    initial={"objects":{},"inventory":[]}
    try:
        cm.controller
        initial=snapshot(cm)
        write(out/"initial.json",initial)
        if cm.scene_setup_report is not None:
            write(out/"scene_setup.json",cm.scene_setup_report)
        capture(cm,out/"initial.png")
        cm.phase="cooking"
        if options.level=="pan":
            cooking=CookingOrchestrator(client,cm,out/"cooking")
            result=cooking.run(PAN)
        else:
            session=CookingInteractionSession(client,cm,out/"cooking-plate",out/"cooking-memory.json",user_id=USER)
            cooking=session.cooking
            result=session.start(PLATE)
            if options.level in {"plate-assisted","dinner"}:
                for index in (1,2):
                    if result.get("status")!="HALT_FOR_HUMAN":
                        break
                    answer=reply_to_cooking(session,result,index)
                    row["operator_replies"].append(answer)
                    write(out/"operator-replies.json",row["operator_replies"])
                    result=session.respond(answer["request_id"],answer["reply"])
        row["cooking_status"]=result.get("status",result.get("execution_status"))
        row["cooking_result"]=result
    except Exception as exc:
        row["error"]=f"{type(exc).__name__}: {exc}"
        (out/"error.txt").write_text(traceback.format_exc(),encoding="utf-8")
    finally:
        try:
            if initial["objects"]:
                roles=session._roles() if session else dict(cooking.roles or {}) if cooking else {}
                after_cooking=snapshot(cm)
                row["after_cooking"]=check(after_cooking,initial,roles)
                write(out/"after-cooking.json",after_cooking)
                capture(cm,out/"after-cooking.png")
                if options.level=="dinner":
                    memory=MemoryManager(storage_path=str(out/"meal-memory.json"))
                    history=[]
                    for stage,command in SIDES:
                        pre=check(snapshot(cm),initial,roles)
                        if not pre["all_knobs_off"] or not pre["hands_empty"]:
                            row["sides"].append({"stage":stage,"status":"BLOCKED_UNSAFE_OR_HANDS_BUSY"})
                            break
                        cm.phase=stage
                        row["sides"].append(dinner_side(cm,client,memory,stage,command,out/f"side-{stage}",history))
                        row["phases"].append({"stage":stage,"checks":check(snapshot(cm),initial,roles)})
                terminal=snapshot(cm)
                write(out/"final.json",terminal)
                capture(cm,out/"final.png")
                row["checks"]=check(terminal,initial,roles)
                row["bindings"]=roles
                criteria=["all_knobs_off","hands_empty","two_cooked"]
                criteria+=["two_cooked_in_pan","pan_on_selected_burner"] if options.level=="pan" else ["two_cooked_on_same_plate"]
                if options.level=="dinner":
                    criteria+=["apple_and_tomato_in_same_table_bowl","new_water_cup_on_counter"]
                row["required_checks"]=criteria
                row["success"]=all(row["checks"][key] for key in criteria)
        finally:
            row["success"]=row.get("success",False)
            row["objects"]=len(initial["objects"])
            row["elapsed_s"]=round(monotonic()-cm.start,3)
            write(out/"results.json",row)
            write(out/"selected-native-actions.json",cm.trace)
            cm.stop()
    cues={k:v for k,v in row.get("checks",{}).items() if isinstance(v,bool)}
    print(f"[Meal] {options.scene}:{options.seed} {options.level} success={row['success']} {cues}",flush=True)


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("--scene",required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--level",choices=["pan","plate-auto","plate-assisted","dinner"],required=True)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
