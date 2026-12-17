"""Run in the HomePlan root with PYTHONPATH=. and the planning interpreter."""
import argparse
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from homeplan_agent.llm.openai_client import OpenAIClient
from homeplan_agent.runtime.human_dialogue import HumanReply
from homeplan_agent.runtime.plan_confirmation import confirm_plan, plan_fingerprint
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder
from homeplan_agent.runtime.session_context import TurnDialogue
from egg_scene import EggScene

NAMES = {"Bread":"面包","Tomato":"番茄","Lettuce":"生菜","Egg":"煎蛋"}
ORDER = "煎一个鸡蛋，做一份煎蛋番茄生菜三明治，叠好装盘。先让我看看做法。"
EDIT = "改一下，煎蛋和番茄保留，关好火，生菜不要切也不要移动，还是用刚才那只盘子。"


class Dialogue:
    def __init__(self, automatic, report):
        self.automatic = automatic
        self.report = report
        self.reviews = 0

    def say(self, role, message):
        print(f"{role}｜{message}", flush=True)
        self.report["dialogue"].append({"role":role,"text":message})

    def ask_request(self, question, choices, *, detail, **meta):
        self.reviews += 1
        self.say("助手", question)
        print(detail, flush=True)
        answer = ((EDIT if self.reviews == 1 else "执行") if self.automatic else
                  input("输入 执行 / 停止，或直接说修改意见：").strip())
        self.say("用户", answer)
        if answer in {"执行","确认","可以","同意"}:
            return HumanReply("choice","execute")
        if answer in {"停止","取消","退出",""}:
            return HumanReply("choice","stop")
        return HumanReply("text",answer)


def menu(api, requests):
    reply = api.chat_with_json([
        {"role":"system","content":"你是中文家庭机器人。根据用户原始要求与后续修改，解析最终三明治配方。每份固定现煎一个鸡蛋、关火、两片面包，可加番茄和/或生菜。鸡蛋属于固定热食层，fillings仅列蔬菜；若用户拒绝鸡蛋应请求更换任务。支持这一份热三明治、在同一只盘上依次叠层。不得代换、不加未点的馅料。有无法满足或不清楚的条件就ok=false并说明。目前处于执行前审阅，一切食材仍在原处。后来的意见覆盖较早的冲突要求。明确去掉且不许移动的配料是保护对象，从配方中排除，留在原处即可。只返回JSON：ok布尔，fillings为从底向上排列的Tomato/Lettuce英文数组，message为明确说明当前做法或需要澄清的一句中文。"},
        {"role":"user","content":json.dumps(requests, ensure_ascii=False)}])
    filling = reply.get("fillings")
    if reply.get("ok") is not True or not isinstance(filling,list) or not 1<=len(filling)<=2 or any(x not in ("Tomato","Lettuce") for x in filling) or len(set(filling))!=len(filling):
        return None, str(reply.get("message","请指定番茄或生菜。"))
    return filling,str(reply["message"])


def make_plan(scene, fillings):
    steps=[]
    def add(skill, kind, **extra):
        steps.append({"step_id":f"s{len(steps)+1}","skill":skill,
                      "args":{"object_id":scene.source[kind], **extra}})
    for kind in ["Bread",*fillings]:
        add("切片",kind)
    add("煎蛋并关火","Egg",target=scene.pan,heat_source=scene.knob)
    for kind,layer in [("Bread","底层"),("Egg","夹层"),*((x,"夹层") for x in fillings),("Bread","顶层")]:
        add("叠放切片",kind,target=scene.plate,layer=layer)
    return {"goal":"按确认配方将三明治叠放到指定盘子","steps":steps}


def run(args):
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    load_dotenv(".env")
    api=OpenAIClient(os.environ["QWEN_API_KEY"])
    scene=EggScene(out)
    report={"dialogue":[],"reviews":[],"steps":[],"mode":"scripted user" if args.showcase else "interactive",
            "model":api.model,"status":"incomplete"}
    io=Dialogue(args.showcase,report)
    try:
        scene.setup()
        graph=AI2ThorSceneGraphBuilder(scene.cm).build("FloorPlan1")
        request=ORDER if args.showcase else input("今天想做什么三明治？ ").strip()
        requests=[request]
        io.say("用户",request)
        transport=TurnDialogue(io)
        report["exchanges"]=transport.exchanges
        old=None
        while True:
            fillings,message=menu(api,requests)
            io.say("助手",message)
            if fillings is None:
                if args.showcase: raise RuntimeError(message)
                more=input("补充要求（回车停止）：").strip()
                if not more:
                    report["status"]="cancelled"
                    return
                requests.append(more)
                io.say("用户",more)
                continue
            plan=make_plan(scene,fillings)
            decision,detail=confirm_plan(transport,{"task_graph":plan,"user_command":requests[-1]},graph,
                                         is_replan=old is not None,previous_steps=old)
            report["reviews"].append({"plan":plan,"decision":decision,"receipt":detail})
            if decision=="stop":
                report["status"]="cancelled"
                return
            if decision=="execute":
                if detail!=plan_fingerprint(plan): raise RuntimeError("计划与批准不一致")
                break
            old=plan["steps"]
            requests.append(detail)
        if args.showcase and (fillings!=["Tomato"] or io.reviews!=2):
            raise ValueError("演示条件未成立，停止执行")
        protected={key:state for key,state in scene.untouched.items()
                   if key not in [scene.source[k] for k in fillings]}
        slices={}
        for step in plan["steps"]:
            a=step["args"]
            kind=next(t for t,identity in scene.source.items() if identity==a["object_id"])
            start=len(scene.events)
            if step["skill"]=="切片":
                slices[kind]=scene.slice(kind)
                selected=slices[kind]
            elif step["skill"]=="煎蛋并关火":
                selected=scene.fry()
                slices["Egg"]=[selected]
            else:
                if a["target"]!=scene.plate: raise ValueError("盘子绑定已变")
                index={"底层":1,"顶层":2,"夹层":0}[a["layer"]]
                selected=slices[kind][index]
                scene.stack(selected)
                scene.photo(a["layer"]+" · "+NAMES[kind])
            report["steps"].append({"step":step,"resolved":selected,"event_range":[start,len(scene.events)]})
        scene.settle()
        report["observations"]=scene.verify()
        w=scene.world()
        import math
        for key,(sliced,pos) in protected.items():
            if key not in w or w[key]["isSliced"]!=sliced or math.dist(list(pos.values()),[w[key]["position"][i] for i in pos])>.02:
                raise RuntimeError("受保护食材发生变化："+key)
        if scene.cm.get_metadata()["inventoryObjects"]: raise RuntimeError("装盘后手部未空")
        report["protected"]=list(protected)
        report["status"]="verified"
        io.say("助手","装盘完成。我核对了盘子、各层的位置和剩余食材。")
        while True:
            q="刚才那份里面放了什么？我让你去掉的食材动过吗？" if args.showcase else input("可追问现场（回车结束）：").strip()
            if not q: break
            io.say("用户",q)
            evidence={"当前自底向上":scene.verify(),"保护并核验未切未移动":list(protected),"对话":requests}
            ans=api.chat([{"role":"system","content":"根据现场读数和用户修订用中文简洁回答。对于未观测的信息说明未知。当前是只读问答。"},
                          {"role":"user","content":json.dumps([q,evidence],ensure_ascii=False)}])
            io.say("助手",ans)
            if args.showcase: break
    except Exception as exc:
        report["error"]=str(exc)
        raise
    finally:
        report.update(events=scene.events,frames=scene.frames,trace=getattr(scene,"trace",[]),map=getattr(scene,"map",{}))
        (out/"session.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
        scene.cm.stop()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--showcase",action="store_true",help="预设用户台词；模型和仿真实时运行")
    parser.add_argument("--out",required=True)
    run(parser.parse_args())

