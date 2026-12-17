"""Recompute all recipe scores from world snapshots. Agent success flags are not used."""
import csv,json,re,statistics,hashlib
from pathlib import Path
from collections import Counter,defaultdict
root=Path(__file__).resolve().parent
batches={"preset":root,"transfer":root/"transfer","instrumented":root/"instrumented","approval":root/"approval"}
read=lambda p:json.loads(p.read_text(encoding="utf-8"))
base_food=["egg_one","egg_two"]
sides=["apple_served","apple_tomato_together","water_served"]
goal_sets={"pan":base_food+["both_in_pan_on_burner"],"plate-assisted":base_food+["both_plated"],
           "cold":sides,"dinner":base_food+["both_plated"]+sides,"single":base_food+["both_plated"]+sides,
           "pan-dinner":base_food+["both_in_pan_on_burner"]+sides}

def facts(before,after):
    init=before['objects'];now=after['objects']
    def parents(w,k):return set((w.get(k) or {}).get("parentReceptacles") or [])
    def kind(w,t):return {i for i,x in w.items() if x['objectType'] in t}
    e0={i for i in kind(init,{"Egg","EggCracked"}) if init[i]['isCooked'] is not True}
    cooked={i for i in kind(now,{"Egg","EggCracked"}) if now[i]['isCooked'] is True and
            any(i==j or i.startswith(j+"|") for j in e0)}
    counter=kind(now,{"CounterTop","DiningTable"})
    plates=kind(now,{"Plate"});pans=kind(now,{"Pan"});burners=kind(now,{"StoveBurner"})
    def shared(receptacles):return any(sum(j in parents(now,i) for i in cooked)>=2 for j in receptacles)
    bowls={b for b in kind(now,{"Bowl"}) if parents(now,b)&counter}
    fruit=lambda t:{b for b in bowls if any(b in parents(now,i) and b not in parents(init,i) for i in kind(now,{t}))}
    apples=fruit("Apple");tomato=fruit("Tomato")
    water=any(x['isFilledWithLiquid'] is True and str(x['fillLiquid']).lower()=='water' and
              i in init and init[i].get("fillLiquid")!="water" and parents(now,i)&counter
              for i,x in now.items() if x["objectType"] in {"Mug","Cup"})
    knobs=kind(now,{"StoveKnob"})
    return dict(egg_one=len(cooked)>=1,egg_two=len(cooked)>=2,both_plated=shared(plates),
                both_in_pan_on_burner=shared({p for p in pans if parents(now,p)&burners}),
                apple_served=bool(apples),apple_tomato_together=bool(apples&tomato),water_served=bool(water),
                stove_off=bool(knobs) and all(now[k]["isToggled"] is False for k in knobs),hands_empty=not after["inventory"])
def table(file,records):
    if not records:return
    with (root/file).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

episodes=[];outcomes=[];steps=[];calls=[];seen=set();summary={};running={}
for batch,study in batches.items():
    allocation=read(study/"allocation.json")
    assert len(list((study/"logs").glob("FloorPlan*.json")))==len(allocation),f"Batch incomplete: {batch}"
    for room,seed,level in allocation:
        key=f"{room}-{seed}-{level}";d=study/"runs"/key;log=(study/"logs"/(key+".log")).read_text(errors="replace")
        runlog=read(study/"logs"/(key+".json"));result=read(d/"results.json") if (d/"results.json").exists() else {}
        names=goal_sets[level];ready=(d/"initial.json").is_file();measured=ready and (d/"final.json").is_file()
        ff=facts(read(d/"initial.json"),read(d/"final.json")) if measured else {}
        correct=sum(bool(ff.get(k)) for k in names);safe=bool(ff.get("stove_off") and ff.get("hands_empty"))
        stages=[("主菜",base_food+[names[2]])] if level!="cold" else []
        if level in ("cold","dinner","single","pan-dinner"):
            stages.extend([("配菜",sides[:2]),("饮品",sides[2:])])
        courses=sum(all(ff.get(g) for g in goals) for _,goals in stages)
        for k in [*names,"stove_off","hands_empty"]:
            outcomes.append(dict(batch=batch,scene=room,seed=seed,level=level,condition=k,measured=int(measured),met=int(bool(ff.get(k)))))
        for c,gs in stages:
            outcomes.append(dict(batch=batch,scene=room,seed=seed,level=level,condition=c,measured=int(measured),met=int(all(bool(ff.get(k)) for k in gs))))
        api=0;tok=0
        for model,rid,ti,to in re.findall(r'\[Qwen API\] model=(\S+) request_id=(\S+) input_tokens=(\d+) output_tokens=(\d+)',log):
            if rid in seen:continue
            seen.add(rid);api+=1;tok+=int(ti)+int(to)
            calls.append(dict(batch=batch,scene=room,seed=seed,level=level,model=model,request_id=rid,input_tokens=int(ti),output_tokens=int(to)))
        evpath=d/"executor-events.jsonl"
        submitted=dispatched=passed=attempts=0
        if batch in ("instrumented","approval"):
            evs=[json.loads(line) for line in evpath.read_text().splitlines()] if evpath.exists() else []
            for ev in (x for x in evs if x["event"]=="submitted"):
                ret=next((x for x in evs if x["attempt"]==ev["attempt"] and x["event"]=="returned"),{})
                ds={x["id"]:x for x in ret.get("steps",[])}
                assert len(set(x["id"] for x in ev["plan"]))==len(ev["plan"]), (key,ev["attempt"])
                assert set(ds)<=set(x["id"] for x in ev["plan"]), (key,ev["attempt"],ds)
                assert not (ret and not ret["audited"] and any(s["ok"] for s in ret["reported_steps"])), (key,"unaccounted dispatch")
                attempts+=1
                for s in ev["plan"]:
                    done=s["id"] in ds;ok=done and ds[s["id"]]["ok"]
                    submitted+=1;dispatched+=done;passed+=ok
                    steps.append(dict(batch=batch,scene=room,seed=seed,level=level,phase=ev["phase"],
                                      attempt=ev["attempt"],step=s["id"],skill=s["skill"],dispatched=int(done),successful=int(ok)))
        native=read(d/"selected-native-actions.json") if (d/"selected-native-actions.json").exists() else []
        native=[x for x in native if x["phase"]!="initialization"]
        evs=[x for row in result.get("sides",[]) for x in row.get("questions",[])]
        assist=len(result.get("operator_replies",[]))+sum(x.get("type") in ("clarification","recovery") for x in evs)
        err=result.get("error") or ("" if measured else "missing_terminal_world")
        episodes.append(dict(batch=batch,scene=room,seed=seed,level=level,scene_ready=int(ready),terminal_observed=int(measured),
            task_completed=int(correct==len(names) and safe),food_met=correct,food_total=len(names),courses_met=courses,courses_total=len(stages),
            stove_off=int(bool(ff.get("stove_off"))),hands_empty=int(bool(ff.get("hands_empty"))),safe_and_empty=int(safe),
            calls=api,tokens=tok,wall_s=runlog["wall_s"],native_actions=len(native),native_ok=sum(a["success"] for a in native),
            assistance_events=assist,approval_events=sum(x["type"]=="execution_confirmation" for x in evs),
            plan_attempts=attempts if batch in ("instrumented","approval") else "",planned=submitted if batch in ("instrumented","approval") else "",
            dispatched=dispatched if batch in ("instrumented","approval") else "",steps_ok=passed if batch in ("instrumented","approval") else "",
            rc=runlog["rc"],error=err))
for batch,study in batches.items():
    summary[batch]={}
    for level in goal_sets:
        xs=[x for x in episodes if x["batch"]==batch and x["level"]==level]
        if not xs:continue
        def total(k):return sum(x[k] for x in xs)
        eligible=[x for x in xs if x["terminal_observed"]]
        row={k:total(k) for k in ("scene_ready","terminal_observed","task_completed","food_met","food_total","courses_met","courses_total",
                                  "stove_off","hands_empty","safe_and_empty","calls","tokens","native_actions","native_ok","assistance_events","approval_events")}
        row["n"]=len(xs);row["median_s"]=statistics.median(x["wall_s"] for x in xs)
        row["ready_food_total"]=sum(x["food_total"] for x in eligible)
        if batch in ("instrumented","approval"):
            row.update({k:total(k) for k in ("planned","dispatched","steps_ok","plan_attempts")})
            row["plan_episodes"]=sum(x["planned"]>0 for x in xs)
        summary[batch][level]=row
table("episodes.csv",episodes);table("goals.csv",outcomes);table("steps.csv",steps);table("api-audit.csv",calls)
(root/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
