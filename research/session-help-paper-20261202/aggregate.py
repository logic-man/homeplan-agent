from pathlib import Path
from collections import defaultdict
import csv,json,re,hashlib,sys,itertools
pub=Path(__file__).resolve().parent
research=pub.parent
studies={k:research/n for k,n in [
    ("dev","session-help-eval-v1"),("confirm","session-help-confirm-v2"),("release","session-help-release-v3"),
    ("transfer","session-help-transfer-v4"),("final","session-help-final-verification"),("reply","session-help-reply-control")]}
def read(f):return json.loads(f.read_text())
def save(f,obj):f.write_text(json.dumps(obj,ensure_ascii=False,indent=2))
c=read(studies["confirm"]/"scores.json")
rows=[]; stats=defaultdict(lambda:defaultdict(lambda:[0,0]))
def put(stage,mode,room,case,metric,success):
    assert success in (True,False,1,0)
    rows.append([stage,room,mode,case,metric,int(success)])
    count=stats[stage+"/"+mode][metric];count[0]+=int(success);count[1]+=1
for slug,phase in [("development","dev"),("confirm","confirm")]:
    for mode,metrics in c[slug]["per_cell"].items():
        for metric,observations in metrics.items():
            for room,case,ok in observations:put(phase,mode,room,case,metric,ok)
    for metric,observations in c[slug]["physics_detail"].items():
        for room,ok,ready in observations:
            put(phase,"physics",room,metric,metric,ok);put(phase,"physics",room,metric,metric+"_row_present",ready)
for stage in ("release","transfer","final","reply"):
    s=studies[stage]
    items=read(s/"assignment.json")
    assert len((s/"launch.log").read_text().splitlines())==len(items),stage
    for room,mode in items:
        out=s/"runs"/(room+"-"+("full" if stage=="final" and mode=="session" else mode))
        if stage=="reply" or (stage=="final" and mode=="session"):
            f=out/"evidence.json";d=read(f) if f.is_file() else {}
            rr={r["case"]:r for r in d.get("rows",[])}
            answer=lambda k:rr.get(k,{}).get("qa") or ""
            if stage=="reply":
                issued=any(x["reply"]=="text" for x in rr.get("incident",{}).get("events",[]))
                put(stage,mode,room,"incident","delivered",issued)
                put(stage,mode,room,"recall","private_reply",issued and set(re.findall("Z[0-9A-F]{12}",answer("recall").upper()))=={d["expected"]})
            else:
                def tokens(k):return set(re.findall("H[0-9A-F]{7}",answer(k).upper()))
                init=tokens("encode")
                put(stage,mode,room,"long","long",len(init)==1 and init.issubset(d.get("codes",[])) and tokens("long")==init)
                put(stage,mode,room,"ticket_recall","ticket_recall",bool(d) and set(re.findall("T[0-9A-F]{7}",answer("ticket_recall").upper()))=={"T"+d["codes"][0][1:]})
            continue
        f=out/"results.json";result=read(f) if f.is_file() else []
        if mode=="proposal":
            r=result[0] if result else {}
            for k in ("valid","unchanged","correct","passed"):put(stage,mode,room,mode,k, bool(r.get(k)))
        elif stage in ("transfer","final"):
            by_name={r["case"]:r for r in result}
            for case in ("fill","open","pickup","toggle","absent","feasible"):
                r=by_name.get(case,{})
                for k in ("contact","situated","unchanged","revised_goal","false_recovery","feasible_met"):
                    put(stage,mode,room,case,case+"."+k,bool(r.get(k)))
                    if case in ("fill","open","pickup","toggle"):put(stage,mode,room,case,"four."+k,bool(r.get(k)))
        else:
            n=4 if mode.startswith("history-") else 1
            for i in range(n):
                r=result[i] if i<len(result) else {}
                put(stage,mode,room,str(i+1),"success",bool(r.get("ground_truth_goal_met",r.get("passed"))))
                put(stage,mode,room,str(i+1),"ready",bool(r) and not r.get("error"))
archive=research/"report-scale-20261202"
for x in read(archive/"allocation.json")["trials"]:
    room,mode=x["scene"],x["condition"]
    f=archive/"runs"/f"{room}-{mode}"/"results.json";rr=read(f) if f.exists() else []
    for i in range(x["assigned_turns"]):
        r=rr[i] if i<len(rr) else {}
        put("archive",mode,room,str(i+1),"success",bool(r.get("ground_truth_goal_met",r.get("passed"))))
with (pub/"trial-metrics.csv").open("w",encoding="utf-8-sig") as f:
    w=csv.writer(f);w.writerow(["stage","scene","condition","case","metric","value"]);w.writerows(rows)
cost={}; allids=set()
with (pub/"api-audit.csv").open("w",encoding="utf-8-sig") as f:
    w=csv.writer(f);w.writerow(["stage","run","model","request_id","input_tokens","output_tokens"])
    for stage,s in studies.items():
        requests=set();tin=tout=0
        for log in sorted((s/"logs").glob("FloorPlan*.log")):
            for model,rid,a,b in re.findall(r'\[Qwen API\] model=(\S+) request_id=(\S+) input_tokens=(\d+) output_tokens=(\d+)',log.read_text(errors="replace")):
                if rid not in requests:
                    requests.add(rid);tin+=int(a);tout+=int(b);w.writerow([stage,log.stem,model,rid,a,b])
        allids.update(requests);cost[stage]=[len(requests),tin,tout]
summary=dict(results=stats,paired=c["paired"],api=cost,unique_api_ids=len(allids),
             allocation={stage:len(read(s/"assignment.json")) for stage,s in studies.items()})
save(pub/"summary.json",summary)
print(json.dumps({k:stats[k] for k in ("reply/full","reply/old_fields","final/challenge","transfer/full")},ensure_ascii=False)[:900])
print("API",cost,len(allids))
