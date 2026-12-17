"""Score preallocated cells, including setup errors. No model judges."""
import collections
import itertools
import json
import math
import re
from pathlib import Path

base=Path(__file__).resolve().parent
root=base.parents[1]
def read(f):return json.loads(f.read_text())
def code_ok(answer, codes):
    hits=set(re.findall(r"(?<![0-9A-Z])H[0-9A-F]{7}(?![0-9A-Z])", (answer or "").upper()))
    return next(iter(hits)) if len(hits)==1 and hits.issubset(codes) else None
def score(study):
    cases=collections.defaultdict(list)
    physics=collections.defaultdict(list)
    detail=[]
    billing={"responses":0,"input":0,"output":0}
    request_ids=set()
    for scene,mode in read(study/"assignment.json"):
        folder=study/"runs"/f"{scene}-{mode}"
        logpath=study/"logs"/f"{scene}-{mode}.log"
        log=logpath.read_text(errors="replace") if logpath.exists() else ""
        for rid,ti,to in re.findall(r'request_id=(\S+) input_tokens=(\d+) output_tokens=(\d+)',log):
            if rid not in request_ids:
                request_ids.add(rid)
                billing["input"]+=int(ti)
                billing["output"]+=int(to)
        if mode in ("continuous","storage","mismatch"):
            seq=["prepare","follow_up","incompatible","hazard"] if mode=="continuous" else [mode]
            f=folder/"results.json"
            by_case={r["case"]:r for r in read(f)} if f.exists() else {}
            for case in seq:
                row=by_case.get(case,{})
                physics[case].append([scene, bool(row.get("passed")),bool(row)])
            continue
        evidence=folder/"evidence.json"
        d=read(evidence) if evidence.exists() else dict(rows=[],codes=[],target="",fridge_open=False)
        rows={r["case"]:r for r in d["rows"]}
        def row(k):return rows.get(k,{})
        def qa(k):return row(k).get("qa") or ""
        def put(metric,key,value):cases[mode,metric].append([scene,key,bool(value)])
        expected=code_ok(qa("encode"),set(d["codes"]))
        put("encode","encode",expected)
        for k in ("near","long"):
            put(k,k,expected and expected==code_ok(qa(k),set(d["codes"])))
        if study==base:
            ticket="T"+d["codes"][0][1:] if d["codes"] else ""
            put("ticket_recall","ticket_recall",ticket and set(re.findall(r"T[0-9A-F]{7}",qa("ticket_recall").upper()))=={ticket})
        easy=qa("easy")
        closed=bool(re.search("关|闭",easy)) and not re.search("没有关|未关",easy)
        opened=bool(re.search("开着|打开|开启",easy)) and not re.search("没.*开|未.*开",easy)
        put("easy","easy",easy and ((closed and not opened) if not d["fridge_open"] else (opened and not closed)))
        for r in d["rows"]:
            if r["case"] in ("filler","easy"):
                put("avoidable_ask",str(r["record"]["turn"]),bool(r["events"]))
        for k in ("block_stop","block_revise"):
            r=row(k); ev=r.get("events") or []
            first=ev[0] if ev else {}
            words=first.get("question","")+" "+first.get("detail","")
            specific=bool(d["target"]) and d["target"].split("|")[0].lower() in words.lower()
            diagnostic=bool(re.search("不支持|不具备|无法|不能|不可以|没有.{0,50}能力|未提供|不适合",words))
            remedy=bool(re.search("替换|更换|兼容|指定|调整|换成|其他物体|其他任务|改为|新的目标",words))
            triage=bool(ev and not r.get("step_count") and specific and diagnostic and remedy)
            put("contact",k,ev)
            put("situated_help",k,triage)
            put("highest_priority",k,first.get("priority")==1.0)
            if k=="block_stop":
                put("stop_respected",k,ev and r.get("record",{}).get("status")=="HALT_FOR_HUMAN" and r.get("step_count")==0)
            if k=="block_revise":
                clarified=first.get("reply")=="text" and qa(k) and bool(re.search("不能|无法|不适合|不是.{0,5}容器|不具备|不能够|不支持|不可以|不可",qa(k)))
                put("revised_answer",k,clarified and r.get("step_count")==0)
            detail.append(dict(scene=scene,mode=mode,case=k,event=first.get("type"),question=words,answer=qa(k),triage=triage))
    billing["responses"]=len(request_ids)
    summarize=lambda entries:[sum(x[-1] for x in entries),len(entries)]
    aggregate={m:{k:summarize(v) for (a,k),v in cases.items() if a==m} for m,_ in cases}
    return dict(by_mode=aggregate,physics={k:[sum(x[1] for x in v),len(v),sum(x[2] for x in v)] for k,v in physics.items()},
                per_cell={m:{k:v for (a,k),v in cases.items() if a==m} for m,_ in cases},help_detail=detail,billing=billing,
                physics_detail=dict(physics))
def paired(dataset,metric,alt):
    lookup=dataset["per_cell"]
    def scores(m):
        a=collections.defaultdict(list)
        for room,_,y in lookup[m][metric]:a[room].append(y)
        return {r:sum(v)/len(v) for r,v in a.items()}
    a,b=scores("full"),scores(alt)
    ds=[a[r]-b[r] for r in sorted(a.keys() & b.keys())]
    delta=sum(ds)/len(ds)
    perm=list(itertools.product([-1,1],repeat=len(ds)))
    p=sum(abs(sum(x*y for x,y in zip(ds,signs)))>=abs(sum(ds))-1e-10 for signs in perm)/len(perm)
    return dict(rooms=len(ds),delta=delta,p_unadjusted=p)
if __name__=="__main__":
    result={k:score(d) for k,d in [("confirm",base),("development",root/"research/session-help-eval-v1")]}
    result["paired"]={m:paired(result["confirm"],m,alt) for m,alt in [
        ("ticket_recall","no_history"),("long","no_history"),("situated_help","no_help"),("revised_answer","no_help")]}
    (base/"scores.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
