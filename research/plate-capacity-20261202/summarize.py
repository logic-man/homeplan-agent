from pathlib import Path
from collections import Counter
import json,csv,itertools
s=Path(__file__).resolve().parent
rows=[]
def summarize():
    for mode,d in (("normal",s),("fallback",s/"fallback")):
        items=json.loads((d/"allocation.json").read_text())
        for room,seed,order in items:
            r=json.loads((d/"runs"/f"{room}-{seed}-{order}/result.json").read_text());pp=r["placements"]
            puts=[e for e in r["events"] if e['action']=="PutObject"]
            rows.append(dict(mode=mode,room=room,seed=seed,order=order,ready=bool(r.get("ready")),
                first=bool(pp and pp[0]["placed"]),second_attempted=len(pp)==2 and pp[1]["put_attempts"]>0,
                final=bool(r.get("success")),put_calls=len(puts),force_used=any(e["kw"].get("forceAction") for e in puts),
                errors=" | ".join(sorted({e['error'] for e in puts if not e["ok"]})),setup_error=r.get("error","")))
    for mode in ("normal","fallback"):
        for group in ("same","split"):
            rs=[r for r in rows if r["mode"]==mode and ((r['order'][0]==r['order'][1])==(group=="same"))]
            print(mode,group,len(rs),sum(r['ready'] for r in rs),sum(r['first'] for r in rs),sum(r['final'] for r in rs))
        for room in ("FloorPlan1","FloorPlan4","FloorPlan9"):
            rs=[r for r in rows if r["mode"]==mode and r["room"]==room]
            print(room,[(r["seed"],r["order"],r["first"],r["final"]) for r in rs if r["first"]])
    with (s/"plate-trials.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
if __name__=="__main__":summarize()
