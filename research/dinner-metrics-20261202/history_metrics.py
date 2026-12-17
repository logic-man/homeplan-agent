"""Rescore the four preassigned physical confirmation rooms from the preceding study."""
import json,csv
from pathlib import Path
from collections import defaultdict
s=Path(__file__).resolve().parent; old=s.parent/"session-help-confirm-v2"
rs=[]
for room,mode in json.loads((old/"assignment.json").read_text()):
    if mode not in ("continuous","mismatch","storage"):continue
    d=old/"runs"/f"{room}-{mode}";f=d/"results.json"
    rows={r["case"]:r for r in json.loads(f.read_text())} if f.exists() else {}
    for case in (["prepare","follow_up","incompatible","hazard"] if mode=="continuous" else [mode]):
        r=rows.get(case,{});f=d/case/"execution.json";t=json.loads(f.read_text()) if f.is_file() else {}
        audits=t.get("execution_attempts") or ([t["execution_audit"]] if t.get("execution_audit") else [])
        n=sum(a.get("expected_step_count",0) for a in audits)
        disp=[x for a in audits for x in a.get("steps",[]) if x.get("dispatched")]
        rs.append(dict(scene=room,case=case,trial_available=bool(r),ok=bool(r.get("passed")),
                       planned=n,dispatched=len(disp),successful=sum(x.get("step_success") is True for x in disp)))
with (s/"prior-physical.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
for k in sorted({x["case"] for x in rs}):
 v=[x for x in rs if x["case"]==k];print(k,*[sum(r[n] for r in v) for n in ("trial_available","ok","planned","dispatched","successful")])
