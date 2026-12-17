from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import sys,os,subprocess,json,random
s=Path(__file__).resolve().parent
items=[(f"FloorPlan{r}",m) for r in (25,26,27,28) for m in ("full","old_fields")]
random.Random(128).shuffle(items);(s/"assignment.json").write_text(json.dumps(items))
def run(i,room,m):
    v=s/"variants"/m
    with (s/"logs"/f"{room}-{m}.log").open("w") as f:
        rc=subprocess.run(["timeout","300","xvfb-run","-a","--server-num",str(1800+i),sys.executable,"-u",s/"session_probe.py",room,m],
           cwd=v,env={**os.environ,"PYTHONPATH":str(v),"OPENBLAS_NUM_THREADS":"1"},stdout=f,stderr=subprocess.STDOUT).returncode
    print(room,m,rc,flush=True)
with ThreadPoolExecutor(max_workers=6) as pool:
    for f in as_completed([pool.submit(run,i,*p) for i,p in enumerate(items)]):f.result()
