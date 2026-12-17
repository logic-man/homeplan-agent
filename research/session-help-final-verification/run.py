from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,sys,json,random,subprocess
s=Path(__file__).resolve().parent; root=s.parents[1]
live=root/"research/memory-world-upgrade-20261202/src"
items=[(f"FloorPlan{n}",m) for n in (25,26,27,28) for m in ("session","challenge")]
random.Random(725).shuffle(items);(s/"assignment.json").write_text(json.dumps(items))
def job(i,room,mode):
    # Copy session probe beside this manifest so run_session writes this release's data.
    args=[s/"session_probe.py",room,"full"] if mode=="session" else [root/"research/session-help-transfer-v4/challenge.py",room,"full",s/"runs"/(room+"-challenge")]
    with (s/"logs"/f"{room}-{mode}.log").open("w") as log:
        rc=subprocess.run(["timeout","-k","10","540","xvfb-run","-a","--server-num",str(1640+i),sys.executable,"-u",*args],
        cwd=live,env={**os.environ,"PYTHONPATH":str(live),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
        stdout=log,stderr=subprocess.STDOUT).returncode
    print(room,mode,rc,flush=True)
with ThreadPoolExecutor(max_workers=6) as pool:
    for f in as_completed([pool.submit(job,i,*p) for i,p in enumerate(items)]):f.result()
