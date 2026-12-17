from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,sys,json,random,subprocess
s=Path(__file__).resolve().parent; root=s.parents[1]
items=[(f"FloorPlan{n}",m) for n in range(17,25) for m in ("full","no_help","proposal")]
random.Random(615).shuffle(items);(s/"assignment.json").write_text(json.dumps(items))
def job(i,room,mode):
    v=s/"variants"/("full" if mode=="proposal" else mode)
    out=s/"runs"/f"{room}-{mode}"
    args=[root/"research/session-help-release-v3/proposal.py",room,out] if mode=="proposal" else [s/"challenge.py",room,mode,out]
    with (s/"logs"/f"{room}-{mode}.log").open("w") as log:
        rc=subprocess.run(["timeout","-k","10","540","xvfb-run","-a","--server-num",str(1450+i),sys.executable,"-u",*args],
        cwd=v,env={**os.environ,"PYTHONPATH":str(v),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},
        stdout=log,stderr=subprocess.STDOUT).returncode
    print(room,mode,rc,flush=True)
with ThreadPoolExecutor(max_workers=7) as pool:
    for f in as_completed([pool.submit(job,i,*p) for i,p in enumerate(items)]):f.result()
