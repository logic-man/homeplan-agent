import subprocess, os, sys, json, random
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
s=Path(__file__).resolve().parent
root=s.parents[1]
live=root/"research/memory-world-upgrade-20261202/src"
old=root/"research/report-scale-20261202"
items=[(f"FloorPlan{r}",k) for r in (1,2,4,6) for k in ("proposal","history-on","history-off","approve","revise","reject","checkpoint")]
random.Random(23).shuffle(items)
(s/"assignment.json").write_text(json.dumps(items))
def job(pair):
    i,(room,k)=pair
    out=s/"runs"/(room+"-"+k)
    if k=="proposal":
        args=[s/"proposal.py",room,out]
    elif k.startswith("history"):
        args=[old/"continuity_live_selective.py",k,"--scene",room,"--output",out]
    else:
        args=[old/"benchmark-probe.py","checkpoint" if k=="checkpoint" else "interaction","--policy",
              "pause" if k=="checkpoint" else k,"--scene",room,"--output",out]
    with (s/"logs"/(room+"-"+k+".log")).open("w") as log:
        rc=subprocess.run(["timeout","-k","15","540","xvfb-run","-a","--server-num",str(1090+i),
            sys.executable,"-u",*args],cwd=live,env={**os.environ,"PYTHONPATH":str(live),
            "HOMEPLAN_EVAL_DOTENV":str(root/".env"),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},stdout=log,stderr=subprocess.STDOUT).returncode
    print(room,k,rc,flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:
    for f in as_completed([pool.submit(job,p) for p in enumerate(items)]):f.result()
