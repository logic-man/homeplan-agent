from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,subprocess,sys,json,random
s=Path(__file__).resolve().parent
cases=[(f"FloorPlan{n}",seed,c) for n in (1,4,9) for seed in (42,77) for c in ("AA","AB","BB","BA")]
random.Random(23).shuffle(cases)
(s/"allocation.json").write_text(json.dumps(cases));(s/"runs").mkdir();(s/"logs").mkdir()
def run(i,room,seed,c):
    key=f"{room}-{seed}-{c}"
    with (s/"logs"/f"{key}.log").open("w") as f:
        p=subprocess.run(["timeout","150","xvfb-run","-a","--server-num",str(2940+i),sys.executable,"-u",s/"probe.py",room,str(seed),c,s/"runs"/key],
          env={**os.environ,"PYTHONPATH":str(s.parents[1]/"dinner-metrics-20261202/source"),"OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1"},stdout=f,stderr=subprocess.STDOUT)
    print(key,p.returncode,flush=True)
with ThreadPoolExecutor(max_workers=5) as pool:
    for f in as_completed([pool.submit(run,i,*c) for i,c in enumerate(cases)]):f.result()
