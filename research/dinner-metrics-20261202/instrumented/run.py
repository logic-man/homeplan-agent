from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import json, random, os, subprocess, sys, time, hashlib
s=Path(__file__).resolve().parent
src=s.parent/"source"
levels=["pan","plate-assisted","cold","dinner","single","pan-dinner"]
items=[(f"FloorPlan{n}",seed,level) for n in (1,4,9) for seed in (123,) for level in levels]
random.Random(1226).shuffle(items)
(s/"allocation.json").write_text(json.dumps(items))
(s/"hashes.json").write_text(json.dumps({str(p.relative_to(s.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [s/"meal_live.py",s/"run.py",*src.rglob("*.py"),*src.rglob("*.pddl"),*src.rglob("*.md"),*src.rglob("*.json")]},indent=2))
def run(i,scene,seed,level):
    name=f"{scene}-{seed}-{level}"
    start=time.monotonic()
    with (s/"logs"/(name+".log")).open("w") as f:
        rc=subprocess.run(["timeout","-k","15","600","xvfb-run","-a","--server-num",str(2380+i),sys.executable,"-u",s/"meal_live.py",
            "--scene",scene,"--seed",str(seed),"--level",level,"--output",s/"runs"/name],cwd=src,
            env={**os.environ,"PYTHONPATH":str(src),"PYTHONHASHSEED":"42","OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1"},
            stdout=f,stderr=subprocess.STDOUT).returncode
    row=dict(scene=scene,seed=seed,level=level,rc=rc,wall_s=round(time.monotonic()-start,2))
    (s/"logs"/(name+".json")).write_text(json.dumps(row))
    print(name,rc,row["wall_s"],flush=True)
with ThreadPoolExecutor(max_workers=5) as ex:
    for f in as_completed([ex.submit(run,i,*args) for i,args in enumerate(items)]):f.result()
