from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from hashlib import sha256
import json
import os
import random
import subprocess
import sys

ROOT=Path.cwd()
STUDY=Path(__file__).resolve().parent
FIXTURES=(("FloorPlan9",42),)
LEVELS=("pan","plate-auto","plate-assisted","dinner")
batch=[(scene,seed,level) for scene,seed in FIXTURES for level in LEVELS]
random.Random(20261202).shuffle(batch)
for folder in ("logs","runs"):
    (STUDY/folder).mkdir(exist_ok=True)
def persist(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding="utf-8")
def manifest():
    return {str(path.relative_to(ROOT)):sha256(path.read_bytes()).hexdigest()
        for path in sorted((ROOT/"homeplan_agent").rglob("*"))
        if path.is_file() and path.suffix in {".py",".json",".pddl",".md"} and "outputs" not in path.parts}

source=manifest()
persist(STUDY/"allocation.json",{"git_head":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
    "fixtures":[{"scene":scene,"seed":seed,"level":level} for scene,seed,level in batch],
    "agent_source_sha256":source,"runner_sha256":sha256((STUDY/"meal_live.py").read_bytes()).hexdigest()})

def launch(row):
    index,(scene,seed,level)=row
    name=f"{scene}-{seed}-{level}"
    start=datetime.now().astimezone()
    options=["timeout","-k","20","1050","xvfb-run","-a","--server-num",str(540+index),
             sys.executable,"-u",str(STUDY/"meal_live.py"),"--scene",scene,"--seed",str(seed),
             "--level",level,"--output",str(STUDY/"runs"/name)]
    env={**os.environ,"PYTHONPATH":str(ROOT),"PYTHONHASHSEED":"20261202","OMP_NUM_THREADS":"2",
         "MKL_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2"}
    with (STUDY/"logs"/f"{name}.log").open("w",encoding="utf-8") as stream:
        rc=subprocess.run(options,env=env,stdout=stream,stderr=subprocess.STDOUT).returncode
    end=datetime.now().astimezone()
    persist(STUDY/"logs"/f"{name}.json",{"case":name,"returncode":rc,"start":start.isoformat(),
        "end":end.isoformat(),"total_sec":(end-start).total_seconds()})
    print(name,rc,flush=True)

with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(launch,enumerate(batch)))
persist(STUDY/"complete.json",{"finished":len(batch),"source_unchanged":manifest()==source})
