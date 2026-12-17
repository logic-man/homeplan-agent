"""Frozen matched assignment; environment must supply QWEN_API_KEY."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess, os, sys, random, json, time
study=Path(__file__).resolve().parent
root=study.parents[1]
rooms=["FloorPlan"+str(i) for i in (3,5,7,8,11,13,14,16)]
variants=["full","before","no_help","no_history"]
entries=[(r,m) for r in rooms for m in (variants+["continuous","storage","mismatch"] if r in rooms[:4] else variants)]
random.Random(20261202).shuffle(entries)
(study/"assignment.json").write_text(json.dumps(entries))
def run(job):
    i,(room,mode)=job
    variant=study/"variants"/(mode if mode in variants else "full")
    files=study/"runs"/(room+"-"+mode)
    args=[str(study/"session_probe.py"),room,mode] if mode in variants else [
        str(root/"tests/live_household_capabilities.py"),"--scene",room,"--scenario",mode,"--output",str(files)]
    env={**os.environ,"PYTHONPATH":str(variant),"PYTHONHASHSEED":"42","OPENBLAS_NUM_THREADS":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1"}
    log=study/"logs"/(room+"-"+mode+".log")
    start=time.monotonic()
    with log.open("w") as out:
        rc=subprocess.run(["timeout","-k","10","600","xvfb-run","-a","--server-num",str(930+i),sys.executable,"-u",*args],
                          cwd=variant,env=env,stdout=out,stderr=subprocess.STDOUT).returncode
    print(room,mode,rc,round(time.monotonic()-start),flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:
    for future in as_completed([pool.submit(run,job) for job in enumerate(entries)]): future.result()
