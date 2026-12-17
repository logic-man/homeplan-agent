"""Run the frozen multi-room HomePlan evaluation with bounded concurrency."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
import hashlib
import json
import os
import random
import subprocess
import sys

SCENES = (1, 2, 4, 6, 9, 10, 12, 15)
SEED = 20261202
DEPENDS = {"profile-kept", "profile-no-rule"}
KINDS = ("history-on", "history-off", "register", "profile-kept", "profile-no-rule",
         "approve", "revise", "reject", "checkpoint", "continuous", "mismatch")
MAP = {"history-on":4, "history-off":4, "continuous":4}
ROOT = Path.cwd()
STUDY = Path(__file__).resolve().parent
LOG = STUDY / "logs"
RUNS = STUDY / "runs"


def persist(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def command(scene, kind, output):
    base = ["--scene", scene, "--output", str(output)]
    if kind in ("history-on", "history-off", "register", *sorted(DEPENDS)):
        args = [str(STUDY/"continuity_live_selective.py"), kind, *base]
        if kind in DEPENDS:
            args += ["--profile", str(RUNS/f"{scene}-register"/"memory.json")]
        return args
    if kind in ("approve", "revise", "reject", "checkpoint"):
        exercise = "checkpoint" if kind == "checkpoint" else "interaction"
        return [str(STUDY/"benchmark-probe.py"), exercise, "--policy", "pause" if kind == "checkpoint" else kind, *base]
    return ["tests/live_household_capabilities.py", "--scenario", kind, *base]


def auth_ready(scene):
    folder = RUNS/f"{scene}-register"
    result = folder/"results.json"
    if not result.is_file() or not (folder/"memory.json").is_file():
        return False
    rows = json.loads(result.read_text(encoding="utf-8"))
    return bool(rows) and rows[0]["ground_truth_goal_met"]


def session(item):
    scene, kind, index = item
    name = f"{scene}-{kind}"
    start = datetime.now().astimezone()
    current = LOG/f"{name}.log"
    outcome = {"id":name,"scene":scene,"condition":kind,"assigned_turns":MAP.get(kind,1),
               "started":start.isoformat(),"phase":"executed","exit_code":None}
    if kind in DEPENDS and not auth_ready(scene):
        outcome["phase"]="dependency_blocked"
        current.write_text("Registration did not yield a validated persistent rule. Re-entry not scored as success.\n",encoding="utf-8")
    else:
        args = ["timeout", "-k", "20", "660", "xvfb-run", "-a", "--server-num", str(350+index),
                sys.executable, "-u", str(STUDY/"seeded.py"), *command(scene,kind,RUNS/name)]
        env = {**os.environ,"PYTHONPATH":str(ROOT),"PYTHONHASHSEED":str(SEED),
               "OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","MKL_NUM_THREADS":"2"}
        with current.open("w", encoding="utf-8") as stream:
            result=subprocess.run(args, env=env, stdout=stream, stderr=subprocess.STDOUT)
        outcome["exit_code"]=result.returncode
    end=datetime.now().astimezone()
    outcome["ended"]=end.isoformat()
    outcome["elapsed_sec"]=(end-start).total_seconds()
    persist(LOG/f"{name}.json",outcome)
    return outcome


def manifest():
    records=[]
    for p in sorted((ROOT/"homeplan_agent").rglob("*")):
        if p.is_file() and p.suffix in {".py",".pddl",".json",".md"} and "outputs" not in p.parts:
            records.append((str(p.relative_to(ROOT)),hashlib.sha256(p.read_bytes()).hexdigest()))
    return records


def main():
    parser=ArgumentParser()
    parser.add_argument("--jobs",type=int,default=9)
    cfg=parser.parse_args()
    LOG.mkdir(exist_ok=True)
    RUNS.mkdir(exist_ok=True)
    items=[(f"FloorPlan{room}",kind,index) for index,(room,kind) in enumerate(
        (r,k) for r in SCENES for k in KINDS)]
    random.Random(SEED).shuffle(items)
    revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    origin=manifest()
    program_order=sorted(items,key=lambda item:(item[1]!="register",item[1] in DEPENDS))
    persist(STUDY/"allocation.json",{"git_head":revision,"seed":SEED,"parallel_jobs":cfg.jobs,
           "trials":[{"scene":s,"condition":k,"index":i,"assigned_turns":MAP.get(k,1)} for s,k,i in program_order],
           "source_files":origin,
           "study_files": {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(STUDY.iterdir()) if p.is_file() and p.suffix==".py"}})
    count=0
    with ThreadPoolExecutor(max_workers=cfg.jobs) as pool:
        pending={pool.submit(session,item):item for item in program_order if item[1] not in DEPENDS}
        while pending:
            future=next(as_completed(pending))
            item=pending.pop(future)
            value=future.result()
            count+=1
            print(f"{count}/{len(items)} {value['id']} {value['phase']} rc={value['exit_code']}",flush=True)
            if item[1]=="register":
                for follow in items:
                    if follow[0]==item[0] and follow[1] in DEPENDS:
                        pending[pool.submit(session,follow)]=follow
    persist(STUDY/"complete.json",{"finished":count,"source_unchanged":manifest()==origin,
                                    "archive_timestamp":datetime.now().astimezone().isoformat()})
    assert count==len(items)
    assert manifest()==origin, "Source changed during the experiment."


if __name__=="__main__":
    main()
