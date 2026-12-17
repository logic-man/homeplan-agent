from pathlib import Path
import difflib,hashlib,json,re,zipfile,os
from dotenv import dotenv_values
pub=Path(__file__).resolve().parent
root=pub.parents[1]
research=root/"research"
secret=dotenv_values(root/".env")["QWEN_API_KEY"].encode()
studies=[research/n for n in ("session-help-eval-v1","session-help-confirm-v2","session-help-release-v3",
        "session-help-transfer-v4","session-help-final-verification","session-help-reply-control")]
live=research/"memory-world-upgrade-20261202/src"
changed=["homeplan_agent/"+n for n in ("runtime/session_context.py","runtime/task_session.py","runtime/human_dialogue.py",
    "runtime/llm_orchestrator.py","llm_agents/router.py","llm_agents/scene_qa.py","prompts/router.md","schemas/llm_agent_outputs.py")]
changed+=["tests/test_session_evidence_and_help.py"]
for label,base,final in [("main",studies[0]/"variants/before",root),("studio",studies[1]/"variants/before",live)]:
    accum=[]
    for rel in changed:
        a,b=base/rel,final/rel
        old=a.read_text().splitlines(True) if a.exists() else []
        accum.extend(difflib.unified_diff(old,b.read_text().splitlines(True),fromfile="a/"+rel if a.exists() else "/dev/null",tofile="b/"+rel))
    (pub/(label+".patch")).write_text("".join(accum))
manifest={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for d in (root,live) for rel in changed if (f:=d/rel).is_file()}
(pub/"source-sha256.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
seen=set()
def include(p):
    arc=str(p.relative_to(root))
    if arc in seen or not p.is_file() or p.is_symlink():return
    if any(part in {"outputs","__pycache__",".git",".env",".pytest_cache","work"} for part in p.relative_to(root).parts):return
    content=p.read_bytes()
    assert secret not in content,"Credential in artifact candidate"
    z.writestr(arc,content);seen.add(arc)
def sources(path):
    for p in path.rglob("*"):
        if p.suffix in {".py",".md",".yaml",".json",".pddl",".js",".css",".html"}:include(p)
with zipfile.ZipFile(pub/"homeplan-evidence.zip","w",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for d in studies:
        for p in d.iterdir():
            if p.is_file() and p.suffix in {".py",".json",".log"}:include(p)
        for p in (d/"logs").glob("*.log"):include(p)
        for p in (d/"runs").rglob("*.json"):
            if p.name!="memory.json":include(p)
        if (d/"variants").exists():sources(d/"variants")
    for p in (studies[0]/"before").iterdir():include(p)
    include(studies[2]/"smoke-world/results.json")
    archive=research/"report-scale-20261202"
    for p in archive.glob("*.py"):include(p)
    include(archive/"allocation.json")
    for p in archive.glob("runs/*/results.json"):include(p)
    sources(live/"homeplan_agent")
    include(live/"pyproject.toml");include(live/"config.yaml")
    include(root/"tests/live_household_capabilities.py");include(root/"tests/test_session_evidence_and_help.py")
    for p in pub.iterdir():
        if p.suffix in {".py",".md",".json",".csv",".patch"}:include(p)
with zipfile.ZipFile(pub/"homeplan-evidence.zip") as z:
    assert z.testzip() is None
print(len(seen),(pub/"homeplan-evidence.zip").stat().st_size)
