from pathlib import Path
import hashlib,json,zipfile
from dotenv import dotenv_values
s=Path(__file__).resolve().parent
root=s.parents[1];previous=s.parent/"session-help-confirm-v2"
secret=dotenv_values(root/".env")["QWEN_API_KEY"].encode()
seen=set()
def add(p):
    if not p.is_file() or p.is_symlink():return
    rel=p.relative_to(root)
    if any(k in rel.parts for k in ("__pycache__","outputs",".env")) or str(rel) in seen:return
    data=p.read_bytes()
    assert secret not in data
    z.writestr(str(rel),data);seen.add(str(rel))
with zipfile.ZipFile(s/"dinner-evidence.zip","w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
    for d in (s,s/"transfer",s/"instrumented",s/"approval"):
        for f in d.iterdir():
            if f.suffix in (".json",".py",".md",".log",".csv",".png"):add(f)
        for f in (d/"logs").glob("*"):add(f)
        for f in (d/"runs").rglob("*"):
            if f.suffix in (".json",".jsonl",".txt") and "memory" not in f.name:add(f)
    for f in (s/"diagnostic").rglob("*"):
        if f.suffix in (".json",".log",".txt") and "memory" not in f.name:add(f)
    for f in (s/"source").rglob("*"):
        if f.suffix in (".py",".pddl",".md",".json",".yaml",".css",".js",".html"):add(f)
    add(previous/"assignment.json")
    for f in (previous/"runs").glob("*/results.json"):
        if f.parent.name.endswith(("-storage","-mismatch","-continuous")):
            add(f)
            for report in f.parent.glob("*/execution.json"):add(report)
with zipfile.ZipFile(s/"dinner-evidence.zip") as z:assert z.testzip() is None
print(len(seen),(s/"dinner-evidence.zip").stat().st_size)
