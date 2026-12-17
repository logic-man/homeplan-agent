"""Archive only experiment inputs, outputs and simulator traces; omit user profiles."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from hashlib import sha256
import re

lab=Path(__file__).resolve().parent
project=Path.cwd()
files={p.name:p for p in lab.glob("*.py")}
for name in ("METHODS.md","RESULTS.md","protocol.json","transfer-protocol.json","scores.json"):
    files[name]=lab/name
for folder,suffixes in (("logs",{".log",".exit"}),("runs",{".json"})):
    for p in sorted((lab/folder).rglob("*")):
        if p.is_file() and p.suffix in suffixes and p.name not in {"profile.json","memory.json"}:
            files[p.relative_to(lab).as_posix()]=p
for dest,src in {
    "baseline/live_household_capabilities.py":project/"tests/live_household_capabilities.py",
    "baseline/environment.json":project/"research/pilot/environment.json",
    "baseline/consent-pilot.json":project/"research/pilot/summary.json",
}.items(): files[dest]=src
secret_values=[]
if (project/".env").is_file():
    for line in (project/".env").read_text().splitlines():
        k,_,v=line.partition("=")
        v=v.strip().strip('"').strip("'")
        if re.search("KEY|SECRET|TOKEN|PASSWORD",k,re.I) and len(v)>=12:
            secret_values.append(v.encode())
payload={}
for name,path in files.items():
    content=path.read_bytes()
    if any(v in content for v in secret_values) or re.search(rb"\bsk-[A-Za-z0-9_-]{20,}",content):
        raise ValueError(f"Credential-like data in {name}")
    payload[name]=content
with ZipFile(lab/"household-study-evidence.zip","x",ZIP_DEFLATED) as z:
    for name,content in sorted(payload.items()): z.writestr(name,content)
    z.writestr("MANIFEST.sha256","".join(f"{sha256(content).hexdigest()}  {name}\n" for name,content in sorted(payload.items())))
print(f"{len(payload)} files")


