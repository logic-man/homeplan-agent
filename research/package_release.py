"""Build a deterministic research archive from an explicit allowlist (stdlib only)."""
import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ("README.md", "pyproject.toml", "config.yaml", "config.rich-kitchen.yaml")
RESEARCH = ("README.md", "STUDY_DESIGN.md", "pilot-protocol.json", "qwen-plan-steps.json",
            "score_pilot.py", "replay_disposal.py", "package_release.py")
RESOURCE_PATTERNS = ("data/*.json", "data/*.yaml", "prompts/*.md", "pddl/*.pddl", "runtime/*.html",
                     "runtime/studio_assets/*.html", "runtime/studio_assets/*.css", "runtime/studio_assets/*.js")


def selected():
    files = {ROOT / name for name in PROJECT}
    app = ROOT / "homeplan_agent"
    files.update(p for p in app.rglob("*.py") if "outputs" not in p.relative_to(app).parts)
    for pattern in RESOURCE_PATTERNS:
        files.update(app.glob(pattern))
    files.update((ROOT / "tests").glob("*.py"))
    lab = ROOT / "research"
    files.update(lab / name for name in RESEARCH)
    pilot = lab / "pilot"
    files.update(pilot / name for name in ("environment.json", "summary.json", "historical-evidence.zip",
                                          "replay-FloorPlan1.json", "replay-FloorPlan2.json"))
    for scene in ("FloorPlan3", "FloorPlan4"):
        files.update(pilot / scene / name for name in ("results.json", "run.log", "storage/execution.json",
                                                       "storage/scene.json", "storage/plan.json"))
    return sorted(files)


def check(name, data, private_values):
    if name.endswith(".zip"):
        with ZipFile(BytesIO(data)) as nested:
            for member in nested.namelist():
                check(member, nested.read(member), private_values)
        return
    if re.search(rb"\bsk-[A-Za-z0-9_-]{20,}", data) or any(v in data for v in private_values):
        raise ValueError(f"Possible credential in {name}; inspect privately")


def put(archive, name, data):
    info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    archive.writestr(info, data, compress_type=ZIP_DEFLATED, compresslevel=9)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="New archive path; must not exist")
    target = cli.parse_args().output
    files = selected()
    private_values = []
    env = ROOT / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            key, _, value = line.partition("=")
            value = value.strip().strip("'").strip('"')
            if re.search(r"KEY|TOKEN|PASSWORD|SECRET", key, re.I) and len(value) >= 12:
                private_values.append(value.encode())
    payload = {}
    for path in files:
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise ValueError(f"Unexpected path {path.name}")
        name = path.relative_to(ROOT).as_posix()
        data = path.read_bytes()
        check(name, data, private_values)
        payload[name] = data
    manifest = "".join(f"{sha256(data).hexdigest()}  {name}\n" for name, data in payload.items())
    with ZipFile(target, "x") as archive:
        for name, data in payload.items():
            put(archive, name, data)
        put(archive, "MANIFEST.sha256", manifest.encode())
    print(f"{len(payload)} files, archive SHA-256 {sha256(target.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
