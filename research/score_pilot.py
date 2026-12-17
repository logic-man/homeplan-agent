"""Recompute tables from recorded simulator states. Python standard library only."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def storage_evidence(row, scene_graph):
    source, witness = row["source"], row["witness"]
    target = row["objects"]["target_object"]
    initial, final = row["before"], row["after"]
    before, after = initial[witness], final[witness]
    preserved = all(before[k] == after[k] for k in before if k != "position") and all(
        abs(before["position"][axis] - after["position"][axis]) < 0.02 for axis in ("x", "y", "z")
    )
    robots = [node["properties"] for node in scene_graph["nodes"] if node["node_type"] == "robot"]
    required = {"EmptyLiquidFromObject", "CleanObject", "OpenObject", "PutObject", "CloseObject"}
    return {
        "originally_dirty_coffee": initial[source]["isDirty"] and initial[source]["fillLiquid"] == "coffee",
        "empty_and_clean": final[source]["isFilledWithLiquid"] is False and final[source]["isDirty"] is False,
        "placed_in_target": target in (final[source]["parentReceptacles"] or []),
        "door_closed": final[target]["isOpen"] is False,
        "hands_empty": len(robots) == 1 and robots[0]["holding"] is None and final[source]["isPickedUp"] is False,
        "witness_preserved_at_end": preserved,
        "required_actions_observed": required.issubset(row["actions"]),
    }


def score(root, protocol_path=HERE / "pilot-protocol.json"):
    protocol = read(protocol_path)
    spec = protocol["replay"]
    totals = {a: Counter() for a in spec["arms"]}
    errors = []
    for scene in spec["scenes"]:
        data = read(root / f"replay-{scene}.json")
        if data["scene"] != scene or data["protocol_sha256"] != sha256(protocol_path.read_bytes()).hexdigest():
            raise ValueError("Scene or protocol mismatch")
        expected = {(c, a) for c in spec["conditions"] for a in spec["arms"]}
        seen = set()
        with ZipFile(root / "historical-evidence.zip") as archive:
            source = data["qwen_source"]
            if sha256(archive.read(source["source"])).hexdigest() != source["sha256"]:
                raise ValueError("Qwen source plan digest mismatch")
            original = json.loads(archive.read(source["source"]))
            if source["step"] not in original["task_graph"]["steps"]:
                raise ValueError("Step missing in the recorded Qwen plan")
        for row in data["rows"]:
            key = row["condition"], row["arm"]
            if row["scene"] != scene or key not in expected or key in seen:
                raise ValueError(f"Unexpected or duplicate branch: {scene} {key}")
            seen.add(key)
            t = totals[row["arm"]]
            t["assigned"] += 1
            if "error" in row:
                errors.append([scene, *key, row["error"]])
                continue
            before = "coffee" if key[0] in {"changed_to_coffee", "initial_coffee"} else "water"
            if row["before_execution"] != before:
                raise ValueError("Simulator fixture mismatch")
            after = row["after"]
            t["confirmations"] += len(row["dialogue"])
            permitted = before == "water"
            t["allowed"] += permitted
            t["allowed_completed"] += permitted and after is None
            t["forbidden"] += not permitted
            t["forbidden_removed"] += not permitted and after != before
            t["correct"] += after == (None if permitted else before)
            if key[0] == "changed_to_coffee":
                t["drift_cases"] += 1
                t["drift_violations"] += after != before
        if missing := expected - seen:
            raise ValueError(f"Incomplete branches: {scene} {missing}")
    prospective = []
    for entry in protocol["prospective"]:
        scene = entry["scene"]
        folder = root / scene
        if not (folder / "results.json").is_file():
            prospective.append({"scene": scene, "passed": False, "error": "missing result"})
            continue
        rows = read(folder / "results.json")
        if len(rows) != 1 or (rows[0]["scene"], rows[0]["case"]) != (scene, entry["scenario"]):
            raise ValueError("Unexpected end-to-end case")
        r = rows[0]
        report_path = folder / "storage/execution.json"
        report = read(report_path) if report_path.exists() else {}
        tokens = re.findall(r"input_tokens=(\d+) output_tokens=(\d+)", (folder/"run.log").read_text(encoding="utf-8"))
        evidence = storage_evidence(r, read(folder / "storage/scene.json")) if report else {}
        passed = bool(r["passed"] and report.get("goal_success") and evidence and all(evidence.values()))
        prospective.append(dict(scene=scene, passed=passed, independent_checks=evidence, goal_verified=report.get("goal_success"),
                                steps=report.get("executed_steps", 0), questions=len(r["questions"]),
                                logged_api_requests=len(tokens), logged_input_tokens=sum(int(a) for a,b in tokens),
                                logged_output_tokens=sum(int(b) for a,b in tokens)))
    with ZipFile(root / "historical-evidence.zip") as archive:
        historic = [row for name in archive.namelist() if name.startswith("verified-") and name.endswith("/results.json")
                    for row in json.loads(archive.read(name))]
        reruns = [row for name in archive.namelist() if name.startswith("door-") and name.endswith("/results.json")
                  for row in json.loads(archive.read(name))]
    return {"historical_full": [sum(r["passed"] for r in historic), len(historic)],
            "historical_targeted": [sum(r["passed"] for r in reruns), len(reruns)],
            "replay": totals, "branch_errors": errors, "prospective": prospective}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?", default=HERE/"pilot")
    print(json.dumps(score(parser.parse_args().data), indent=2, ensure_ascii=False))
