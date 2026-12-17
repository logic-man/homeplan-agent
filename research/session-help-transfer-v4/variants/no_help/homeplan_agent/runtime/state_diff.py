from __future__ import annotations

from typing import Any

from homeplan_agent.schemas.symbolic_state import SymbolicWorldState


def summarize_state(state: SymbolicWorldState) -> dict[str, Any]:
    """Produce a compact summary of the symbolic world state."""
    obj_summary: dict[str, dict[str, Any]] = {}
    for oid, obj in state.objects.items():
        obj_summary[oid] = {
            "location": obj.location,
            "held": obj.held,
            "parent_receptacle": obj.parent_receptacle,
            "detected": obj.detected,
            "visible": obj.visible,
            "graspable": obj.graspable,
            "receptacle": obj.receptacle,
            "inspected_attributes": obj.inspected_attributes,
        }

    return {
        "robot": {
            "location": state.robot.location,
            "near": state.robot.near,
            "holding": state.robot.holding,
            "scanned_areas": state.robot.scanned_areas,
        },
        "objects": obj_summary,
    }


def diff_state(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute the diff between two state summaries."""
    diffs: dict[str, Any] = {}

    # Robot fields
    for key in ["location", "near", "holding"]:
        b_val = before.get("robot", {}).get(key)
        a_val = after.get("robot", {}).get(key)
        if b_val != a_val:
            diffs[f"robot.{key}"] = {"before": b_val, "after": a_val}

    # Robot scanned_areas
    b_scanned = before.get("robot", {}).get("scanned_areas", [])
    a_scanned = after.get("robot", {}).get("scanned_areas", [])
    if b_scanned != a_scanned:
        diffs["robot.scanned_areas"] = {"before": b_scanned, "after": a_scanned}

    # Objects
    before_objs = before.get("objects", {})
    after_objs = after.get("objects", {})
    all_obj_ids = set(before_objs.keys()) | set(after_objs.keys())

    for oid in all_obj_ids:
        b_obj = before_objs.get(oid, {})
        a_obj = after_objs.get(oid, {})
        for field in ["location", "held", "parent_receptacle", "detected", "inspected_attributes"]:
            b_val = b_obj.get(field)
            a_val = a_obj.get(field)
            if b_val != a_val:
                diffs[f"objects.{oid}.{field}"] = {"before": b_val, "after": a_val}

    return diffs
