"""Seeded, opt-in kitchen enrichment using AI2-THOR's actual spawn API."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, PositiveInt


class KitchenPreset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scene: str
    counts: dict[str, PositiveInt]
    excluded_receptacles: list[str] = Field(default_factory=lambda: ["Floor"])
    minimum_added_pickupable: int = Field(default=1, ge=0)
    minimum_reachable_ratio: float = Field(default=0.9, ge=0, le=1)


def load_kitchen_preset(name: str) -> KitchenPreset:
    if name != "rich":
        raise ValueError(f"Unknown kitchen preset: {name!r}")
    path = Path(__file__).resolve().parents[1] / "data/kitchen_rich.sample.json"
    return KitchenPreset.model_validate_json(path.read_text(encoding="utf-8"))


def layout_signature(objects: list[dict]) -> str:
    """Compare geometry, not IDs which InitialRandomSpawn intentionally rewrites."""
    layout = sorted(
        (
            obj["objectType"],
            tuple(round(obj["position"][axis], 4) for axis in ("x", "y", "z")),
            tuple(
                round(obj.get("rotation", {}).get(axis, 0), 2)
                for axis in ("x", "y", "z")
            ),
        )
        for obj in objects
    )
    return hashlib.sha256(json.dumps(layout).encode()).hexdigest()


def compare_layouts(
    first: list[dict],
    second: list[dict],
    position_tolerance: float = 0.001,
    rotation_tolerance: float = 0.1,
) -> dict:
    """Match same-type instances within explicit physics tolerances, ignoring IDs."""
    import math

    result = {
        "equivalent": False,
        "position_tolerance_metres": position_tolerance,
        "rotation_tolerance_degrees": rotation_tolerance,
    }
    if Counter(o["objectType"] for o in first) != Counter(
        o["objectType"] for o in second
    ):
        return result
    edges = {}
    deltas = {}
    for i, a in enumerate(first):
        edges[i] = []
        for j, b in enumerate(second):
            if a["objectType"] != b["objectType"]:
                continue
            distance = math.sqrt(
                sum(
                    (a["position"][axis] - b["position"][axis]) ** 2
                    for axis in ("x", "y", "z")
                )
            )
            angle = max(
                abs(
                    (
                        a.get("rotation", {}).get(axis, 0)
                        - b.get("rotation", {}).get(axis, 0)
                        + 180
                    )
                    % 360
                    - 180
                )
                for axis in ("x", "y", "z")
            )
            if distance <= position_tolerance and angle <= rotation_tolerance:
                edges[i].append(j)
                deltas[i, j] = distance, angle
    matches = {}

    def augment(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in matches or augment(matches[j], visited):
                matches[j] = i
                return True
        return False

    if not all(augment(i, set()) for i in range(len(first))):
        return result
    result.update(
        equivalent=True,
        matched_objects=len(matches),
        max_position_delta_metres=max(
            (deltas[i, j][0] for j, i in matches.items()), default=0
        ),
        max_rotation_delta_degrees=max(
            (deltas[i, j][1] for j, i in matches.items()), default=0
        ),
    )
    return result


def _stats(objects: list[dict], reachable: int) -> dict:
    properties = [
        "pickupable",
        "moveable",
        "openable",
        "toggleable",
        "sliceable",
        "cookable",
        "dirtyable",
        "canFillWithLiquid",
        "breakable",
    ]
    return {
        "total_objects": len(objects),
        "object_types": len({o["objectType"] for o in objects}),
        "interactive_objects": sum(
            any(o.get(p, False) for p in properties) for o in objects
        ),
        **{prop: sum(bool(o.get(prop, False)) for o in objects) for prop in properties},
        "reachable_cells": reachable,
        "type_counts": dict(sorted(Counter(o["objectType"] for o in objects).items())),
    }


def _reachable(controller) -> int:
    event = controller.step(action="GetReachablePositions")
    if not event.metadata.get("lastActionSuccess"):
        raise RuntimeError(
            f"Cannot measure reachable cells: {event.metadata.get('errorMessage')}"
        )
    return len(event.metadata.get("actionReturn") or [])


def apply_kitchen_preset(
    controller, preset: KitchenPreset | str = "rich", seed: int = 42
) -> dict:
    """Apply once immediately after reset; seed reproducibility requires a fresh scene.

    This adds real simulator instances. Requested counts are targets rather than
    guarantees; reports always contain measured counts and any shortfalls.
    """
    spec = load_kitchen_preset(preset) if isinstance(preset, str) else preset
    metadata = controller.last_event.metadata
    scene_name = str(metadata.get("sceneName", "")).removesuffix("_physics")
    if scene_name != spec.scene:
        raise ValueError(
            f"Kitchen preset requires {spec.scene}, got {metadata.get('sceneName')}."
        )
    before_objects = metadata["objects"]
    missing = spec.counts.keys() - {o["objectType"] for o in before_objects}
    if missing:
        raise ValueError(f"Cannot duplicate missing object types: {sorted(missing)}")
    before = _stats(before_objects, _reachable(controller))
    event = controller.step(
        action="InitialRandomSpawn",
        randomSeed=seed,
        forceVisible=True,
        numPlacementAttempts=30,
        placeStationary=True,
        numDuplicatesOfType=[
            {"objectType": kind, "count": count} for kind, count in spec.counts.items()
        ],
        excludedReceptacles=spec.excluded_receptacles,
    )
    if not event.metadata.get("lastActionSuccess"):
        raise RuntimeError(
            f"Kitchen spawn failed: {event.metadata.get('errorMessage')}"
        )
    objects = event.metadata["objects"]
    after = _stats(objects, _reachable(controller))
    if after["pickupable"] - before["pickupable"] < spec.minimum_added_pickupable:
        raise RuntimeError(
            f"Not enough added pickupable objects: {before['pickupable']} -> {after['pickupable']}."
        )
    if (
        before["reachable_cells"] <= 0
        or after["reachable_cells"]
        < before["reachable_cells"] * spec.minimum_reachable_ratio
    ):
        raise RuntimeError(
            f"Kitchen layout lost too many reachable cells: {before['reachable_cells']} -> {after['reachable_cells']}."
        )
    shortfalls = {
        kind: {"requested": count, "actual": after["type_counts"].get(kind, 0)}
        for kind, count in spec.counts.items()
        if after["type_counts"].get(kind, 0) < count
    }
    report = {
        "preset": "rich" if isinstance(preset, str) else "custom",
        "scene": spec.scene,
        "seed": seed,
        "before": before,
        "after": after,
        "requested_counts": spec.counts,
        "shortfalls": shortfalls,
        "layout_signature": layout_signature(objects),
        "setup_action": "InitialRandomSpawn",
        "object_ids_recomputed": True,
    }
    print(
        f"[KitchenSetup] objects={before['total_objects']}->{after['total_objects']} "
        f"pickupable={before['pickupable']}->{after['pickupable']} "
        f"reachable={before['reachable_cells']}->{after['reachable_cells']}",
        flush=True,
    )
    return report


def main():
    """Build, verify and export the rich scene without calling an external LLM."""
    import argparse
    import importlib.metadata
    import math
    import sys
    from PIL import Image
    from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
    from homeplan_agent.simulators.ai2thor_scene_graph_builder import (
        AI2ThorSceneGraphBuilder,
    )
    from homeplan_agent.simulators.grid_navigator import GridNavigator
    from homeplan_agent.runtime.io_utils import save_json

    parser = argparse.ArgumentParser(
        description="Build an actual enriched AI2-THOR kitchen."
    )
    parser.add_argument("--preset", choices=["rich"], default="rich")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="homeplan_agent/outputs/rich_kitchen")
    parser.add_argument("--verify-reproducible", action="store_true")
    parser.add_argument("--verify-interaction", action="store_true")
    args = parser.parse_args()
    destination = Path(args.output).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    spec = load_kitchen_preset(args.preset)
    manager = AI2ThorControllerManager(
        scene=spec.scene,
        headless=True,
        width=1280,
        height=960,
        kitchen_preset=args.preset,
        scene_seed=args.seed,
    )
    try:
        _controller = manager.controller
        report = dict(manager.scene_setup_report)
        signature = report["layout_signature"]
        from copy import deepcopy

        reference_objects = deepcopy(manager.get_metadata()["objects"])
        if args.verify_reproducible:
            manager.reset()
            report["reproducibility_details"] = compare_layouts(
                reference_objects, manager.get_metadata()["objects"]
            )
            report["reproducibility_check"] = report["reproducibility_details"][
                "equivalent"
            ]
            if not report["reproducibility_check"]:
                raise RuntimeError(
                    "Reset plus identical seed produced a different kitchen layout."
                )
        if args.verify_interaction:
            metadata = manager.get_metadata()
            position = metadata["agent"]["position"]
            candidates = sorted(
                [
                    o
                    for o in metadata["objects"]
                    if o["objectType"] == "Mug" and o["pickupable"]
                ],
                key=lambda o: math.hypot(
                    o["position"]["x"] - position["x"],
                    o["position"]["z"] - position["z"],
                ),
            )
            sample = candidates[0]
            navigation = GridNavigator(manager).navigate(sample["objectId"])
            if not navigation.success:
                raise RuntimeError(
                    f"Interaction probe navigation failed: {navigation.error_message}"
                )
            attempts = []
            for force in (False, True):
                event = manager.step(
                    action="PickupObject",
                    objectId=sample["objectId"],
                    forceAction=force,
                )
                ok = bool(event.metadata.get("lastActionSuccess"))
                attempts.append(
                    {
                        "forceAction": force,
                        "success": ok,
                        "error": event.metadata.get("errorMessage"),
                    }
                )
                if ok:
                    break
            inventory = event.metadata.get("inventoryObjects", [])
            if not ok or not any(
                o["objectId"] == sample["objectId"] for o in inventory
            ):
                raise RuntimeError(
                    "Real PickupObject probe did not put the selected mug into inventory."
                )
            report["interaction_probe"] = {
                "objectId": sample["objectId"],
                "objectType": sample["objectType"],
                "navigation_success": True,
                "pickup_success": True,
                "attempts": attempts,
            }
            # Export the pristine scene rather than leaving the tested object held.
            manager.reset()
            report["restoration_details"] = compare_layouts(
                reference_objects, manager.get_metadata()["objects"]
            )
            if not report["restoration_details"]["equivalent"]:
                raise RuntimeError(
                    "Kitchen layout did not restore after interaction verification."
                )
            report["interaction_probe"]["scene_restored"] = True
        report.update(
            python_executable=sys.executable,
            ai2thor_version=importlib.metadata.version("ai2thor"),
        )
        metadata = manager.get_metadata()
        report["reference_layout_signature"] = signature
        report["layout_signature"] = layout_signature(metadata["objects"])
        save_json(report, destination / "scene_setup_report.json")
        save_json(metadata, destination / "metadata.json")
        save_json(
            [
                {
                    "objectName": o["name"],
                    "objectId": o["objectId"],
                    "objectType": o["objectType"],
                    "position": o["position"],
                    "rotation": o["rotation"],
                    "pickupable": o["pickupable"],
                    "parentReceptacles": o.get("parentReceptacles"),
                }
                for o in metadata["objects"]
            ],
            destination / "object_catalog.json",
        )
        AI2ThorSceneGraphBuilder(manager).build(spec.scene).to_json_file(
            str(destination / "scene_graph.json")
        )
        event = manager.step(action="GetMapViewCameraProperties")
        camera = event.metadata["actionReturn"]
        event = manager.step(action="AddThirdPartyCamera", **camera)
        if not event.metadata.get("lastActionSuccess"):
            raise RuntimeError(event.metadata.get("errorMessage"))
        Image.fromarray(event.third_party_camera_frames[0]).save(
            destination / "top_view.png"
        )
        center = event.metadata["sceneBounds"]["center"]
        event = manager.step(
            action="AddThirdPartyCamera",
            position={"x": center["x"], "y": 2.45, "z": center["z"] - 1.5},
            rotation={"x": 47.3, "y": -9.46, "z": 0},
            fieldOfView=95,
        )
        if not event.metadata.get("lastActionSuccess"):
            raise RuntimeError(event.metadata.get("errorMessage"))
        Image.fromarray(event.third_party_camera_frames[1]).save(
            destination / "overview.png"
        )
        print("RICH_KITCHEN_READY", json.dumps(report, ensure_ascii=False), flush=True)
    finally:
        manager.stop()


if __name__ == "__main__":
    main()
