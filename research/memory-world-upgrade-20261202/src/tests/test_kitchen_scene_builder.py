"""Kitchen preset setup must be reproducible, measurable, and opt-in."""

from types import SimpleNamespace
from copy import deepcopy
import pytest
from homeplan_agent.simulators.kitchen_scene_builder import (
    KitchenPreset,
    apply_kitchen_preset,
    layout_signature,
)


def obj(name, x=0, pickupable=True):
    return {
        "objectId": name,
        "name": name,
        "objectType": "Mug",
        "pickupable": pickupable,
        "position": {"x": x, "y": 1, "z": 0},
        "rotation": {"x": 0, "y": 0, "z": 0},
    }


class FakeController:
    def __init__(self, after=None, free_after=10, spawn_success=True):
        self.objects = [obj("Mug|1")]
        self.after = after if after is not None else [obj("Mug|1"), obj("Mug|2", x=0.3)]
        self.free_after = free_after
        self.spawn_success = spawn_success
        self.spawned = False
        self.calls = []
        self.last_event = self.event()

    def event(self, result=None, success=True):
        return SimpleNamespace(
            metadata={
                "objects": deepcopy(self.objects),
                "sceneName": "FloorPlan1",
                "lastActionSuccess": success,
                "errorMessage": "" if success else "spawn failed",
                "actionReturn": result,
            }
        )

    def step(self, action, **kwargs):
        self.calls.append((action, kwargs))
        if action == "InitialRandomSpawn":
            self.spawned = True
            self.objects = self.after
            self.last_event = self.event(success=self.spawn_success)
        elif action == "GetReachablePositions":
            self.last_event = self.event(
                result=[
                    {"x": i, "y": 0, "z": 0}
                    for i in range(self.free_after if self.spawned else 10)
                ]
            )
        return self.last_event


def preset():
    return KitchenPreset(
        scene="FloorPlan1",
        counts={"Mug": 2},
        excluded_receptacles=["Floor"],
        minimum_added_pickupable=1,
        minimum_reachable_ratio=0.9,
    )


def test_spawn_uses_real_duplication_and_measures_actual_counts():
    controller = FakeController()
    report = apply_kitchen_preset(controller, preset(), seed=42)
    spawn = next(
        kwargs for action, kwargs in controller.calls if action == "InitialRandomSpawn"
    )
    assert spawn["numDuplicatesOfType"] == [{"objectType": "Mug", "count": 2}]
    assert spawn["randomSeed"] == 42 and spawn["placeStationary"] is True
    assert "Floor" in spawn["excludedReceptacles"]
    assert report["before"]["pickupable"] == 1
    assert report["after"]["pickupable"] == 2
    assert (
        report["before"]["reachable_cells"] == report["after"]["reachable_cells"] == 10
    )


def test_narrowed_navigation_space_rejects_scene():
    with pytest.raises(RuntimeError, match="reachable"):
        apply_kitchen_preset(FakeController(free_after=2), preset(), seed=42)


def test_unavailable_object_type_rejected_before_mutating_scene():
    controller = FakeController()
    spec = preset().model_copy(update={"counts": {"Apple": 2}})
    with pytest.raises(ValueError, match="missing"):
        apply_kitchen_preset(controller, spec, seed=42)
    assert not any(action == "InitialRandomSpawn" for action, _ in controller.calls)


def test_insufficient_added_objects_is_not_reported_as_rich():
    with pytest.raises(RuntimeError, match="pickupable"):
        apply_kitchen_preset(FakeController(after=[obj("Mug|1")]), preset(), seed=42)


def test_spawn_failure_propagates():
    with pytest.raises(RuntimeError, match="spawn failed"):
        apply_kitchen_preset(FakeController(spawn_success=False), preset(), seed=42)


def test_nonpositive_counts_rejected():
    with pytest.raises(ValueError):
        KitchenPreset(scene="FloorPlan1", counts={"Mug": 0})


def test_layout_signature_ignores_ephemeral_ids_but_detects_position_change():
    a = [obj("Mug|1")]
    b = [obj("different-id")]
    assert layout_signature(a) == layout_signature(b)
    b[0]["position"]["x"] = 0.5
    assert layout_signature(a) != layout_signature(b)


def test_controller_defaults_do_not_enable_kitchen_preset():
    from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

    manager = AI2ThorControllerManager()
    assert manager.kitchen_preset is None


def test_controller_applies_preset_on_initialization_and_reset(monkeypatch):
    import sys
    import homeplan_agent.simulators.kitchen_scene_builder as builder
    from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

    calls = []
    raw = SimpleNamespace(
        reset=lambda **kw: calls.append(("reset", kw)), stop=lambda: None
    )
    monkeypatch.setitem(
        sys.modules, "ai2thor.controller", SimpleNamespace(Controller=lambda **kw: raw)
    )

    def apply(controller, name, seed):
        calls.append(("preset", name, seed))
        return {"seed": seed}

    monkeypatch.setattr(builder, "apply_kitchen_preset", apply)
    manager = AI2ThorControllerManager(
        headless=False, kitchen_preset="rich", scene_seed=123
    )
    assert manager.controller is raw
    assert manager.scene_setup_report == {"seed": 123}
    manager.reset()
    assert [call[0] for call in calls] == ["preset", "reset", "preset"]


def test_failed_preset_stops_simulator_and_cannot_expose_partial_scene(monkeypatch):
    import sys
    import homeplan_agent.simulators.kitchen_scene_builder as builder
    from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

    stopped = []
    raw = SimpleNamespace(stop=lambda: stopped.append(True))
    monkeypatch.setitem(
        sys.modules, "ai2thor.controller", SimpleNamespace(Controller=lambda **kw: raw)
    )

    def fail(*args):
        raise RuntimeError("bad layout")

    monkeypatch.setattr(builder, "apply_kitchen_preset", fail)
    manager = AI2ThorControllerManager(headless=False, kitchen_preset="rich")
    with pytest.raises(RuntimeError, match="bad layout"):
        _ = manager.controller
    assert stopped == [True]
    assert manager._controller is None and manager._started is False


def test_native_physics_scene_name_matches_public_scene_id():
    controller = FakeController()
    controller.last_event.metadata["sceneName"] = "FloorPlan1_physics"
    assert apply_kitchen_preset(controller, preset(), seed=42)["scene"] == "FloorPlan1"


def test_layout_comparison_tolerates_only_submillimetre_physics_noise():
    from homeplan_agent.simulators.kitchen_scene_builder import compare_layouts

    a = [obj("one")]
    b = [obj("new-id")]
    b[0]["position"]["y"] += 0.0002
    assert compare_layouts(a, b)["equivalent"]
    b[0]["position"]["x"] += 0.02
    assert not compare_layouts(a, b)["equivalent"]
    assert not compare_layouts(a, [])["equivalent"]


def test_preset_import_failure_also_stops_initialized_controller(monkeypatch):
    import sys
    import builtins
    from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

    stopped = []
    raw = SimpleNamespace(stop=lambda: stopped.append(True))
    monkeypatch.setitem(
        sys.modules, "ai2thor.controller", SimpleNamespace(Controller=lambda **kw: raw)
    )
    original_import = builtins.__import__

    def unavailable(name, *args, **kwargs):
        if name == "homeplan_agent.simulators.kitchen_scene_builder":
            raise ImportError("preset module unavailable")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", unavailable)
    manager = AI2ThorControllerManager(headless=False, kitchen_preset="rich")
    with pytest.raises(ImportError, match="preset module unavailable"):
        _ = manager.controller
    assert stopped == [True] and manager._controller is None
