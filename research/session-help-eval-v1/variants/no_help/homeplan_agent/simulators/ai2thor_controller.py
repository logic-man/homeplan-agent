"""AI2-THOR Controller wrapper with headless support."""

from __future__ import annotations

from typing import Any


class AI2ThorControllerManager:
    """Manages an AI2-THOR controller instance."""

    def __init__(
        self,
        scene: str = "FloorPlan1",
        headless: bool = True,
        grid_size: float = 0.25,
        visibility_distance: float = 1.5,
        width: int = 800,
        height: int = 600,
        snap_to_grid: bool = False,
        kitchen_preset: str | None = None,
        scene_seed: int = 42,
    ):
        self.scene = scene
        self.headless = headless
        self.grid_size = grid_size
        self.visibility_distance = visibility_distance
        self.width = width
        self.height = height
        self.snap_to_grid = snap_to_grid
        self.kitchen_preset = kitchen_preset
        self.scene_seed = scene_seed
        self.scene_setup_report: dict | None = None
        self._controller = None
        self._started = False

    @property
    def controller(self):
        if not self._started:
            self._init_controller()
        return self._controller

    def _init_controller(self):
        try:
            from ai2thor.controller import Controller
        except ImportError:
            raise ImportError(
                "AI2-THOR is not installed. Install it with:\n"
                "  pip install ai2thor\n"
                "Or run without --use-ai2thor flag for symbolic-only mode."
            )

        kwargs: dict[str, Any] = {
            "scene": self.scene,
            "gridSize": self.grid_size,
            "snapToGrid": self.snap_to_grid,
            "visibilityDistance": self.visibility_distance,
            "width": self.width,
            "height": self.height,
            "renderDepthImage": True,
            "renderInstanceSegmentation": True,
        }

        if self.headless:
            try:
                from ai2thor.platform import CloudRendering
                kwargs["platform"] = CloudRendering
            except ImportError:
                print("[AI2Thor] CloudRendering not available, trying headless mode with xvfb...")
                kwargs["headless"] = True

        self._controller = Controller(**kwargs)
        self._started = True
        self._apply_scene_preset()

    def _apply_scene_preset(self):
        self.scene_setup_report = None
        if self.kitchen_preset is None:
            return
        try:
            from homeplan_agent.simulators.kitchen_scene_builder import apply_kitchen_preset
            self.scene_setup_report = apply_kitchen_preset(
                self._controller, self.kitchen_preset, self.scene_seed)
        except Exception:
            self.stop()
            raise

    def reset(self, scene: str | None = None):
        if scene:
            self.scene = scene
        if self._controller:
            self._controller.reset(scene=self.scene)
            self._apply_scene_preset()
        else:
            self._init_controller()

    def step(self, action: str = "Pass", **kwargs) -> Any:
        return self.controller.step(action=action, **kwargs)

    def get_event(self) -> Any:
        return self.controller.last_event

    def stop(self):
        if self._controller:
            try:
                self._controller.stop()
            except Exception:
                pass
            self._controller = None
            self._started = False

    def get_metadata(self) -> dict:
        event = self.controller.last_event
        return event.metadata if event is not None else {}
