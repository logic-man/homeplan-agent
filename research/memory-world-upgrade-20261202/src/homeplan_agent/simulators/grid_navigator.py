"""Collision-checked grid navigation using real AI2-THOR locomotion actions."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math

from homeplan_agent.schemas.ai2thor_execution_report import AI2ThorLowLevelAction


@dataclass
class NavigationOutcome:
    success: bool = False
    actions: list[AI2ThorLowLevelAction] = field(default_factory=list)
    error_message: str | None = None
    selected_pose: dict | None = None


class GridNavigator:
    """Plan on reachable cells, then move in 5cm and rotate in 5 degree steps.

    No forceAction or teleport fallback is used. A blocked primitive stops the
    current navigation and lets the existing recovery mechanism decide next steps.
    """

    def __init__(self, manager, move_step: float = 0.05, turn_step: float = 5.0):
        self.cm = manager
        self.grid = manager.grid_size
        self.move_step = move_step
        self.turn_step = turn_step
        self.result = NavigationOutcome()

    def _call(self, action, **kwargs):
        if len(self.result.actions) >= 3000:
            raise RuntimeError("Navigation action budget exhausted.")
        event = self.cm.step(action=action, **kwargs)
        ok = bool(event.metadata.get("lastActionSuccess", False))
        message = event.metadata.get("errorMessage", "")
        self.result.actions.append(
            AI2ThorLowLevelAction(
                action=action,
                args=kwargs,
                success=ok,
                error_message=None if ok else message,
            )
        )
        if not ok:
            raise RuntimeError(f"{action} failed: {message}")
        return event

    def _agent(self):
        return self.cm.get_event().metadata["agent"]

    @staticmethod
    def _distance(a, b):
        return math.hypot(a["x"] - b["x"], a["z"] - b["z"])

    def _turn(self, target):
        for _ in range(74):
            yaw = self._agent()["rotation"]["y"]
            delta = (target - yaw + 180) % 360 - 180
            if abs(delta) < 0.1:
                return
            self._call(
                "RotateRight" if delta > 0 else "RotateLeft",
                degrees=min(self.turn_step, abs(delta)),
            )
        raise RuntimeError("Failed to reach navigation heading.")

    def _walk(self, target):
        start = self._agent()["position"]
        distance = self._distance(start, target)
        if distance < 0.005:
            return
        self._turn(
            math.degrees(math.atan2(target["x"] - start["x"], target["z"] - start["z"]))
            % 360
        )
        for _ in range(math.ceil(distance / self.move_step) + 3):
            before = dict(self._agent()["position"])
            remaining = self._distance(before, target)
            if remaining < 0.005:
                return
            self._call("MoveAhead", moveMagnitude=min(self.move_step, remaining))
            after = self._agent()["position"]
            if self._distance(before, after) < 0.0001:
                raise RuntimeError(
                    "MoveAhead made no progress; check collisions or snapToGrid."
                )
        if self._distance(self._agent()["position"], target) >= 0.005:
            raise RuntimeError("Failed to reach the next reachable waypoint.")

    def _route(self, points, poses):
        if not points:
            raise RuntimeError("GetReachablePositions returned no reachable cells.")

        origin = points[0]

        def key(p):
            # The reachable lattice is anchored to the current spawn, which can
            # be shifted relative to world zero when snapToGrid is disabled.
            return (
                round((p["x"] - origin["x"]) / self.grid),
                round((p["z"] - origin["z"]) / self.grid),
            )

        cells = {key(p): p for p in points}
        current = self._agent()["position"]
        start = min(cells, key=lambda k: self._distance(cells[k], current))
        if self._distance(cells[start], current) > self.grid / 4:
            raise RuntimeError("Current agent position is outside the reachable grid.")
        goals = {}
        for pose in poses:
            if pose.get("standing", True) is not True:
                continue
            k = key(pose)
            if k not in cells or self._distance(cells[k], pose) > self.grid / 4:
                continue
            if abs(cells[k]["y"] - pose["y"]) > 0.15:
                continue
            goals.setdefault(k, []).append(pose)
        if not goals:
            raise RuntimeError(
                "No standing interactable pose lies on the reachable grid."
            )
        previous = {start: None}
        queue = deque([start])
        destination = None
        while queue:
            current_key = queue.popleft()
            if current_key in goals:
                destination = current_key
                break
            x, z = current_key
            for adjacent in ((x, z + 1), (x + 1, z), (x, z - 1), (x - 1, z)):
                if adjacent in cells and adjacent not in previous:
                    previous[adjacent] = current_key
                    queue.append(adjacent)
        if destination is None:
            raise RuntimeError("No collision-free grid path to an interactable pose.")
        chosen = min(goals[destination], key=lambda p: abs(p.get("horizon", 0)))
        route = []
        cursor = destination
        while cursor is not None:
            route.append(cells[cursor])
            cursor = previous[cursor]
        return list(reversed(route)), chosen

    def navigate(self, object_id: str, poses: list | None = None) -> NavigationOutcome:
        self.result = NavigationOutcome()
        try:
            if poses is None:
                event = self._call(
                    "GetInteractablePoses",
                    objectId=object_id,
                    standings=[True],
                    horizons=[0, 30],
                )
                poses = event.metadata.get("actionReturn") or []
            if not poses:
                raise RuntimeError(f"No interactable poses for {object_id}.")
            blocked_cell = None
            for attempt in range(2):
                event = self._call("GetReachablePositions")
                points = event.metadata.get("actionReturn") or []
                if blocked_cell is not None:
                    # Recompute from the observed position, excluding the blocked approach cell.
                    points = [p for p in points if self._distance(p, blocked_cell) >= self.grid / 2
                              or self._distance(p, self._agent()["position"]) < self.grid / 4]
                route, chosen = self._route(points, poses)
                self.result.selected_pose = chosen
                if self._agent().get("isStanding") is False:
                    self._call("Stand")
                try:
                    for waypoint in [*route, chosen]:
                        blocked_cell = waypoint
                        self._walk(waypoint)
                    rotation = chosen.get("rotation", 0)
                    self._turn(rotation["y"] if isinstance(rotation, dict) else rotation)
                    break
                except RuntimeError:
                    failed = self.result.actions[-1] if self.result.actions else None
                    if (attempt or not failed or failed.success or failed.action not in {"MoveAhead", "RotateLeft", "RotateRight"}
                            or not self.cm.get_event().metadata.get("inventoryObjects")):
                        raise
                    poses = [p for p in poses if self._distance(p, chosen) >= self.grid / 2]
                    if not poses:
                        raise
            for _ in range(20):
                horizon = self._agent().get("cameraHorizon", 0)
                if horizon > 180:
                    horizon -= 360
                delta = chosen.get("horizon", 0) - horizon
                if abs(delta) < 0.1:
                    break
                self._call(
                    "LookDown" if delta > 0 else "LookUp", degrees=round(min(5.0, abs(delta)), 1)
                )
            else:
                raise RuntimeError("Failed to reach the interaction camera pitch.")
            self.result.success = True
        except Exception as exc:
            self.result.error_message = f"{type(exc).__name__}: {exc}"
        return self.result
