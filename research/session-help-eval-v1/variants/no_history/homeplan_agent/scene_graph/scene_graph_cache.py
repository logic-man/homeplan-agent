"""Scene graph cache - stores built graphs to avoid redundant AI2-THOR calls."""

from __future__ import annotations

import time
from typing import Any

from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph


class SceneGraphCache:
    """Simple in-memory cache for HomeSceneGraph instances.

    Caches graphs keyed by scene_id with TTL-based invalidation.
    """

    def __init__(self, ttl_seconds: float = 300.0):
        self._store: dict[str, tuple[HomeSceneGraph, float]] = {}
        self._ttl = ttl_seconds

    def get(self, scene_id: str) -> HomeSceneGraph | None:
        entry = self._store.get(scene_id)
        if entry is None:
            return None
        graph, stored_at = entry
        if time.monotonic() - stored_at > self._ttl:
            del self._store[scene_id]
            return None
        return graph

    def set(self, scene_id: str, graph: HomeSceneGraph) -> None:
        self._store[scene_id] = (graph, time.monotonic())

    def has_valid(self, scene_id: str) -> bool:
        return self.get(scene_id) is not None

    def invalidate(self, scene_id: str | None = None) -> None:
        if scene_id is None:
            self._store.clear()
        else:
            self._store.pop(scene_id, None)

    @property
    def stats(self) -> dict[str, Any]:
        now = time.monotonic()
        entries = {}
        for sid, (graph, ts) in self._store.items():
            entries[sid] = {
                "node_count": len(graph.nodes),
                "edge_count": len(graph.edges),
                "age_seconds": round(now - ts, 1),
                "expired": (now - ts) > self._ttl,
            }
        return {"total_cached": len(self._store), "entries": entries}
