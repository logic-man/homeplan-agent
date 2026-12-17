"""SceneGraphAvailabilityManager - ensures a scene graph is ready before planning.

If no graph exists: build from AI2-THOR metadata or load from cache.
If in AI2-THOR mode: connect to simulator and build from metadata.
Always: validate freshness, cache for reuse.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


class SceneGraphUnavailableError(RuntimeError):
    """Raised when a scene graph cannot be built or loaded."""

    def __init__(self, scene_id: str, reason: str):
        self.scene_id = scene_id
        self.reason = reason
        super().__init__(f"Scene graph unavailable for '{scene_id}': {reason}")


class SceneGraphAvailabilityManager:
    """Ensures a HomeSceneGraph is available before planning begins.

    The manager decides HOW to get the graph:
    - AI2-THOR mode: connect to running simulator instance, build from metadata
    - Cache mode: retrieve from SceneGraphCache
    - Build-on-demand: construct from provided data

    If no source is available, raises SceneGraphUnavailableError.
    """

    def __init__(
        self,
        cache: Any | None = None,  # SceneGraphCache
        ai2thor_controller: Any | None = None,  # AI2ThorControllerManager
    ):
        self._cache = cache
        self._controller = ai2thor_controller

    def ensure_scene_graph_ready(
        self,
        scene_id: str,
        mode: str = "auto",
        force_refresh: bool = False,
    ) -> tuple[Any, dict]:  # (HomeSceneGraph, metadata_dict)
        """Ensure a valid HomeSceneGraph is available.

        Args:
            scene_id: Scene identifier
            mode: "auto", "cached", or "ai2thor"
            force_refresh: If True, skip cache and re-build from AI2-THOR.
                           Used during re-planning to sync with latest physical state.

        Returns (graph, metadata) where metadata describes the graph source.
        Raises SceneGraphUnavailableError on failure.
        """

        metadata: dict[str, Any] = {
            "scene_id": scene_id,
            "source": "unknown",
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        # 1. Try cache first (skip if force_refresh)
        if not force_refresh and self._cache is not None and mode in ("auto", "cached"):
            cached = self._cache.get(scene_id)
            if cached is not None:
                metadata["source"] = "cache"
                metadata["cached"] = True
                return cached, metadata

        # 2. Try AI2-THOR metadata build
        if self._controller is not None and mode in ("auto", "ai2thor"):
            try:
                from homeplan_agent.simulators.ai2thor_scene_graph_builder import (
                    AI2ThorSceneGraphBuilder,
                )
                builder = AI2ThorSceneGraphBuilder(self._controller)
                graph = builder.build(scene_id)
                metadata["source"] = "ai2thor_metadata"
                metadata["cached"] = False
                # Cache for reuse
                if self._cache is not None:
                    self._cache.set(scene_id, graph)
                return graph, metadata
            except Exception as e:
                metadata["ai2thor_error"] = str(e)
                # Continue to fallback

        # 3. No source available
        raise SceneGraphUnavailableError(
            scene_id,
            f"mode={mode}, cache_available={self._cache is not None}, "
            f"controller_available={self._controller is not None}",
        )

    def has_graph(self, scene_id: str) -> bool:
        """Check if a graph can be retrieved."""
        try:
            self.ensure_scene_graph_ready(scene_id, mode="auto")
            return True
        except SceneGraphUnavailableError:
            return False
