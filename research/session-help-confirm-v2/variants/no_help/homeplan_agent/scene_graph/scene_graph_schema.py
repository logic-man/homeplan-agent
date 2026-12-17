from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field

from homeplan_agent.runtime.io_utils import save_json

NodeType = Literal[
    "home", "room", "region", "furniture",
    "receptacle", "object", "robot", "human", "pet",
]

RelationType = Literal[
    "contains", "located_in", "on", "inside", "near",
    "visible", "reachable", "graspable", "supports",
    "blocks", "holding", "unsafe_near",
]


class SceneNode(BaseModel):
    node_id: str
    node_type: NodeType
    name: str
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)


class SceneEdge(BaseModel):
    source: str
    relation: RelationType
    target: str
    properties: dict[str, Any] = Field(default_factory=dict)


class HomeSceneGraph(BaseModel):
    scene_id: str
    timestamp: Optional[str] = None
    nodes: list[SceneNode] = Field(default_factory=list)
    edges: list[SceneEdge] = Field(default_factory=list)
    global_state: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_home_scene(cls, scene):
        """Represent the static inventory and its known locations for read-only queries."""
        nodes = [SceneNode(node_id=r.room_id, node_type="room", name=r.name) for r in scene.rooms]
        edges = []
        for room in scene.rooms:
            for obj in room.objects:
                nodes.append(SceneNode(node_id=obj.object_id, name=obj.name, aliases=obj.aliases,
                                       node_type="receptacle" if obj.receptacle else "object",
                                       properties={**obj.model_dump(), "pickupable": obj.graspable}))
                edges.append(SceneEdge(source=obj.object_id, relation="located_in", target=obj.location))
        return cls(scene_id=scene.home_id, nodes=nodes, edges=edges)

    def closed_containers_for(self, node_id: str, include_self: bool = False) -> list[SceneNode]:
        """Order enclosing containers from outside in, using the observed containment graph."""
        ordered = []
        visited = set()

        def visit(identifier):
            node = self.get_node(identifier)
            if node is None or identifier in visited:
                return
            visited.add(identifier)
            parents = list(node.properties.get("parent_receptacles") or [])
            parents.extend(e.target for e in self.get_edges(source=identifier) if e.relation in {"inside", "on"})
            parents.extend(e.source for e in self.get_edges(target=identifier, relation="contains"))
            for parent in parents:
                visit(parent)
            if (include_self or identifier != node_id) and node.properties.get("openable") and node.properties.get("opened") is False:
                ordered.append(node)

        visit(node_id)
        return ordered

    def get_node(self, node_id: str) -> SceneNode | None:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None

    def find_nodes_by_type(self, node_type: str) -> list[SceneNode]:
        return [n for n in self.nodes if n.node_type == node_type]

    def get_edges(
        self,
        source: str | None = None,
        relation: str | None = None,
        target: str | None = None,
    ) -> list[SceneEdge]:
        results = []
        for edge in self.edges:
            if source is not None and edge.source != source:
                continue
            if relation is not None and edge.relation != relation:
                continue
            if target is not None and edge.target != target:
                continue
            results.append(edge)
        return results

    def has_edge(self, source: str, relation: str, target: str) -> bool:
        return any(
            e.source == source and e.relation == relation and e.target == target
            for e in self.edges
        )

    def get_robot_node(self) -> SceneNode | None:
        robots = self.find_nodes_by_type("robot")
        return robots[0] if robots else None

    def to_json_file(self, path: str) -> None:
        save_json(self.model_dump(), path)

    # ---- Graph mutation helpers ----

    def add_edge(self, edge: SceneEdge) -> None:
        if not self.has_edge(edge.source, edge.relation, edge.target):
            self.edges.append(edge)

    def remove_edges(self, source: str | None = None, relation: str | None = None, target: str | None = None) -> None:
        self.edges = [
            e for e in self.edges
            if not (
                (source is None or e.source == source)
                and (relation is None or e.relation == relation)
                and (target is None or e.target == target)
            )
        ]

    def update_node_property(self, node_id: str, key: str, value: Any) -> bool:
        node = self.get_node(node_id)
        if node is None:
            return False
        node.properties[key] = value
        return True
