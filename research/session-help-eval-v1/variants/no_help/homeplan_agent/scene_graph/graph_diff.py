"""Compute diffs between two HomeSceneGraph snapshots."""

from __future__ import annotations

from typing import Any

from homeplan_agent.scene_graph.scene_graph_schema import HomeSceneGraph


def graph_summary(graph: HomeSceneGraph) -> dict[str, Any]:
    """Produce a compact summary of a scene graph."""
    robot_node = graph.get_robot_node()
    robot_id = robot_node.node_id if robot_node else "robot_001"

    holding = None
    for edge in graph.edges:
        if edge.source == robot_id and edge.relation == "holding":
            holding = edge.target

    obj_summaries: dict[str, dict] = {}
    for node in graph.nodes:
        if node.node_type in ("object", "receptacle", "furniture"):
            obj_summaries[node.node_id] = {
                "name": node.name,
                "type": node.node_type,
                "visible": node.properties.get("visible", False),
                "pickupable": node.properties.get("pickupable", False),
                "receptacle": node.properties.get("receptacle", False),
                "held": node.properties.get("held", False),
                "parent_receptacles": node.properties.get("parent_receptacles", []),
                **{key: node.properties[key] for key in (
                    "opened", "toggled", "dirty", "contains_liquid", "fill_liquid",
                    "cooked", "sliced", "broken", "position",
                ) if key in node.properties},
            }

    return {
        "scene_id": graph.scene_id,
        "robot": {
            "node_id": robot_id,
            "holding": holding,
            "position": robot_node.properties.get("position", {}) if robot_node else {},
        },
        "total_nodes": len(graph.nodes),
        "total_edges": len(graph.edges),
        "object_count": len(obj_summaries),
        "key_objects": obj_summaries,
    }


def diff_graph(before: HomeSceneGraph, after: HomeSceneGraph) -> dict[str, Any]:
    """Compute a high-level diff between two graph snapshots."""
    diffs: dict[str, Any] = {
        "nodes_added": [],
        "nodes_removed": [],
        "edges_added": [],
        "edges_removed": [],
        "property_changes": [],
        "holding_changes": [],
    }

    before_ids = {n.node_id for n in before.nodes}
    after_ids = {n.node_id for n in after.nodes}

    added_ids = after_ids - before_ids
    removed_ids = before_ids - after_ids

    diffs["nodes_added"] = [
        {"node_id": nid, "name": after.get_node(nid).name if after.get_node(nid) else "?"}
        for nid in added_ids
    ]
    diffs["nodes_removed"] = [
        {"node_id": nid, "name": before.get_node(nid).name if before.get_node(nid) else "?"}
        for nid in removed_ids
    ]

    # Edge changes
    before_edge_keys = {(e.source, e.relation, e.target) for e in before.edges}
    after_edge_keys = {(e.source, e.relation, e.target) for e in after.edges}

    for key in after_edge_keys - before_edge_keys:
        diffs["edges_added"].append({"source": key[0], "relation": key[1], "target": key[2]})
    for key in before_edge_keys - after_edge_keys:
        diffs["edges_removed"].append({"source": key[0], "relation": key[1], "target": key[2]})

    # Holding changes
    robot_id = "robot_001"
    before_holding = _get_holding(before, robot_id)
    after_holding = _get_holding(after, robot_id)
    if before_holding != after_holding:
        diffs["holding_changes"].append({"before": before_holding, "after": after_holding})

    return diffs


def _get_holding(graph: HomeSceneGraph, robot_id: str) -> str | None:
    for edge in graph.edges:
        if edge.source == robot_id and edge.relation == "holding":
            return edge.target
    return None
