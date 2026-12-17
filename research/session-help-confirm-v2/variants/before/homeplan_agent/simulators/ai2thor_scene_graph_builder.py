"""Builds HomeSceneGraph from AI2-THOR metadata."""

from __future__ import annotations

from datetime import datetime, timezone

from homeplan_agent.scene_graph.scene_graph_schema import (
    HomeSceneGraph,
    SceneNode,
    SceneEdge,
    NodeType,
    RelationType,
)


# Furniture object types in AI2-THOR
FURNITURE_TYPES = {
    "DiningTable", "CoffeeTable", "SideTable", "Desk", "CounterTop",
    "Sofa", "Bed", "ArmChair", "Cabinet", "Drawer", "Shelf",
    "TVStand", "Dresser", "Fridge", "Microwave", "Toaster",
    "StoveBurner", "StoveKnob", "Sink", "SinkBasin", "Bathtub",
    "Toilet", "TowelHolder", "ShowerDoor", "LightSwitch",
    "GarbageCan", "FloorLamp", "DeskLamp", "Painting",
    "Window", "Door",
}

# Standard iTHOR scene ranges from the scene distribution in the AI2-THOR API.
def _default_room(scene_id: str) -> dict:
    number = scene_id.removesuffix("_physics").removeprefix("FloorPlan")
    if scene_id.startswith("FloorPlan") and number.isascii() and number.isdigit():
        for first, key, name, kind in (
            (1, "room_kitchen", "厨房", "kitchen"),
            (201, "room_living", "客厅", "living_room"),
            (301, "room_bedroom", "卧室", "bedroom"),
            (401, "room_bathroom", "浴室", "bathroom"),
        ):
            if first <= int(number) < first + 30:
                return {"room_id": key, "name": name, "room_type": kind}
    return {"room_id": "room_default", "name": "房间", "room_type": "unknown"}


def _normalize_fixture_relationships(objects):
    # Unity's overlap checks can list a countertop inside an appliance placed
    # on it, or a fixture inside a portable object. Ignore these impossible
    # directions in both metadata views without mutating the simulator event.
    objects_by_id = {obj["objectId"]: obj for obj in objects}

    def possible(child_id, parent_id):
        child = objects_by_id.get(child_id, {})
        parent = objects_by_id.get(parent_id, {})
        child_type = child.get("objectType")
        if child_type not in {"CounterTop", "Drawer"}:
            return True
        if parent.get("pickupable"):
            return False
        return child_type != "CounterTop" or parent.get("objectType") not in {
            "CoffeeMachine", "Toaster",
        }

    normalized = []
    for obj in objects:
        identity = obj["objectId"]
        normalized.append({
            **obj,
            "parentReceptacles": [
                parent for parent in (obj.get("parentReceptacles") or [])
                if possible(identity, parent)
            ],
            "receptacleObjectIds": [
                child for child in (obj.get("receptacleObjectIds") or [])
                if possible(child, identity)
            ],
        })
    return normalized


class AI2ThorSceneGraphBuilder:
    """Converts AI2-THOR metadata to a HomeSceneGraph."""

    def __init__(self, controller_manager):
        self.cm = controller_manager

    def build(self, scene_id: str) -> HomeSceneGraph:
        metadata = self.cm.get_metadata()
        objects = _normalize_fixture_relationships(metadata.get("objects", []) if metadata else [])
        objects_by_id = {obj["objectId"]: obj for obj in objects}
        agent_meta = metadata.get("agent", {}) if metadata else {}
        visibility_dist = self.cm.visibility_distance

        nodes: list[SceneNode] = []
        edges: list[SceneEdge] = []

        # Room node
        room_info = _default_room(metadata.get("sceneName") or scene_id)
        room_node = SceneNode(
            node_id=room_info["room_id"],
            node_type="room",
            name=room_info["name"],
            aliases=[room_info["room_type"]],
            properties={
                "room_type": room_info["room_type"],
                "privacy_level": "shared",
                "navigable": True,
                "source": "ai2thor_" + scene_id,
            },
        )
        nodes.append(room_node)

        # Robot node
        robot_node = self._build_robot_node(agent_meta, objects)
        nodes.append(robot_node)

        # Process all objects
        for obj in objects:
            obj_node = self._object_to_node(obj)
            nodes.append(obj_node)

            # Room contains object
            edges.append(SceneEdge(
                source=room_node.node_id,
                relation="contains",
                target=obj_node.node_id,
            ))

            # Parent receptacles → on/inside edges
            parent_receptacles = obj.get("parentReceptacles", []) or []
            for parent_id in parent_receptacles:
                parent_obj = objects_by_id.get(parent_id)
                parent_type = parent_obj.get("objectType", "") if parent_obj else ""
                rel: RelationType = "on" if parent_type in ("DiningTable", "CoffeeTable", "SideTable", "Desk", "CounterTop", "Sofa", "Bed", "TVStand", "Dresser", "Shelf") else "inside"
                edges.append(SceneEdge(
                    source=obj_node.node_id,
                    relation=rel,
                    target=parent_id,
                ))

            # Receptacle object IDs → contains edges
            receptacle_ids = obj.get("receptacleObjectIds", []) or []
            for child_id in receptacle_ids:
                edges.append(SceneEdge(
                    source=obj_node.node_id,
                    relation="contains",
                    target=child_id,
                ))

            # Visible edge
            if obj.get("visible", False):
                edges.append(SceneEdge(
                    source=robot_node.node_id,
                    relation="visible",
                    target=obj_node.node_id,
                    properties={"source": "ai2thor_visible"},
                ))

            # Reachable edge (heuristic: visible and within visibility distance)
            distance = obj.get("distance", 999)
            if obj.get("visible", False) and isinstance(distance, (int, float)) and distance <= visibility_dist:
                edges.append(SceneEdge(
                    source=robot_node.node_id,
                    relation="reachable",
                    target=obj_node.node_id,
                    properties={"confidence": 0.7, "source": "ai2thor_visible_distance_heuristic", "distance": distance},
                ))

            # Graspable edge
            if obj.get("pickupable", False) and obj.get("visible", False):
                edges.append(SceneEdge(
                    source=robot_node.node_id,
                    relation="graspable",
                    target=obj_node.node_id,
                    properties={"confidence": 0.7, "source": "ai2thor_pickupable_visible_heuristic"},
                ))

        ts = datetime.now(timezone.utc).isoformat()
        return HomeSceneGraph(
            scene_id=scene_id,
            timestamp=ts,
            nodes=nodes,
            edges=edges,
        )

    def refresh_after_action(self, scene_id: str) -> HomeSceneGraph:
        return self.build(scene_id)

    # ---- Private helpers ----

    def _build_robot_node(self, agent_meta: dict, objects: list[dict]) -> SceneNode:
        holding = None
        for obj in objects:
            if obj.get("isPickedUp"):
                holding = obj.get("objectId")
                break

        return SceneNode(
            node_id="robot_001",
            node_type="robot",
            name="AI2-THOR Agent",
            aliases=["robot", "agent"],
            properties={
                "position": agent_meta.get("position", {}),
                "rotation": agent_meta.get("rotation", {}),
                "camera_horizon": agent_meta.get("cameraHorizon", 0),
                "holding": holding,
                "available_skills": [
                    "navigate", "scan_area", "detect_object",
                    "inspect_object", "grasp", "place",
                    "open", "close", "ask_human",
                ],
            },
        )

    def _object_to_node(self, obj: dict) -> SceneNode:
        node_type = infer_node_type(obj)
        name = obj.get("name", "")
        object_type = obj.get("objectType", "")

        return SceneNode(
            node_id=obj.get("objectId", ""),
            node_type=node_type,
            name=name,
            aliases=[object_type, name.lower()] if name else [object_type],
            properties={
                "category": object_type,
                "cookable": obj.get("cookable", False),
                "cooked": obj.get("isCooked", False),
                "sliceable": obj.get("sliceable", False),
                "sliced": obj.get("isSliced", False),
                "temperature": obj.get("temperature", "unknown"),
                "controlled_objects": obj.get("controlledObjects") or [],
                "visible": obj.get("visible", False),
                "distance": obj.get("distance", 999),
                "position": obj.get("position", {}),
                "pickupable": obj.get("pickupable", False),
                "moveable": obj.get("moveable", False),
                "graspable": obj.get("pickupable", False),
                "receptacle": obj.get("receptacle", False),
                "openable": obj.get("openable", False),
                "opened": obj.get("isOpen", False),
                "toggleable": obj.get("toggleable", False),
                "toggled": obj.get("isToggled"),
                "breakable": obj.get("breakable", False),
                "broken": obj.get("isBroken", False),
                "dirtyable": obj.get("dirtyable", False),
                "dirty": obj.get("isDirty"),
                "fill_liquid": obj.get("fillLiquid"),
                "can_fill_with_liquid": obj.get("canFillWithLiquid", False),
                "contains_liquid": obj.get("isFilledWithLiquid", "unknown" if obj.get("canFillWithLiquid") else None),
                "held": obj.get("isPickedUp", False),
                "mass": obj.get("mass", 0),
                "salient_materials": obj.get("salientMaterials", []),
                "parent_receptacles": obj.get("parentReceptacles", []) or [],
                "receptacle_object_ids": obj.get("receptacleObjectIds", []) or [],
                "semantic_roles": _semantic_roles(obj),
            },
        )


def infer_node_type(obj: dict) -> NodeType:
    if obj.get("receptacle", False):
        return "receptacle"
    if obj.get("pickupable", False):
        return "object"
    object_type = obj.get("objectType", "")
    if object_type in FURNITURE_TYPES:
        return "furniture"
    return "object"


def _semantic_roles(obj: dict) -> list[str]:
    roles: list[str] = []
    if obj.get("receptacle", False):
        roles.append("receptacle")
    object_type = obj.get("objectType", "")
    if object_type in FURNITURE_TYPES:
        roles.append("furniture")
    if obj.get("pickupable", False):
        roles.append("pickupable")
    return roles
