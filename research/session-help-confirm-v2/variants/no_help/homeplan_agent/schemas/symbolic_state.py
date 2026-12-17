from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

from homeplan_agent.schemas.home_scene import HomeScene


class SymbolicObjectState(BaseModel):
    object_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    category: str
    location: str

    visible: bool = True
    reachable: bool = True
    graspable: bool = False
    receptacle: bool = False

    fragile: bool = False
    contains_liquid: str | bool | None = None
    estimated_weight_kg: float | None = None

    held: bool = False
    parent_receptacle: str | None = None
    detected: bool = False
    inspected_attributes: dict[str, Any] = Field(default_factory=dict)


class SymbolicRobotState(BaseModel):
    robot_id: str
    location: str
    near: str | None = None
    holding: str | None = None
    available_skills: list[str] = Field(default_factory=list)
    payload_limit_kg: float = 1.5
    scanned_areas: list[str] = Field(default_factory=list)


class SymbolicWorldState(BaseModel):
    home_id: str
    robot: SymbolicRobotState
    objects: dict[str, SymbolicObjectState] = Field(default_factory=dict)
    rooms: dict[str, dict[str, Any]] = Field(default_factory=dict)
    dynamic_entities: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_home_scene(cls, scene: HomeScene) -> "SymbolicWorldState":
        objects: dict[str, SymbolicObjectState] = {}
        rooms: dict[str, dict[str, Any]] = {}

        for room in scene.rooms:
            rooms[room.room_id] = {
                "room_id": room.room_id,
                "name": room.name,
                "privacy_level": room.privacy_level,
            }
            for obj in room.objects:
                objects[obj.object_id] = SymbolicObjectState(
                    object_id=obj.object_id,
                    name=obj.name,
                    aliases=obj.aliases,
                    category=obj.category,
                    location=obj.location,
                    visible=obj.visible,
                    reachable=obj.reachable,
                    graspable=obj.graspable,
                    receptacle=obj.receptacle,
                    fragile=obj.fragile,
                    contains_liquid=obj.contains_liquid,
                    estimated_weight_kg=obj.estimated_weight_kg,
                    detected=obj.visible,
                )

        robot = SymbolicRobotState(
            robot_id=scene.robot.robot_id,
            location=scene.robot.location,
            holding=scene.robot.holding,
            available_skills=scene.robot.available_skills,
            payload_limit_kg=scene.robot.payload_limit_kg,
        )

        return cls(
            home_id=scene.home_id,
            robot=robot,
            objects=objects,
            rooms=rooms,
            dynamic_entities=scene.dynamic_entities,
        )

    def get_object(self, object_id: str) -> SymbolicObjectState | None:
        return self.objects.get(object_id)

    def get_room_for_object(self, object_id: str) -> str | None:
        obj = self.objects.get(object_id)
        if obj is None:
            return None
        return obj.location
