from __future__ import annotations

from typing import Optional
from pydantic import BaseModel, Field


class HomeObject(BaseModel):
    object_id: str
    name: str
    aliases: list[str] = Field(default_factory=list)
    category: str
    location: str
    visible: bool = True
    reachable: bool = True
    graspable: bool = False
    fragile: bool = False
    contains_liquid: Optional[str | bool] = None
    estimated_weight_kg: Optional[float] = None
    receptacle: bool = False
    occupied: Optional[str | bool] = None


class RobotState(BaseModel):
    robot_id: str
    location: str
    holding: Optional[str] = None
    available_skills: list[str] = Field(default_factory=list)
    payload_limit_kg: float = 5.0


class Room(BaseModel):
    room_id: str
    name: str
    privacy_level: str = "public"
    objects: list[HomeObject] = Field(default_factory=list)


class HomeScene(BaseModel):
    home_id: str
    robot: RobotState
    rooms: list[Room] = Field(default_factory=list)
    dynamic_entities: list[dict] = Field(default_factory=list)

    def get_all_objects(self) -> list[HomeObject]:
        objects: list[HomeObject] = []
        for room in self.rooms:
            objects.extend(room.objects)
        return objects

    def get_object_by_id(self, object_id: str) -> HomeObject | None:
        for obj in self.get_all_objects():
            if obj.object_id == object_id:
                return obj
        return None

    def get_room_by_object(self, object_id: str) -> Room | None:
        for room in self.rooms:
            for obj in room.objects:
                if obj.object_id == object_id:
                    return room
        return None
