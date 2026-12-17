"""Inspect Unity containment without the model or any simulated operator."""
import json
from pathlib import Path
import sys

from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder

scene = sys.argv[1]
output = Path(sys.argv[2])
cm = AI2ThorControllerManager(scene=scene, width=400, height=300)
try:
    cm.controller
    objects = cm.get_metadata()["objects"]
    data = {o["objectId"]: {k: o.get(k) for k in (
        "name", "objectType", "pickupable", "parentReceptacles", "receptacleObjectIds",
        "receptacle", "position", "isOpen", "openable", "visible", "dirtyable"
    )} for o in objects}
    relations = {}
    for child, metadata in data.items():
        for parent in metadata.get("parentReceptacles") or []:
            if parent in data:
                relations.setdefault((child, parent), []).append("child_metadata")
        for contained in metadata.get("receptacleObjectIds") or []:
            if contained in data:
                relations.setdefault((contained, child), []).append("parent_metadata")
    mutual = [(child, parent, tags, relations.get((parent, child)))
              for (child, parent), tags in relations.items() if (parent, child) in relations]
    print("MUTUAL", mutual)
    for key in ("Apple|","Tomato|","Mug|","CounterTop|","Sink|","Fridge|"):
        print(key, [(i, o["parentReceptacles"], o["receptacle"], o["visible"]) for i,o in data.items() if i.startswith(key)])
    graph = AI2ThorSceneGraphBuilder(cm).build(scene)
    output.write_text(json.dumps({"objects": data, "mutual": mutual, "graph": graph.model_dump()},
                                 ensure_ascii=False), encoding="utf-8")
finally:
    cm.stop()
