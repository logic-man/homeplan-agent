"""Feed identical native Unity metadata to baseline and normalized builders."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys

from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager
from homeplan_agent.simulators.ai2thor_scene_graph_builder import AI2ThorSceneGraphBuilder

study=Path(sys.argv[1])
spec=importlib.util.spec_from_file_location("baseline_scene_builder", study/"raw-builder-baseline.py")
baseline=importlib.util.module_from_spec(spec)
spec.loader.exec_module(baseline)

cm=AI2ThorControllerManager(scene="FloorPlan9", width=400, height=300, scene_seed=42)
try:
    cm.controller
    event_metadata=deepcopy(cm.get_metadata())
finally:
    cm.stop()

class FrozenObservation:
    visibility_distance=1.5

    def get_metadata(self):
        return deepcopy(event_metadata)

native=json.dumps(event_metadata,ensure_ascii=False,sort_keys=True,default=str)
(study/"FloorPlan9-frozen-native-metadata.json").write_text(native,encoding="utf-8")
for name,cls in (("before",baseline.AI2ThorSceneGraphBuilder),("after",AI2ThorSceneGraphBuilder)):
    graph=cls(FrozenObservation()).build("FloorPlan9")
    (study/f"FloorPlan9-frozen-{name}.json").write_text(
        json.dumps({"graph":graph.model_dump()},ensure_ascii=False,indent=2),encoding="utf-8")
