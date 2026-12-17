from collections import Counter
import json
from pathlib import Path
import sys

from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

def snapshot(cm):
    return {o["objectId"]:o for o in cm.get_metadata()["objects"]}

out=Path(sys.argv[1])
cm=AI2ThorControllerManager(scene="FloorPlan1",width=400,height=300)
try:
    cm.controller
    before=snapshot(cm)
    stats=Counter(o["objectType"] for o in before.values())
    print("initial selected",[(k,o["objectType"],o.get("parentReceptacles")) for k,o in before.items()
                              if o["objectType"] in {"Egg","Plate","Pan"}],flush=True)
    # The native action supports protecting existing objects by ID.
    ev=cm.step("InitialRandomSpawn",randomSeed=42,forceVisible=True,numPlacementAttempts=20,placeStationary=True,
        numDuplicatesOfType=[{"objectType":"Plate","count":stats["Plate"]+1},{"objectType":"Egg","count":stats["Egg"]+1}],
        excludedReceptacles=["Floor","Cabinet","Drawer","Fridge","GarbageCan","Sink","SinkBasin",
                             "StoveBurner","Microwave","Mug","Cup","Bowl","Plate","Pan","Pot","Kettle","CoffeeMachine"],
        excludedObjectIds=list(before))
    after=snapshot(cm)
    delta=Counter(o["objectType"] for o in after.values())
    delta.subtract(stats)
    moved=[i for i in before.keys() & after.keys() if max(abs(before[i]["position"][a]-after[i]["position"][a])
                                                 for a in ("x","y","z"))>.005]
    facts={"success":ev.metadata["lastActionSuccess"],"error":ev.metadata.get("errorMessage"),
           "before_counts":dict(stats),"after_counts":dict(Counter(o["objectType"] for o in after.values())),
           "delta":{k:v for k,v in delta.items() if v},"moved_orig_ids":moved,"lost_ids":sorted(before.keys()-after.keys()),
           "new_ids":sorted(after.keys()-before.keys()),"before":before,"after":after}
    out.write_text(json.dumps(facts,ensure_ascii=False),encoding="utf-8")
    print({k:v for k,v in facts.items() if not k in {"before","after","before_counts","after_counts"}},flush=True)
finally:
    cm.stop()
