"""Paired native plate diagnostic. No learned planner and no forced placement."""
import json,sys,hashlib
from collections import Counter
from pathlib import Path
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager

scene,seed,order,dest=sys.argv[1:]
out=Path(dest);out.mkdir(parents=True,exist_ok=False)
cm=AI2ThorControllerManager(scene=scene,width=400,height=300)
r={"room":scene,"seed":int(seed),"condition":order,"events":[],"placements":[]}
def world():return {o["objectId"]:o for o in cm.get_metadata()["objects"]}
def act(action,track=True,**kw):
    ev=cm.step(action,**kw)
    if track:r["events"].append(dict(action=action,kw=kw,ok=ev.metadata["lastActionSuccess"],error=ev.metadata.get("errorMessage")))
    return ev.metadata
def need(m):
    if not m["lastActionSuccess"]:raise ValueError(m["errorMessage"])
def pose(target):
    result=act("GetInteractablePoses",objectId=target,standings=[True],horizons=[0,30,60])
    if not result["lastActionSuccess"]:return []
    agent=cm.get_metadata()["agent"]["position"]
    return sorted(result["actionReturn"] or [],key=lambda p:((p["x"]-agent["x"])**2+(p["z"]-agent["z"])**2,p["horizon"],p["rotation"]))
def teleport(p):
    return act("TeleportFull",x=p["x"],y=p["y"],z=p["z"],rotation={"x":0,"y":p["rotation"],"z":0},horizon=p["horizon"],standing=p.get("standing",True))["lastActionSuccess"]
try:
    w=world()
    before={o["name"] for o in w.values()}; counts=Counter(o["objectType"] for o in w.values())
    avoid=sorted({o["objectType"] for o in w.values() if o["receptacle"] and o["objectType"] not in {"CounterTop","DiningTable"}})
    need(act("InitialRandomSpawn",randomSeed=int(seed),forceVisible=True,numPlacementAttempts=40,placeStationary=True,
             numDuplicatesOfType=[{"objectType":typ,"count":counts[typ]+2} for typ in ("Plate","Egg")],
             excludedObjectIds=list(w),excludedReceptacles=avoid,track=False))
    w=world();new=[o for o in w.values() if o["name"] not in before]
    plates=sorted(o["objectId"] for o in new if o["objectType"]=="Plate");eggs=sorted(o["objectId"] for o in new if o["objectType"]=="Egg")
    assert len(plates)==len(eggs)==2
    for target in eggs:need(act("BreakObject",objectId=target,forceAction=True))
    cooked=[]
    for target in eggs:
        target=next(k for k,o in world().items() if k.startswith(target+"|") and o["objectType"]=="EggCracked")
        if world()[target]["isCooked"] is not True:need(act("CookObject",objectId=target,forceAction=True))
        assert world()[target]["isCooked"] is True
        cooked.append(target)
    assert all(not world()[p].get("receptacleObjectIds") for p in plates)
    w=world()
    r["fixture"]={k:{p:w[k].get(p) for p in ("position","rotation","parentReceptacles","isCooked","pickupable","receptacleObjectIds")} for k in plates+cooked}
    r["ready"]=True
    for index,(egg,key) in enumerate(zip(cooked,order)):
        plate=plates[["A","B"].index(key)]
        step={"egg":egg,"plate":plate,"picked":False,"put_attempts":0,"placed":False}
        r["placements"].append(step)
        for p in pose(egg)[:6]:
            if teleport(p) and act("PickupObject",objectId=egg,forceAction=False)["lastActionSuccess"]:
                step["picked"]=True;break
        if not step["picked"]:break
        for p in pose(plate)[:6]:
            if not teleport(p):continue
            step["put_attempts"]+=1
            m=act("PutObject",objectId=plate,forceAction=False,placeStationary=True)
            if not m["lastActionSuccess"]:
                m=act("PutObject",objectId=plate,forceAction=True,placeStationary=True)
            if m["lastActionSuccess"]:
                step["placed"]=plate in (world()[egg].get("parentReceptacles") or []);break
        if not step["placed"]:break
    for i in range(10):act("Pass",track=False)
    w=world()
    r["final"]={k:{"cooked":w[k]["isCooked"],"parents":w[k].get("parentReceptacles")} for k in cooked}
    r["success"]=all(w[k]["isCooked"] and plates["AB".index(c)] in (w[k].get("parentReceptacles") or []) for k,c in zip(cooked,order)) and not cm.get_metadata()["inventoryObjects"]
except Exception as exc:r["error"]=repr(exc)
finally:
    (out/"result.json").write_text(json.dumps(r,ensure_ascii=False,indent=2));cm.stop()
