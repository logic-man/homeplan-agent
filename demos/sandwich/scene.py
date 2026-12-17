"""Native Unity scene for the sandwich demonstration (coordinates in metres)."""
import math
from pathlib import Path
from PIL import Image
from homeplan_agent.simulators.ai2thor_controller import AI2ThorControllerManager


class SandwichScene:
    def __init__(self, directory):
        self.out = Path(directory)
        self.cm = AI2ThorControllerManager(scene="FloorPlan1", width=800, height=600)
        self.events = []
        self.layers = []
        self.frames = []
        self.camera = False

    def world(self):
        return {o["objectId"]: o for o in self.cm.get_metadata()["objects"]}

    def act(self, action, **args):
        event = self.cm.step(action, **args)
        ok = event.metadata["lastActionSuccess"]
        self.events.append(dict(action=action, args=args, ok=ok, error=event.metadata["errorMessage"]))
        if not ok:
            raise RuntimeError(f"{action}: {event.metadata['errorMessage']}")
        return event

    def settle(self):
        for _ in range(12):
            self.act("AdvancePhysicsStep", timeStep=0.05, allowAutoSimulation=True)

    def photo(self, title):
        event = self.cm.get_event()
        frame = event.third_party_camera_frames[-1] if self.camera else event.frame
        name = f"{len(self.frames):02d}.jpg"
        Image.fromarray(frame).convert("RGB").save(self.out/name, quality=93)
        self.frames.append(dict(file=name, title=title))

    def setup(self):
        w = self.world()
        self.source = {t: next(k for k,o in w.items() if o["objectType"] == t)
                       for t in ("Bread","Tomato","Lettuce","Plate")}
        self.plate = self.source["Plate"]
        # Pick a clear interior point on the wide kitchen island for the serving plate.
        counter = max((o for o in w.values() if o["objectType"]=="CounterTop"),
                      key=lambda o:o["axisAlignedBoundingBox"]["size"]["x"] * o["position"]["y"]**6)
        bounds = counter["axisAlignedBoundingBox"]
        center, size = bounds["center"], bounds["size"]
        others = [o["position"] for o in w.values() if o["pickupable"] and
                  counter["objectId"] in (o["parentReceptacles"] or [])]
        points = [(center["x"]+dx*size["x"], center["z"]+dz*size["z"])
                  for dx in (-.25,0,.25) for dz in (-.28,0,.28)]
        x,z = max(points,key=lambda p:min((math.hypot(p[0]-a["x"],p[1]-a["z"]) for a in others),default=1))
        top=center["y"]+size["y"]/2
        self.act("PlaceObjectAtPoint",objectId=self.plate,position=dict(x=x,y=top+.01,z=z))
        self.settle()
        p=self.world()[self.plate]["axisAlignedBoundingBox"]["center"]
        self.act("AddThirdPartyCamera",position=dict(x=p["x"],y=p["y"]+.23,z=p["z"]-.34),
                 rotation=dict(x=30,y=0,z=0),fieldOfView=43)
        self.camera=True
        self.photo("上菜区已就绪 · 空盘")
        self.untouched={k:(o["isSliced"],o["position"]) for k,o in self.world().items()
                        if o["objectType"] in ("Tomato","Lettuce")}

    def slice(self, kind):
        self.act("SliceObject", objectId=self.source[kind],forceAction=True)
        slices=[k for k,o in self.world().items() if o["objectType"]==kind+"Sliced"
                and k.startswith(self.source[kind]+"|")]
        if len(slices)<(2 if kind=="Bread" else 1):
            raise ValueError("缺少来自指定源物体的切片："+kind)
        return sorted(slices,key=lambda k:self.world()[k]["axisAlignedBoundingBox"]["size"]["z"])

    def stack(self, identity):
        w=self.world()
        base=w[self.layers[-1] if self.layers else self.plate]["axisAlignedBoundingBox"]
        p=w[self.plate]["axisAlignedBoundingBox"]["center"]
        # Orient the slice flat and account for Unity pivots offset from the mesh centre.
        target=dict(x=p["x"],y=base["center"]["y"]+.35,z=p["z"])
        rot=dict(x=0 if w[identity]['objectType']=='EggCracked' else 90,y=0,z=0)
        self.act("TeleportObject",objectId=identity,position=target,rotation=rot)
        obj=self.world()[identity]
        bbox=obj["axisAlignedBoundingBox"]
        pos=obj["position"]
        top=base["center"]["y"]+base["size"]["y"]/2
        final={a:pos[a]-bbox["center"][a]+p[a] for a in ("x","z")}
        if obj["objectType"] != "BreadSliced":
            final["z"] -= .018
        final["y"]=pos["y"]-bbox["center"]["y"]+top+bbox["size"]["y"]/2+.002
        self.act("TeleportObject",objectId=identity,position=final,rotation=rot)
        self.settle()
        self.layers.append(identity)
        self.verify()

    def verify(self):
        w=self.world()
        previous=w[self.plate]["axisAlignedBoundingBox"]
        pc=previous["center"]
        for identity in self.layers:
            box=w[identity]["axisAlignedBoundingBox"]
            c,b=box["center"],previous["center"]
            distance=math.hypot(c["x"]-pc["x"],c["z"]-pc["z"])
            gap=c["y"]-box["size"]["y"]/2-(b["y"]+previous["size"]["y"]/2)
            if distance>.045 or c["y"]<=b["y"] or not -.045<=gap<=.014:
                raise RuntimeError(f"叠层验收失败 {identity}: offset={distance:.3f} gap={gap:.3f}, y={c['y']:.3f}/{b['y']:.3f}")
            previous=box
        if self.layers and self.plate not in (w[self.layers[0]].get("parentReceptacles") or []):
            raise RuntimeError("底层面包没有实际装入所选盘子")
        return [{"id":k,"type":w[k]["objectType"],"center":w[k]["axisAlignedBoundingBox"]["center"],
                 "size":w[k]["axisAlignedBoundingBox"]["size"],"parents":w[k].get("parentReceptacles")}
                for k in [self.plate,*self.layers]]
