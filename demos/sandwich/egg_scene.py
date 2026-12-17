import math
from PIL import Image
from scene import SandwichScene
from homeplan_agent.simulators.grid_navigator import GridNavigator


class EggScene(SandwichScene):
    def setup(self):
        self.cm.controller.reset(scene=self.cm.scene, makeAgentsVisible=True)
        super().setup()
        self.phase = '备料就绪'
        self.trace = []
        self.record_dir = self.out/'sequence'
        self.record_dir.mkdir()
        w=self.world()
        self.source.update({t:next(k for k,o in w.items() if o['objectType']==t) for t in ('Egg','Pan')})
        self.egg=self.source['Egg']
        self.pan=self.source['Pan']
        self.knob=next(o['objectId'] for o in w.values() if o['objectType']=='StoveKnob' and o.get('controlledObjects'))
        self.burner=w[self.knob]['controlledObjects'][0]
        # Mise en place: position a cold pan on its linked burner, egg in its shell on counter.
        self.act('PickupObject',objectId=self.pan,forceAction=True)
        self.act('PutObject',objectId=self.burner,forceAction=True,placeStationary=True)
        plate=w[self.plate]['axisAlignedBoundingBox']['center']
        self.act('PlaceObjectAtPoint',objectId=self.egg,position=dict(x=plate['x']-.22,y=plate['y']+.02,z=plate['z']-.12))
        self.settle()
        self.map=self.act('GetMapViewCameraProperties').metadata['actionReturn']
        self.act('AddThirdPartyCamera',**self.map)
        old=self.cm.step
        def recorded(action='Pass',**kw):
            ev=old(action,**kw)
            n=len(self.trace)
            cams=ev.third_party_camera_frames
            if len(cams)!=2:raise RuntimeError("全局录像缺帧")
            img=Image.new('RGB',(1200,600))
            img.paste(Image.fromarray(cams[1]).convert('RGB'),(0,0))
            img.paste(Image.fromarray(ev.frame).resize((400,300)),(800,0))
            img.paste(Image.fromarray(cams[0]).resize((400,300)),(800,300))
            img.save(self.record_dir/f'{n:04d}.jpg',quality=85)
            self.trace.append(dict(action=action,args=kw,ok=ev.metadata['lastActionSuccess'],phase=self.phase,
                                   pose=ev.metadata['agent'],inventory=ev.metadata['inventoryObjects']))
            return ev
        self.cm.step=recorded
        self.act('Pass')

    def walk(self,obj):
        # Navigate via real grid moves, keeping some clearance to the countertop.
        result=GridNavigator(self.cm,move_step=.12,turn_step=15).navigate(obj)
        if not result.success:raise RuntimeError('导航失败：'+result.error_message)

    def slice(self,kind):
        self.phase='走向食材 · '+{'Bread':'面包','Tomato':'番茄','Lettuce':'生菜'}[kind]
        self.walk(self.source[kind])
        self.phase='切片 · '+{'Bread':'面包','Tomato':'番茄','Lettuce':'生菜'}[kind]
        return super().slice(kind)

    def fry(self):
        self.phase='取生鸡蛋'
        self.walk(self.egg)
        self.act('PickupObject',objectId=self.egg,forceAction=True)
        self.phase='送至炉台'
        self.walk(self.pan)
        self.phase='入锅 · 打蛋'
        self.act('PutObject',objectId=self.pan,forceAction=True,placeStationary=True)
        self.act('BreakObject',objectId=self.egg,forceAction=True)
        self.fried=next(k for k,o in self.world().items() if k.startswith(self.egg+'|') and o['objectType']=='EggCracked')
        assert self.pan in self.world()[self.fried]['parentReceptacles']
        self.phase='开火 · 等待熟制'
        self.act('ToggleObjectOn',objectId=self.knob,forceAction=True)
        try:
            for _ in range(60):
                self.act('Pass')
                if self.world()[self.fried]['isCooked']:break
            if not self.world()[self.fried]['isCooked']:raise RuntimeError('煎蛋未熟')
        finally:
            self.phase='关火'
            self.act('ToggleObjectOff',objectId=self.knob,forceAction=True)
        return self.fried

    def stack(self,identity):
        self.phase='取料 · '+self.world()[identity]['objectType']
        self.walk(identity)
        self.act('PickupObject',objectId=identity,forceAction=True)
        self.phase='运送到餐盘'
        self.walk(self.plate)
        # Transfer to the serving workspace, then position accurately using Unity.
        counter=self.world()[self.plate]['parentReceptacles'][0]
        self.act('PutObject',objectId=counter,forceAction=True,placeStationary=True)
        self.phase='叠放 · '+self.world()[identity]['objectType']
        super().stack(identity)

    def verify(self):
        rows=super().verify()
        for r in rows:
            if r['type']=='EggCracked':
                r['isCooked']=self.world()[r['id']]['isCooked']
                r['burnerOff']=not self.world()[self.knob]['isToggled']
                if r['size']['y'] > .04:raise RuntimeError('煎蛋未平铺')
                if not (r['isCooked'] and r['burnerOff']):raise RuntimeError('熟度或关火核验失败')
        return rows
