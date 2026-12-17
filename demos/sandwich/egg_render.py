"""Render the entire recorded action trace; keep the map onscreen for every frame."""
import json
import math
import subprocess
import sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root=Path(sys.argv[1])
r=json.loads((root/'session.json').read_text())
assert r['status']=='verified' and any(x.get('isCooked') and x.get('burnerOff') for x in r['observations'])
events=r['trace']
camera=r['map']
assert camera['orthographic'] and abs(camera['rotation']['y']) < .001
scale=300/camera['orthographicSize']
def project(pos):
    return (400+(pos['x']-camera['position']['x'])*scale,300-(pos['z']-camera['position']['z'])*scale)

font_path='/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc'
fonts={n:ImageFont.truetype(font_path,n) for n in (17,20,24,30)}
def label(draw,xy,s):
    box=draw.textbbox(xy,s,font=fonts[17])
    draw.rounded_rectangle((box[0]-5,box[1]-4,box[2]+5,box[3]+4),4,fill='#153331')
    draw.text(xy,s,font=fonts[17],fill='white')

history=[]
def frame(i,heading,sub):
    rec=events[i]
    canvas=Image.new('RGB',(1200,750),'#142e2a')
    raw=Image.open(root/'sequence'/f'{i:04d}.jpg')
    canvas.paste(raw,(0,44))
    d=ImageDraw.Draw(canvas)
    d.text((16,4),'HomePlan    /    煎蛋番茄三明治',font=fonts[24],fill='white')
    d.text((854,7),'AI2-THOR   ·   FloorPlan1',font=fonts[20],fill='#a7d6c3')
    label(d,(13,54),'厨房全景   ·   箭头为机器人位置与朝向')
    label(d,(810,54),'机器人视角')
    label(d,(810,354),'装盘特写')
    x,y=project(rec['pose']['position']); y+=44
    if not history or history[-1]!=(x,y): history.append((x,y))
    if len(history)>1:d.line(history[-60:],fill='#175970',width=3)
    a=math.radians(rec['pose']['rotation']['y'])
    verts=[(x+length*math.sin(a+add),y-length*math.cos(a+add)) for length,add in [(14,0),(11,2.45),(11,-2.45)]]
    d.polygon(verts,fill='#44ffee',outline='#102f40',width=3)
    d.text((18,649),heading,font=fonts[24],fill='#f4d5a5')
    lines=['']
    for ch in sub.replace('**','').replace('\n',' '):
        if d.textlength(lines[-1]+ch,font=fonts[20])>1164:lines.append('')
        lines[-1]+=ch
    for j,line in enumerate(lines[:2]):d.text((19,688+j*27),line,font=fonts[20],fill='white')
    return canvas

cmd=['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1200x750','-r','15','-i','-','-an','-c:v','libx264','-threads','3','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(root/'egg-sandwich.mp4')]
p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
def output(img,count):
    data=img.tobytes()
    for _ in range(count):p.stdin.write(data)
dialogue=r['dialogue']
for idx,head,length in [(0,'用户点单',47),(1,'助手提出配方',48),(3,'用户修改 · 保留煎蛋，撤下生菜',64),(4,'助手重新规划',48),(6,'用户确认后开始执行',24)]:
    output(frame(0,head,dialogue[idx]['text']),length)
kinds={'BreadSliced':'面包片','TomatoSliced':'番茄片','EggCracked':'煎蛋','LettuceSliced':'生菜'}
actions={'SliceObject':'原生切片','PickupObject':'拾取','PutObject':'放置','BreakObject':'把鸡蛋打入平底锅','ToggleObjectOn':'打开与锅对应的炉火','ToggleObjectOff':'关闭炉火','MoveAhead':'前进','RotateRight':'向右转','RotateLeft':'向左转','TeleportObject':'精确定位夹层','AdvancePhysicsStep':'物理稳定检查','Pass':'读取现场状态','LookDown':'向下观察','LookUp':'抬头观察','GetReachablePositions':'查询可行走网格','GetInteractablePoses':'查询可操作位姿'}
for i,rec in enumerate(events):
    stage=rec['phase']
    for key,val in kinds.items():stage=stage.replace(key,val)
    detail=actions.get(rec['action'],rec['action'])
    count=2 if rec['action']=='AdvancePhysicsStep' else 4
    if rec['action'] in {'SliceObject','PickupObject','PutObject','BreakObject','ToggleObjectOn','ToggleObjectOff'}:count=13
    if i==0 or rec['phase']!=events[i-1]['phase']:count=max(count,10)
    output(frame(i,stage,detail+'   ·   仿真动作 '+str(i+1)+' / '+str(len(events))),count)
for idx,head,length in [(-2,'用户追问',55),(-1,'助手按现场证据回答',90)]:
    output(frame(len(events)-1,head,dialogue[idx]['text']),length)
p.stdin.close()
if p.wait():raise SystemExit('ffmpeg failed')
frame(len(events)-1,'装盘完成','原生熟度已核实 · 炉火关闭 · 生菜保持原状').save(root/'cover.jpg')
