"""Export a subtitled replay from the approved showcase receipts and Unity frames."""
import json, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

folder=Path(sys.argv[1])
data=json.loads((folder/"session.json").read_text())
assert data["status"]=="verified" and data["mode"]=="scripted user"
dialogue=data["dialogue"]
fontfile="/usr/share/fonts/MyFonts/MSYH.TTC"
if not Path(fontfile).exists(): fontfile="/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc"
def font(s):return ImageFont.truetype(fontfile,s)
slides=[
 ("审阅配方",0,[(dialogue[0]["role"],dialogue[0]["text"]),(dialogue[1]["role"],dialogue[1]["text"])],5),
 ("执行前改口",0,[("用户",dialogue[3]["text"]),("助手",dialogue[4]["text"]),("用户",dialogue[6]["text"])],7),
 ("底层面包",1,[("仿真回执","面包已切片，底层面包片落在确认的盘子上。")],3),
 ("番茄夹层",2,[("仿真回执","番茄片位于底层面包上方。生菜保持原状。")],4),
 ("封顶装盘",3,[("助手",dialogue[7]["text"]),("现场核查","盘子 → 面包片 → 番茄片 → 面包片")],4),
 ("只读追问",3,[(e["role"],e["text"]) for e in dialogue[-2:]],7)]
frames=sum(s[-1] for s in slides)*12
command=["ffmpeg","-hide_banner","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s","1320x720","-r","12","-i","-","-an","-c:v","libx264","-threads","2","-pix_fmt","yuv420p","-crf","20","-movflags","+faststart",str(folder/"sandwich.mp4")]
p=subprocess.Popen(command,stdin=subprocess.PIPE)
for title,index,rows,seconds in slides:
    image=Image.new("RGB",(1320,720),"#162724");draw=ImageDraw.Draw(image)
    draw.text((30,18),"HomePlan   /   连续家务演示",font=font(23),fill="#b7ddcd")
    draw.text((30,58),"按最后确认的配方做一份三明治",font=font(35),fill="white")
    scene=Image.open(folder/data["frames"][index]["file"]).resize((752,564))
    image.paste(scene,(30,128));draw.text((810,130),title,font=font(32),fill="#e3bc80")
    y=210
    for who,txt in rows:
        draw.text((810,y),who,font=font(21),fill="#95cbb5");y+=36
        line=""
        for ch in txt:
            if draw.textlength(line+ch,font=font(25))>470:
                draw.text((810,y),line,font=font(25),fill="white");y+=36;line=""
            line+=ch
        draw.text((810,y),line,font=font(25),fill="white");y+=60
    draw.text((810,657),"AI2-THOR 实景帧 · Qwen API · 预设用户台词",font=font(19),fill="#aac0b6")
    raw=image.tobytes()
    for _ in range(seconds*12):p.stdin.write(raw)
p.stdin.close()
if p.wait():raise SystemExit("ffmpeg failed")
