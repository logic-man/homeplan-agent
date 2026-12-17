from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
s=Path(__file__).resolve().parent
summary=json.loads((s/"summary.json").read_text())
plt.rcParams.update({"font.family":"WenQuanYi Zen Hei","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.unicode_minus":False,"savefig.facecolor":"white"})
fig,axes=plt.subplots(2,1,figsize=(9.6,6.6),constrained_layout=True)
labels={"pan":"双蛋留锅","plate-assisted":"双蛋同盘","cold":"冷餐和饮品","dinner":"分段热晚餐","single":"一句话热晚餐","pan-dinner":"留锅热晚餐"}
def display(ax,tag,series,title):
    d=summary[tag]; keys=list(d)
    xs=np.arange(len(keys))
    for i,(label,f1,f2,color) in enumerate(series):
        for j,l in enumerate(keys):
            x=xs[j]+(i-(len(series)-1)/2)*.32
            a=d[l][f1];b=d[l][f2]
            v=100*a/b if b else 0
            ax.bar(x,v,.28,color=color,label=label if j==0 else None)
            ax.text(x,v+2.4,f"{a}/{b}" if b else "—",ha="center",fontsize=8)
    ax.set_ylim(0,123);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel("百分比");ax.set_xticks(xs);ax.set_xticklabels([labels[k] for k in keys]);ax.grid(axis="y",alpha=.18);ax.set_axisbelow(True)
    ax.set_title(title,loc="left",fontweight="bold",fontsize=13);ax.legend(loc="upper right",frameon=False,ncol=2,fontsize=9)
display(axes[0],"transfer",[("整项任务达成","task_completed","n","#1c496d"),("食物子目标达成","food_met","food_total","#309488")],"A    三个厨房、两种布置种子，每项任务分配六次")
display(axes[1],"instrumented",[("已提交技能步骤完成","steps_ok","planned","#ad6036"),("整项任务达成","task_completed","n","#1c496d")],"B    独立种子下的执行追踪，每项任务分配三次")
fig.savefig(s/"meal-metrics.png",dpi=190,bbox_inches="tight")
