"""Plot the per-task held-out query errors exported by report_scores.py."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

root=Path(__file__).resolve().parent
with (root/"tasks.csv").open() as f:
    rows=sorted(csv.DictReader(f),key=lambda r:float(r["button"])-float(r["all"]),reverse=True)
fig,ax=plt.subplots(figsize=(8.8,10.7))
positions=list(range(len(rows)))
colors=("#9b481e","#15598a")
for y,r in zip(positions,rows):
    x1,x2=map(float,(r["button"],r["all"]))
    ax.plot((x1,x2),(y,y),color="#b7c2c8",lw=2,zorder=1)
    if r["task"] in ("button-press-topdown-v3","faucet-open-v3"):
        ax.axhspan(y-.45,y+.45,color="#eaf3f5",zorder=0)
ax.scatter([float(r["button"]) for r in rows],positions,color=colors[0],marker="s",s=23,label="Button specialist",zorder=2)
ax.scatter([float(r["all"]) for r in rows],positions,color=colors[1],marker="o",s=28,label="34-task matcher",zorder=3)
ax.set_yticks(positions,[r["task"].removesuffix("-v3") for r in rows],fontsize=9)
ax.set_ylim(len(rows)-.45,-.55)
ax.set_xlim(left=0)
ax.grid(axis="x",color="#d7e0e3",lw=.7)
ax.set_axisbelow(True)
ax.spines[["top","right","left"]].set_visible(False)
ax.tick_params(axis="y",length=0)
ax.xaxis.set_major_locator(MaxNLocator(7))
ax.set_xlabel("Mean absolute image-age error (ms) · lower is better",labelpad=9)
fig.subplots_adjust(left=.30,right=.97,top=.89,bottom=.07)
fig.text(.04,.97,"Does multi-task training improve delay estimation?",fontsize=18,fontweight="bold")
fig.text(.04,.944,"Held-out v2 policy decisions including startup · equal episode weights · three training seeds",fontsize=10)
ax.legend(loc="lower left",bbox_to_anchor=(0,1.005),frameon=False,ncol=2,fontsize=9)
fig.savefig(root/"task-comparison.png",dpi=160,bbox_inches="tight",pad_inches=.24)
