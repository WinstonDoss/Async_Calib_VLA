"""Plot paired differences in mean policy-query error on the 34-task benchmark."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
summary = json.loads((root / "summary-all.json").read_text())
rows = [(task[:-3], group["all_queries"]["siglip_ms"] - group["all_queries"]["resnet18_ms"])
        for task, group in summary.items() if task.endswith("-v3")]
rows.sort(key=lambda item: item[1])
fig, ax = plt.subplots(figsize=(8, 10))
fig.subplots_adjust(left=.32, right=.91, top=.90, bottom=.09)
fig.suptitle("How the encoder changes delay error by task", x=.04, y=.98, ha="left", fontsize=17)
fig.text(.04,.943,"Held-out v2 policy decisions, including startup · mean over three training seeds", fontsize=10)
ax.barh(range(len(rows)), [v for _,v in rows], color=["#117766" if v < 0 else "#ac5d23" for _,v in rows], height=.66)
ax.set_yticks(range(len(rows)), [t.replace("-"," ") for t,_ in rows], fontsize=9)
ax.invert_yaxis()
ax.axvline(0,color="#333333",linewidth=1)
ax.set_axisbelow(True)
ax.grid(axis="x",color="#eeeeee")
ax.set_xlabel("SigLIP minus ResNet mean absolute error (ms)\nNegative values favor SigLIP. Positive values favor ResNet.")
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
fig.savefig(root / "task-differences.png", dpi=150)
