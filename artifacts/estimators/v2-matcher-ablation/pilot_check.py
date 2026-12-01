import csv
import sys
from collections import defaultdict

import numpy as np

seed = sys.argv[1]
q = np.load("scores/queries.npz")
post = q["t"] >= 34
print("revisit frac (post)", q["revisit"][post].mean().round(3), "n", int(q["revisit"][post].sum()))
H = {"door-close-v3", "door-lock-v3", "door-open-v3", "door-unlock-v3", "window-close-v3", "window-open-v3"}


def tm(path, tasks=None):
    bt = defaultdict(list)
    for r in csv.DictReader(open(path)):
        n = int(r["queries_count"])
        if n and (tasks is None or r["task"] in tasks):
            bt[r["task"]].append(12.5 * int(r["queries_abs_steps"]) / n)
    return np.mean([np.mean(v) for v in bt.values()])


for n in ["M0-current", "M1-concat", "M2-deep", "M3-cosine", "M4-bilinear", "M5-spatial", "M6-contextual"]:
    a, h = f"scores/{n}/test-all-{seed}.csv", f"scores/{n}/test-heldout-{seed}.csv"
    print(f"{n:14s} all-arm post {tm(a):6.2f}   6 held-out tasks: all-arm {tm(a, H):6.2f}  heldout-arm {tm(h, H):6.2f}")
