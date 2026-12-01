import collections
import glob
import json
import statistics as st

s = json.load(open("summary.json"))
arms = ["none", "fixed", "oracle", "original", "bidir-m0", "bidir-m6"]
tasks = s["tasks"]
print("success by baseline, mean over 6 tasks (%)")
for b in ["0", "50", "100", "150", "200"]:
    cells = [f"{a}={100 * st.mean(tasks[t]['success_by_baseline'][a][b] for t in tasks):5.1f}" for a in arms]
    print(" ", b.rjust(3), "ms", " ".join(cells))
print("control-time age MAE (ms):", {a: round(st.mean(tasks[t]["age_mae_ms"][a] for t in tasks), 1) for a in arms})
first, later = collections.defaultdict(list), collections.defaultdict(list)
for f in glob.glob("episodes/*-150-*.json"):
    r = json.load(open(f))
    q = r["queries"]
    first[r["arm"]].append(q[0][2])
    later[r["arm"]] += [x[2] - x[1] for x in q[1:4]]
print("150 ms: mean shift at step 0 (true age 12):", {a: round(st.mean(v), 1) for a, v in first.items()})
print("150 ms: mean shift minus age, decisions 1-3:", {a: round(st.mean(v), 1) for a, v in later.items()})
print("episodes with a repeated frame:", s["episodes_with_a_repeated_frame"])
