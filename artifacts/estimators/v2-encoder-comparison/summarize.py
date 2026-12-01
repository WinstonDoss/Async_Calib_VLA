"""Aggregate the paired per-episode CSVs exported from the two v2 experiments."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (1729, 1730, 1731)
METRICS = ("queries", "all_queries", "steps", "all_steps")


def load(folder, arm, seed):
    with (ROOT / folder / f"test-{arm}-{seed}.csv").open() as src:
        records = list(csv.DictReader(src))
    if arm == "button":
        records = [r for r in records if r["task"] == "button-press-topdown-v3"]
    out = {(r["task"], r["episode"]): r for r in records}
    assert len(out) == len(records)
    return out


def score(pairs, metric, encoder):
    # Average queries within an episode, episodes within a task, then tasks.
    tasks = {}
    for p in pairs:
        row = p[encoder]
        n = int(row[f"{metric}_count"])
        if n:
            tasks.setdefault(row["task"], []).append(12.5 * int(row[f"{metric}_abs_steps"]) / n)
    return mean(mean(x) for x in tasks.values())


def compare(arm):
    paired = {}
    for seed in SEEDS:
        a, b = [load(folder, arm, seed) for folder in ("resnet18", "siglip-mw")]
        assert a.keys() == b.keys()
        check = ["task", "episode", "position", "k", "baseline", "success", "length",
                 *(f"{m}_count" for m in METRICS)]
        for k in a:
            assert all(a[k][c] == b[k][c] for c in check)
        paired[seed] = [(a[k], b[k]) for k in a]
    ref = paired[SEEDS[0]]
    assert len(ref) == (60 if arm == "button" else 2040)
    conditions = {"overall": lambda r: True}
    for k in (16, 24, 32):
        conditions[f"cadence_{k}"] = lambda r, k=k: int(r["k"]) == k
    for task in sorted({r["task"] for r, _ in ref}):
        conditions[task] = lambda r, task=task: r["task"] == task
    out = {}
    for name, keep in conditions.items():
        sub = {s: [p for p in rows if keep(p[0])] for s, rows in paired.items()}
        out[name] = {}
        for metric in METRICS:
            rows = [p[0] for p in sub[SEEDS[0]] if int(p[0][f"{metric}_count"])]
            if not rows:
                continue
            values = [[score(sub[s], metric, i) for s in SEEDS] for i in (0, 1)]
            out[name][metric] = dict(tasks=len({r["task"] for r in rows}), episodes=len(rows),
                                     observations=sum(int(r[f"{metric}_count"]) for r in rows),
                                     resnet18_ms=mean(values[0]), siglip_ms=mean(values[1]),
                                     by_seed_ms=dict(resnet18=values[0], siglip=values[1]))
    return out


if __name__ == "__main__":
    import sys
    arm = sys.argv[1]
    (ROOT / f"summary-{arm}.json").write_text(json.dumps(compare(arm), indent=2) + "\n")
