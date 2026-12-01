"""Summarize paired closed-loop success. Run from v2-success-ablation after all workers finish."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiment import ARMS, BASELINES, HELDOUT, SEEDS, SEEN, TASKS, read

BASE = Path(__file__).resolve().parent
MS = 12.5
PAIRS = [("bidir-m6", "bidir-m0"), ("bidir-m6", "original"), ("bidir-m0", "original"),
         ("bidir-m6", "none"), ("bidir-m6", "fixed"), ("oracle", "none"), ("oracle", "bidir-m6")]
GROUPS = {"seen": SEEN, "heldout": HELDOUT, "all": TASKS}


def main():
    stamp = None
    repeats = 0
    rows = []
    success = np.zeros((len(TASKS), len(SEEDS), len(BASELINES), len(ARMS)))
    error = np.full_like(success, np.nan)
    for i, task in enumerate(TASKS):
        for j, seed in enumerate(SEEDS):
            for b, base in enumerate(BASELINES):
                scenes = set()  # the idle warm-up lasts `baseline` steps, so scenes differ across baselines
                for a, arm in enumerate(ARMS):
                    r = read(BASE / "episodes" / f"{task}-{seed}-{base}-{arm}.json")
                    stamp = stamp or r["protocol_sha256"]
                    assert r["protocol_sha256"] == stamp
                    # A frozen renderer repeats at nearly every decision. One isolated repeat means the scene
                    # rendered identically at two capture times; it is counted and reported, not dropped.
                    assert r["repeated_frames"] <= 2, (task, seed, base, arm)
                    repeats += bool(r["repeated_frames"])
                    scenes.add(r["initial_scene"])
                    q = np.array(r["queries"])
                    success[i, j, b, a] = r["success"]
                    error[i, j, b, a] = MS * np.abs(q[:, 2] - q[:, 1]).mean()
                    rows.append(dict(task=task, seed=seed, baseline_ms=base, arm=arm, success=int(r["success"]),
                                     steps=r["steps"], age_mae_ms=round(float(error[i, j, b, a]), 3)))
                assert len(scenes) == 1, (task, seed, base)  # all six controllers started from one scene

    def rate(idx, arm, s=success):
        return float(s[idx][..., ARMS.index(arm)].mean())

    summary = {"episodes": len(rows), "episodes_with_a_repeated_frame": repeats, "tasks": {}, "groups": {}, "pairs": {}}
    for i, task in enumerate(TASKS):
        summary["tasks"][task] = {
            "group": "heldout" if task in HELDOUT else "seen",
            "success": {arm: rate(np.s_[i], arm) for arm in ARMS},
            "success_by_baseline": {arm: {str(b): float(success[i, :, k, ARMS.index(arm)].mean())
                                          for k, b in enumerate(BASELINES)} for arm in ARMS},
            "age_mae_ms": {arm: float(error[i, ..., ARMS.index(arm)].mean()) for arm in ARMS},
        }
    rng = np.random.default_rng(20261130)
    boot = rng.integers(0, len(SEEDS), size=(20000, len(SEEDS)))
    for name, tasks in GROUPS.items():
        idx = [TASKS.index(t) for t in tasks]
        part = success[idx]
        summary["groups"][name] = {arm: float(part[..., ARMS.index(arm)].mean()) for arm in ARMS}
        for a, b in PAIRS:
            diff = part[..., ARMS.index(a)] - part[..., ARMS.index(b)]  # task, seed, baseline
            per_seed = diff.mean(axis=(0, 2))
            draws = per_seed[boot].mean(1)
            summary["pairs"].setdefault(name, {})[f"{a} - {b}"] = {
                "difference_pp": 100 * float(per_seed.mean()),
                "ci95_pp": [100 * float(x) for x in np.percentile(draws, [2.5, 97.5])],
                "only_a": int((diff > 0).sum()), "only_b": int((diff < 0).sum())}
    (BASE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (BASE / "paired-rollouts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("success rate (%)", " ".join(f"{a:>9s}" for a in ARMS))
    for task, v in summary["tasks"].items():
        print(f"{task:26s}", " ".join(f"{100 * v['success'][a]:9.1f}" for a in ARMS))
    for name, v in summary["groups"].items():
        print(f"{'mean ' + name:26s}", " ".join(f"{100 * v[a]:9.1f}" for a in ARMS))
    for name, pairs in summary["pairs"].items():
        for k, v in pairs.items():
            print(name, k, round(v["difference_pp"], 1), [round(x, 1) for x in v["ci95_pp"]], v["only_a"], v["only_b"])


if __name__ == "__main__":
    main()
