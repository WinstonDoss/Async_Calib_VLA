"""Summarize the matcher ablation: episodes weighted equally within task, tasks equally, then seeds.

Run from v2-matcher-ablation: python summarize.py scores
"""
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

NAMES = ("M0-current", "M1-concat", "M2-deep", "M3-cosine", "M4-bilinear", "M5-spatial", "M6-contextual")
ARMS = ("all", "heldout")
HELDOUT = {"door-close-v3", "door-lock-v3", "door-open-v3", "door-unlock-v3", "window-close-v3", "window-open-v3"}
MAX_DELAY = 34

ROOT = Path(__file__).resolve().parent
SCORES = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "scores"
ARCHIVE = ROOT.parent / "v2-history-ablation" / "scores" / "bidirectional"
SEEDS = tuple(int(s) for s in os.environ.get("SEEDS", "1729,1730,1731").split(","))
MS = 12.5
CSV_METRICS = ("queries", "all_queries", "all_steps")
queries = np.load(SCORES / "queries.npz")
POST = queries["t"] >= MAX_DELAY
TASK = queries["task"]


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def task_mean(rows_or_values, tasks):
    by_task = defaultdict(list)
    for task, value in rows_or_values:
        if task in tasks:
            by_task[task].append(value)
    return float(np.mean([np.mean(v) for v in by_task.values()])), by_task


def calibration(logits, age):
    logp = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    nll = float(-logp[np.arange(len(age)), age].mean())
    prob = np.exp(logp)
    conf, pred = prob.max(1), prob.argmax(1)
    hit = pred == age
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(conf[bins == b].mean() - hit[bins == b].mean()) * (bins == b).mean()
              for b in range(15) if (bins == b).any())
    return nll, float(ece)


def strata(err, keep):
    speed = queries["speed"]
    cuts = np.quantile(speed[keep], [1 / 3, 2 / 3])
    groups = {"slow": speed <= cuts[0], "medium": (speed > cuts[0]) & (speed <= cuts[1]),
              "fast": speed > cuts[1], "revisit": queries["revisit"],
              "no_revisit": ~queries["revisit"]}
    out = {k: {"queries": int((g & keep).sum()), "pooled_mae_ms": float(err[g & keep].mean() * MS)}
           for k, g in groups.items()}
    out["speed_cuts_m_per_step"] = cuts.tolist()
    return out


ALL_TASKS = set(TASK.tolist())
SPLITS = {"all": {"in_distribution": ALL_TASKS, "heldout_tasks": HELDOUT},
          "heldout": {"unseen": HELDOUT, "seen": ALL_TASKS - HELDOUT}}

runs = defaultdict(list)
per_task = defaultdict(list)
for arm in ARMS:
    for name in NAMES:
        folder = SCORES / name
        for seed in SEEDS:
            rows = csv_rows(folder / f"test-{arm}-{seed}.csv")
            assert len(rows) == 2040 and all(r["arm"] == arm and int(r["training_seed"]) == seed for r in rows)
            if arm == "all" and name == "M0-current" and (ARCHIVE / f"test-all-{seed}.csv").exists():
                old = csv_rows(ARCHIVE / f"test-all-{seed}.csv")
                assert all(a[k] == b[k] for a, b in zip(rows, old) for k in a), "M0 does not reproduce archive"
            history = json.loads((folder / f"{arm}-{seed}.json").read_text())["history"]
            best = min(history, key=lambda r: r["dev_mae_ms"])
            saved = np.load(folder / f"logits-{arm}-{seed}.npz")
            assert np.array_equal(saved["ep"], queries["ep"]) and np.array_equal(saved["t"], queries["t"])
            logits, age = saved["logits"].astype(np.float64), saved["age"]
            err = np.abs(logits.argmax(1) - age)
            result = {"seed": seed, "dev_mae_ms": best["dev_mae_ms"], "selected_step": best["step"]}
            for split, tasks in SPLITS[arm].items():
                part = {}
                for metric in CSV_METRICS:
                    pairs = [(r["task"], MS * int(r[f"{metric}_abs_steps"]) / int(r[f"{metric}_count"]))
                             for r in rows if int(r[f"{metric}_count"])]
                    part[f"{metric}_mae_ms"], by_task = task_mean(pairs, tasks)
                    for task, values in by_task.items():
                        per_task[arm, name, metric, task].append(np.mean(values))
                keep = POST & np.isin(TASK, list(tasks))
                ep = queries["ep"][keep]
                for label, values in (("logit_mae_ms", err * MS), ("exact", err == 0),
                                      ("within_1", err <= 1), ("within_2", err <= 2)):
                    grouped = defaultdict(list)
                    for e, task, v in zip(ep, TASK[keep], values[keep]):
                        grouped[task, e].append(v)
                    part[label] = task_mean(((k[0], np.mean(v)) for k, v in grouped.items()), tasks)[0]
                part["nll"], part["ece"] = calibration(logits[keep], age[keep])
                part["strata"] = strata(err, keep)
                result[split] = part
            runs[arm, name].append(result)


def average(values):
    if isinstance(values[0], dict):
        return {k: average([v[k] for v in values]) for k in values[0] if k != "seed"}
    if isinstance(values[0], list):
        return [average(list(v)) for v in zip(*values)]
    return float(np.mean(values))


summary = {}
for (arm, name), seeds in runs.items():
    entry = average(seeds)
    base = runs[arm, "M0-current"]
    entry["paired_gain_post_queries_ms"] = [
        b[s]["queries_mae_ms"] - r[s]["queries_mae_ms"]
        for b, r in zip(base, seeds) for s in list(SPLITS[arm])[:1]]
    metric_tasks = [k[3] for k in per_task if k[:3] == (arm, name, "queries")]
    entry["tasks_improved_post_queries"] = int(sum(
        np.mean(per_task[arm, name, "queries", t]) < np.mean(per_task[arm, "M0-current", "queries", t])
        for t in metric_tasks))
    entry["seeds"] = seeds
    summary.setdefault(arm, {})[name] = entry
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

for arm, split in (("all", "in_distribution"), ("heldout", "unseen")):
    print(arm, split)
    for name, e in summary[arm].items():
        s = e[split]
        print(f"  {name:14s} dev {e['dev_mae_ms']:6.2f}  post {s['queries_mae_ms']:6.2f}  "
              f"allq {s['all_queries_mae_ms']:6.2f}  +-1 {s['within_1']:.3f}  +-2 {s['within_2']:.3f}  "
              f"nll {s['nll']:.3f}  ece {s['ece']:.3f}  gain {np.round(e['paired_gain_post_queries_ms'], 2)}")
