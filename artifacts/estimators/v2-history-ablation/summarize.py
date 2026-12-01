"""Summarize matched v2 test episodes, weighting episodes within task, then tasks equally."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent / "encoder-comparison" / "resnet18"
SEEDS = (1729, 1730, 1731)
NAMES = ("baseline", "dilated", "bidirectional", "state-mlp", "transformer")
METRICS = ("all_queries", "queries", "all_steps")
expected = None
scores = {}
by_task = defaultdict(list)
for name in NAMES:
    folder = BASE if name == "baseline" else ROOT / "scores" / name
    runs = []
    for seed in SEEDS:
        with (folder / f"test-all-{seed}.csv").open() as f:
            rows = list(csv.DictReader(f))
        keys = [(r["task"], r["episode"], *(r[f"{m}_count"] for m in METRICS)) for r in rows]
        assert len(set((k[0], k[1]) for k in keys)) == len(rows) == 2040
        assert all(int(r["training_seed"]) == seed and r["arm"] == "all" for r in rows)
        if expected is None:
            expected = keys
        assert expected == keys
        history = json.loads((folder / f"all-{seed}.json").read_text())["history"]
        assert history[-1]["step"] == 1920
        best = min(history, key=lambda r: r["dev_mae_ms"])
        result = {"seed": seed, "dev": best["dev_mae_ms"], "selected_step": best["step"]}
        for metric in METRICS:
            errors = defaultdict(list)
            for r in rows:
                n = int(r[f"{metric}_count"])
                if n:
                    errors[r["task"]].append(12.5 * int(r[f"{metric}_abs_steps"]) / n)
            result[metric] = mean(mean(v) for v in errors.values())
            for task, values in errors.items():
                by_task[name, metric, task].append(mean(values))
        runs.append(result)
    scores[name] = runs

summary = {}
for name, runs in scores.items():
    gains = [b["all_queries"] - r["all_queries"] for b, r in zip(scores["baseline"], runs)]
    tasks = [k[2] for k in by_task if k[:2] == (name, "all_queries")]
    summary[name] = {
        **{k: mean(r[k] for r in runs) for k in ("dev", *METRICS)},
        "paired_gain_ms": gains,
        "tasks_improved": sum(mean(by_task[name, "all_queries", t]) <
                              mean(by_task["baseline", "all_queries", t]) for t in tasks),
        "seeds": runs,
    }
(ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
for name, r in summary.items():
    print(name, *(round(r[k], 2) for k in ("dev", *METRICS)), r["tasks_improved"],
          [round(x, 2) for x in r["paired_gain_ms"]])
