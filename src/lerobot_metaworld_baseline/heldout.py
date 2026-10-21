"""Fixed held-out assignments and verdicts independent of task selection data."""
from __future__ import annotations

import json
from pathlib import Path
import statistics

from .compare import wilson_interval

HELDOUT_SEEDS = tuple(range(2000, 2030))
TASK_CADENCES = (("drawer-close-v3", 10), ("button-press-topdown-v3", 50))
MIN_SUCCESSES = 28


def seed_preflight(root: Path):
    """Check all previous Meta-World protocols before reserving held-out seeds."""
    records = []
    used = set()
    for path in sorted(root.rglob("protocol.json")):
        value = json.loads(path.read_text())
        seeds = set(value.get("seeds", []))
        if type(value.get("seed")) is int:
            seeds.add(value["seed"])
        used.update(seeds)
        records.append({"path": str(path), "seeds": sorted(seeds)})
    overlap = sorted(used.intersection(HELDOUT_SEEDS))
    if overlap:
        raise ValueError(f"held-out seeds already appear in prior protocols: {overlap}")
    return {"requested_seeds": list(HELDOUT_SEEDS), "historical_seeds": sorted(used),
            "overlap": overlap, "protocols_checked": records, "fresh_seeds_verified": True}


def heldout_verdict(successes, valid_episodes):
    if not 0 <= successes <= valid_episodes <= len(HELDOUT_SEEDS):
        raise ValueError("invalid held-out success/episode counts")
    if valid_episodes != len(HELDOUT_SEEDS):
        return "incomplete"
    return "confirmed" if successes >= MIN_SUCCESSES else "below_threshold"


def summarize_task(task, k, episodes):
    assert (task, k) in TASK_CADENCES
    assert [record["seed"] for record in episodes] == list(HELDOUT_SEEDS)
    valid = [record for record in episodes if record["execution_succeeded"]]
    successes = sum(record["success"] for record in valid)
    complete = len(valid) == len(HELDOUT_SEEDS)
    row = {"task": task, "k": k, "episodes": episodes, "episode_count": len(HELDOUT_SEEDS),
           "valid_episode_count": len(valid), "execution_errors": len(episodes)-len(valid),
           "metrics_available": complete, "observed_success_count": successes,
           "success_count": successes if complete else None,
           "success_rate": successes/len(episodes) if complete else None,
           "verdict": heldout_verdict(successes, len(valid)),
           "failure_seeds": [e["seed"] for e in valid if not e["success"]],
           "error_seeds": [e["seed"] for e in episodes if not e["execution_succeeded"]]}
    if complete:
        latencies = [value for e in episodes for value in e["latency_ms"]]
        steady = [value for e in episodes for value in e["latency_ms"][1:]]
        row.update(wilson_95=wilson_interval(successes, len(episodes)),
                   mean_return=statistics.fmean(e["return"] for e in episodes),
                   episode_lengths=[e["episode_length"] for e in episodes],
                   mean_episode_length=statistics.fmean(e["episode_length"] for e in episodes),
                   mean_model_calls=statistics.fmean(e["model_calls"] for e in episodes),
                   total_model_calls=sum(e["model_calls"] for e in episodes),
                   mean_latency_ms=statistics.fmean(latencies),
                   mean_cold_latency_ms=statistics.fmean(e["latency_ms"][0] for e in episodes),
                   mean_steady_latency_ms=statistics.fmean(steady) if steady else None,
                   mean_inference_seconds=statistics.fmean(e["total_inference_seconds"] for e in episodes),
                   mean_controller_wall_seconds=statistics.fmean(e["controller_wall_seconds"] for e in episodes))
    return row
