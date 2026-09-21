"""Strict paired comparison of clean and fixed-visual-lag evaluations."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return the two-sided Wilson score interval for a Bernoulli rate."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("successes and total must satisfy 0 <= successes <= total")
    if total == 0:
        return 0.0, 1.0
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half_width = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _validated_outcomes(run: Mapping[str, Any], label: str) -> tuple[list[int], list[bool]]:
    if run.get("condition") != label:
        raise ValueError(f"{label} manifest condition must be {label!r}")
    seeds = list(run.get("seeds", []))
    successes = list(run.get("successes", []))
    if not seeds or len(seeds) != len(successes):
        raise ValueError(f"{label} seeds and successes must be nonempty and have equal length")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError(f"{label} seed values must be integers")
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"{label} seed values must be unique")
    if any(not isinstance(success, bool) for success in successes):
        raise ValueError(f"{label} successes must contain booleans")
    episode_count = run.get("protocol", {}).get("episode_count")
    if episode_count != len(seeds):
        raise ValueError(
            f"{label} protocol episode_count {episode_count!r} does not equal outcome count {len(seeds)}"
        )
    episodes = run.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != len(seeds):
        raise ValueError(f"{label} episode records must match the outcome count")
    expected_records = [
        (index, seed, success)
        for index, (seed, success) in enumerate(zip(seeds, successes, strict=True))
    ]
    actual_records = [
        (record.get("episode_index"), record.get("seed"), record.get("success"))
        if isinstance(record, Mapping)
        else None
        for record in episodes
    ]
    if actual_records != expected_records:
        raise ValueError(f"{label} episode records do not match ordered seeds and outcomes")
    return seeds, successes


def _rate_summary(successes: Sequence[bool]) -> dict[str, Any]:
    count = sum(successes)
    total = len(successes)
    low, high = wilson_interval(count, total)
    return {
        "success_count": count,
        "episode_count": total,
        "success_rate": count / total,
        "success_rate_percent": 100 * count / total,
        "wilson_95": [low, high],
        "wilson_95_percent": [100 * low, 100 * high],
    }


def compare_runs(
    clean: Mapping[str, Any],
    lagged: Mapping[str, Any],
    *,
    clean_gate_successes: int = 10,
    degradation_threshold: float = 0.10,
) -> dict[str, Any]:
    """Validate protocol identity and compare ordered, seed-paired outcomes."""
    clean_protocol = dict(clean.get("protocol", {}))
    lagged_protocol = dict(lagged.get("protocol", {}))
    clean_lag = clean_protocol.pop("visual_lag_steps", None)
    lagged_lag = lagged_protocol.pop("visual_lag_steps", None)
    clean_lag_seconds = clean_protocol.pop("visual_lag_seconds", None)
    lagged_lag_seconds = lagged_protocol.pop("visual_lag_seconds", None)
    if clean_lag != 0:
        raise ValueError("clean run must use zero visual lag")
    if isinstance(lagged_lag, bool) or not isinstance(lagged_lag, int) or lagged_lag <= 0:
        raise ValueError("lagged run must use a positive visual lag")
    mismatches = {
        key: (clean_protocol.get(key), lagged_protocol.get(key))
        for key in sorted(clean_protocol.keys() | lagged_protocol.keys())
        if clean_protocol.get(key) != lagged_protocol.get(key)
    }
    if mismatches:
        detail = ", ".join(f"{key}={values!r}" for key, values in mismatches.items())
        raise ValueError(f"non-delay protocol mismatch: {detail}")
    fps = clean_protocol.get("fps")
    if clean_lag_seconds is not None and clean_lag_seconds != 0:
        raise ValueError("clean visual_lag_seconds must be zero")
    if lagged_lag_seconds is not None:
        if not isinstance(fps, (int, float)) or fps <= 0:
            raise ValueError("protocol fps must be positive when visual_lag_seconds is recorded")
        if not math.isclose(float(lagged_lag_seconds), lagged_lag / fps):
            raise ValueError("lagged visual_lag_seconds is inconsistent with steps and fps")

    clean_seeds, clean_successes = _validated_outcomes(clean, "clean")
    lagged_seeds, lagged_successes = _validated_outcomes(lagged, "lagged")
    if clean_seeds != lagged_seeds:
        raise ValueError("clean and lagged seed order must match exactly")

    clean_summary = _rate_summary(clean_successes)
    lagged_summary = _rate_summary(lagged_successes)
    clean_only = [
        seed
        for seed, clean_success, lagged_success in zip(
            clean_seeds, clean_successes, lagged_successes, strict=True
        )
        if clean_success and not lagged_success
    ]
    lagged_only = [
        seed
        for seed, clean_success, lagged_success in zip(
            clean_seeds, clean_successes, lagged_successes, strict=True
        )
        if lagged_success and not clean_success
    ]
    rate_change = lagged_summary["success_rate"] - clean_summary["success_rate"]
    return {
        "protocol": clean_protocol
        | {
            "clean_visual_lag_steps": 0,
            "lagged_visual_lag_steps": lagged_lag,
            "clean_visual_lag_seconds": clean_lag_seconds,
            "lagged_visual_lag_seconds": lagged_lag_seconds,
        },
        "clean": clean_summary,
        "lagged": lagged_summary,
        "absolute_change": rate_change,
        "absolute_change_percentage_points": 100 * rate_change,
        "paired": {
            "clean_only_success_seeds": clean_only,
            "lagged_only_success_seeds": lagged_only,
            "both_success_count": sum(a and b for a, b in zip(clean_successes, lagged_successes, strict=True)),
            "both_failure_count": sum(
                (not a) and (not b) for a, b in zip(clean_successes, lagged_successes, strict=True)
            ),
        },
        "clean_gate": {"required_successes": clean_gate_successes},
        "clean_gate_met": clean_summary["success_count"] >= clean_gate_successes,
        "degradation_threshold": degradation_threshold,
        "degradation_threshold_met": -rate_change >= degradation_threshold,
        "statistical_significance_claimed": False,
    }


def render_markdown(result: Mapping[str, Any]) -> str:
    clean = result["clean"]
    lagged = result["lagged"]
    return "\n".join(
        [
            "# Clean vs. fixed visual-lag comparison",
            "",
            f"- Clean: {clean['success_count']}/{clean['episode_count']} "
            f"({clean['success_rate_percent']:.1f}%; Wilson 95% CI "
            f"{clean['wilson_95_percent'][0]:.1f}%–{clean['wilson_95_percent'][1]:.1f}%)",
            f"- Lagged: {lagged['success_count']}/{lagged['episode_count']} "
            f"({lagged['success_rate_percent']:.1f}%; Wilson 95% CI "
            f"{lagged['wilson_95_percent'][0]:.1f}%–{lagged['wilson_95_percent'][1]:.1f}%)",
            f"- Absolute change: {result['absolute_change_percentage_points']:.1f} percentage points",
            f"- Clean gate met: {result['clean_gate_met']}",
            f"- Planned degradation threshold met: {result['degradation_threshold_met']}",
            f"- Clean-only success seeds: {result['paired']['clean_only_success_seeds']}",
            f"- Lagged-only success seeds: {result['paired']['lagged_only_success_seeds']}",
            "- Statistical significance claim: none",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--lagged", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    result = compare_runs(
        json.loads(args.clean.read_text()),
        json.loads(args.lagged.read_text()),
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2) + "\n")
    args.output_markdown.write_text(render_markdown(result))


if __name__ == "__main__":
    main()
