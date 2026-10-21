"""Strict paired comparison for single-camera MetaWorld manifests."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .protocol import Condition, SCORING_SEEDS


def wilson_interval(
    successes: int, total: int, z: float = 1.959963984540054
) -> tuple[float, float]:
    """Return a two-sided Wilson score interval for a Bernoulli rate."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError("successes and total must satisfy 0 <= successes <= total")
    if total == 0:
        return 0.0, 1.0
    rate = successes / total
    denominator = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denominator
    half_width = (
        z
        * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, center - half_width), min(1.0, center + half_width)


def _index_manifests(
    manifests: Sequence[Mapping[str, Any]], condition: Condition
) -> dict[int, Mapping[str, Any]]:
    if len(manifests) != len(SCORING_SEEDS):
        raise ValueError(
            f"{condition.value} must contain the exact scoring seeds 1000 through 1009"
        )
    if any(manifest.get("condition") != condition.value for manifest in manifests):
        raise ValueError(f"all manifests must belong to {condition.value}")
    seeds = [manifest.get("seed") for manifest in manifests]
    if (
        any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds)
        or len(set(seeds)) != len(seeds)
        or tuple(sorted(seeds)) != SCORING_SEEDS
    ):
        raise ValueError(
            f"{condition.value} must contain the exact scoring seeds 1000 through 1009"
        )
    return {manifest["seed"]: manifest for manifest in manifests}


def _shared_protocol(protocol: Mapping[str, Any]) -> dict[str, Any]:
    excluded = {"condition", "empty_cameras", "expected_visual_inputs"}
    return {key: value for key, value in protocol.items() if key not in excluded}


def _condition_summary(
    by_seed: Mapping[int, Mapping[str, Any]], condition: Condition
) -> dict[str, Any]:
    ordered = [by_seed[seed] for seed in SCORING_SEEDS]
    completed = [manifest for manifest in ordered if manifest.get("execution_succeeded") is True]
    all_succeeded = len(completed) == len(ordered)

    visuals = [
        manifest.get("actual_visual_inputs")
        for manifest in ordered
        if manifest.get("actual_visual_inputs") is not None
    ]
    actual_visual: dict[str, int] | None = None
    if visuals:
        if any(visual != visuals[0] for visual in visuals):
            raise ValueError(f"{condition.value} manifests disagree about actual visual inputs")
        actual_visual = dict(visuals[0])

    expected_visual = (
        {"real": 1, "masked_placeholders": 2, "total": 3}
        if condition is Condition.PADDED_2
        else {"real": 1, "masked_placeholders": 0, "total": 1}
    )
    if actual_visual is not None and actual_visual != expected_visual:
        raise ValueError(
            f"{condition.value} actual visual inputs {actual_visual!r} "
            f"do not match {expected_visual!r}"
        )

    errors = [
        {"seed": manifest["seed"], **dict(error)}
        for manifest in ordered
        for error in manifest.get("errors", [])
    ]
    warnings = [
        {"seed": manifest["seed"], "message": warning}
        for manifest in ordered
        for warning in manifest.get("warnings", [])
    ]
    base: dict[str, Any] = {
        "execution_succeeded": all_succeeded,
        "completed_episodes": len(completed),
        "failed_episodes": len(ordered) - len(completed),
        "actual_visual_inputs": actual_visual,
        "metrics_available": all_succeeded,
        "errors": errors,
        "warnings": warnings,
    }
    if not all_succeeded:
        return base | {
            "success_count": None,
            "episode_count": None,
            "success_rate": None,
            "wilson_95": None,
            "mean_return": None,
            "mean_inference_latency_ms": None,
            "mean_cold_inference_latency_ms": None,
            "mean_steady_state_inference_latency_ms": None,
        }

    successes = [manifest.get("success") for manifest in ordered]
    if any(not isinstance(value, bool) for value in successes):
        raise ValueError(f"{condition.value} successful manifests require boolean outcomes")
    returns = [manifest.get("return") for manifest in ordered]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in returns
    ):
        raise ValueError(f"{condition.value} successful manifests require finite returns")

    weighted_latency = 0.0
    latency_count = 0
    cold_latencies: list[float] = []
    weighted_steady_latency = 0.0
    steady_latency_count = 0
    for manifest in ordered:
        summary = manifest.get("inference_latency_ms")
        if not isinstance(summary, Mapping):
            raise ValueError(f"{condition.value} is missing a latency summary")
        count = summary.get("count")
        mean = summary.get("mean_ms")
        cold = summary.get("cold_first_ms")
        steady = summary.get("steady_state_mean_ms")
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or count <= 0
            or isinstance(mean, bool)
            or not isinstance(mean, (int, float))
            or not math.isfinite(float(mean))
            or isinstance(cold, bool)
            or not isinstance(cold, (int, float))
            or not math.isfinite(float(cold))
            or (
                count > 1
                and (
                    isinstance(steady, bool)
                    or not isinstance(steady, (int, float))
                    or not math.isfinite(float(steady))
                )
            )
        ):
            raise ValueError(f"{condition.value} has an invalid latency summary")
        weighted_latency += count * float(mean)
        latency_count += count
        cold_latencies.append(float(cold))
        if count > 1:
            weighted_steady_latency += (count - 1) * float(steady)
            steady_latency_count += count - 1

    success_count = sum(successes)
    low, high = wilson_interval(success_count, len(successes))
    return base | {
        "success_count": success_count,
        "episode_count": len(successes),
        "success_rate": success_count / len(successes),
        "wilson_95": [low, high],
        "mean_return": statistics.fmean(float(value) for value in returns),
        "mean_inference_latency_ms": weighted_latency / latency_count,
        "mean_cold_inference_latency_ms": statistics.fmean(cold_latencies),
        "mean_steady_state_inference_latency_ms": (
            weighted_steady_latency / steady_latency_count
            if steady_latency_count
            else None
        ),
    }


def compare_conditions(
    padded: Sequence[Mapping[str, Any]],
    no_padding: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Validate and compare ten independently seeded episodes per condition."""
    padded_by_seed = _index_manifests(padded, Condition.PADDED_2)
    unpadded_by_seed = _index_manifests(no_padding, Condition.NO_PADDING)
    paired: list[dict[str, Any]] = []
    for seed in SCORING_SEEDS:
        padded_manifest = padded_by_seed[seed]
        unpadded_manifest = unpadded_by_seed[seed]
        padded_protocol = padded_manifest.get("protocol")
        unpadded_protocol = unpadded_manifest.get("protocol")
        if not isinstance(padded_protocol, Mapping) or not isinstance(
            unpadded_protocol, Mapping
        ):
            raise ValueError(f"missing protocol for seed {seed}")
        if _shared_protocol(padded_protocol) != _shared_protocol(unpadded_protocol):
            raise ValueError(f"non-intervention protocol fields differ for seed {seed}")

        padded_initial = padded_manifest.get("initial_observation")
        unpadded_initial = unpadded_manifest.get("initial_observation")
        pairing_available = isinstance(padded_initial, Mapping) and isinstance(
            unpadded_initial, Mapping
        )
        hashes_match: bool | None = None
        paired_initial: dict[str, Any] | None = None
        if pairing_available:
            if padded_initial != unpadded_initial:
                raise ValueError(f"initial observation hashes differ for seed {seed}")
            if set(padded_initial) != {"image_sha256", "state_sha256"}:
                raise ValueError(f"invalid initial observation hashes for seed {seed}")
            hashes_match = True
            paired_initial = dict(padded_initial)
        elif padded_manifest.get("execution_succeeded") and unpadded_manifest.get(
            "execution_succeeded"
        ):
            raise ValueError(f"invalid initial observation hashes for seed {seed}")

        paired.append(
            {
                "seed": seed,
                "pairing_available": pairing_available,
                "initial_hashes_match": hashes_match,
                "initial_observation": paired_initial,
                "padded_2": {
                    "execution_succeeded": padded_manifest.get("execution_succeeded"),
                    "success": padded_manifest.get("success"),
                    "return": padded_manifest.get("return"),
                    "mean_inference_latency_ms": (
                        padded_manifest.get("inference_latency_ms") or {}
                    ).get("mean_ms"),
                    "video_path": padded_manifest.get("video_path"),
                },
                "no_padding": {
                    "execution_succeeded": unpadded_manifest.get("execution_succeeded"),
                    "success": unpadded_manifest.get("success"),
                    "return": unpadded_manifest.get("return"),
                    "mean_inference_latency_ms": (
                        unpadded_manifest.get("inference_latency_ms") or {}
                    ).get("mean_ms"),
                    "video_path": unpadded_manifest.get("video_path"),
                },
            }
        )

    padded_summary = _condition_summary(padded_by_seed, Condition.PADDED_2)
    unpadded_summary = _condition_summary(unpadded_by_seed, Condition.NO_PADDING)
    metrics_available = (
        padded_summary["metrics_available"] and unpadded_summary["metrics_available"]
    )
    differences = {
        "success_rate": None,
        "mean_return": None,
        "mean_inference_latency_ms": None,
        "mean_cold_inference_latency_ms": None,
        "mean_steady_state_inference_latency_ms": None,
    }
    if metrics_available:
        for field in differences:
            differences[field] = unpadded_summary[field] - padded_summary[field]

    return {
        "schema_version": 1,
        "comparison_valid": True,
        "seeds": list(SCORING_SEEDS),
        "intervention": {"field": "policy.empty_cameras", "padded_2": 2, "no_padding": 0},
        "conditions": {
            "padded_2": padded_summary,
            "no_padding": unpadded_summary,
        },
        "no_padding_minus_padded_2": differences,
        "paired_episodes": paired,
        "statistical_significance_claimed": False,
    }


def _condition_markdown(name: str, summary: Mapping[str, Any]) -> list[str]:
    if not summary["metrics_available"]:
        return [
            f"- **{name}**: metrics unavailable "
            f"({summary['completed_episodes']}/10 episodes executed without error)",
        ]
    low, high = summary["wilson_95"]
    return [
        f"- **{name}**: {summary['success_count']}/10 success "
        f"({100 * summary['success_rate']:.1f}%; Wilson 95% CI "
        f"{100 * low:.1f}%–{100 * high:.1f}%), mean return "
        f"{summary['mean_return']:.3f}, mean inference latency "
        f"{summary['mean_inference_latency_ms']:.3f} ms "
        f"(cold {summary['mean_cold_inference_latency_ms']:.3f} ms, "
        f"steady {summary['mean_steady_state_inference_latency_ms']:.3f} ms)",
    ]


def render_markdown(result: Mapping[str, Any]) -> str:
    """Render compact aggregate and paired evidence without significance claims."""
    lines = ["# Single-camera MetaWorld comparison", ""]
    lines.extend(_condition_markdown("padded_2", result["conditions"]["padded_2"]))
    lines.extend(_condition_markdown("no_padding", result["conditions"]["no_padding"]))
    lines.extend(
        [
            "- Statistical significance claim: none (10 episodes per condition)",
            "",
            "| Seed | Padded executed | Padded success | No-padding executed | No-padding success | Initial hashes match |",
            "| ---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in result["paired_episodes"]:
        lines.append(
            f"| {row['seed']} | {row['padded_2']['execution_succeeded']} | "
            f"{row['padded_2']['success']} | {row['no_padding']['execution_succeeded']} | "
            f"{row['no_padding']['success']} | {row['initial_hashes_match']} |"
        )
    return "\n".join(lines) + "\n"


def _read_many(paths: Sequence[Path]) -> list[dict[str, Any]]:
    return [json.loads(path.read_text()) for path in paths]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--padded", type=Path, nargs="+", required=True)
    parser.add_argument("--no-padding", type=Path, nargs="+", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-markdown", type=Path, required=True)
    args = parser.parse_args()

    result = compare_conditions(_read_many(args.padded), _read_many(args.no_padding))
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    args.output_markdown.parent.mkdir(parents=True, exist_ok=True)
    args.output_markdown.write_text(render_markdown(result))


if __name__ == "__main__":
    main()
