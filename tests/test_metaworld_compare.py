from __future__ import annotations

import math

import pytest

from lerobot_metaworld_baseline.compare import (
    compare_conditions,
    render_markdown,
    wilson_interval,
)
from lerobot_metaworld_baseline.manifest import build_episode_manifest
from lerobot_metaworld_baseline.protocol import SCORING_SEEDS, episode_protocol


def _manifest(
    condition: str,
    seed: int,
    *,
    success: bool,
    episode_return: float,
    latency_ms: float,
    failed: bool = False,
) -> dict:
    placeholders = 2 if condition == "padded_2" else 0
    audit = {
        "schema_version": 1,
        "condition": condition,
        "seed": seed,
        "runtime": {
            "cuda_available": True,
            "cuda_device_name": "Test CUDA Device",
        },
        "reset_events": [
            {
                "seed": seed,
                "initial_image_sha256": f"image-{seed}",
                "initial_state_sha256": f"state-{seed}",
            }
        ],
        "model_calls": [
            {
                "contract_valid": True,
                "visual_inputs": {
                    "real": 1,
                    "masked_placeholders": placeholders,
                    "total": 1 + placeholders,
                },
                "latency_ms": latency_ms + 2.0,
                "devices": {
                    "policy_parameter": "cuda:0",
                    "model_inputs": {"observation.state": "cuda:0"},
                },
            },
            {
                "contract_valid": True,
                "visual_inputs": {
                    "real": 1,
                    "masked_placeholders": placeholders,
                    "total": 1 + placeholders,
                },
                "latency_ms": latency_ms - 2.0,
                "devices": {
                    "policy_parameter": "cuda:0",
                    "model_inputs": {"observation.state": "cuda:0"},
                },
            },
        ],
        "prompt": {"text": "Push the puck to a goal"},
        "warnings": [],
    }
    if failed:
        return build_episode_manifest(
            episode_protocol(condition, seed),
            eval_info=None,
            audit=audit,
            error={
                "type": "RuntimeError",
                "message": "model rejected input",
                "traceback": "exact traceback",
            },
        )
    eval_info = {
        "per_task": [
            {
                "task_group": "metaworld-push-v3",
                "task_id": 0,
                "metrics": {
                    "sum_rewards": [episode_return],
                    "max_rewards": [1.0],
                    "successes": [success],
                    "video_paths": [f"{condition}/{seed}.mp4"],
                },
            }
        ],
        "overall": {"n_episodes": 1, "n_success": int(success)},
    }
    return build_episode_manifest(
        episode_protocol(condition, seed), eval_info=eval_info, audit=audit
    )


def _runs() -> tuple[list[dict], list[dict]]:
    padded = [
        _manifest(
            "padded_2",
            seed,
            success=index % 2 == 0,
            episode_return=float(index),
            latency_ms=10.0 + index,
        )
        for index, seed in enumerate(SCORING_SEEDS)
    ]
    unpadded = [
        _manifest(
            "no_padding",
            seed,
            success=True,
            episode_return=float(index + 10),
            latency_ms=5.0 + index,
        )
        for index, seed in enumerate(SCORING_SEEDS)
    ]
    return padded, unpadded


def test_wilson_interval_has_expected_small_sample_value() -> None:
    low, high = wilson_interval(5, 10)
    assert low == pytest.approx(0.236593, abs=1e-6)
    assert high == pytest.approx(0.763407, abs=1e-6)
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_compare_aggregates_success_return_latency_and_pairs() -> None:
    padded, unpadded = _runs()
    result = compare_conditions(padded, unpadded)

    padded_summary = result["conditions"]["padded_2"]
    assert padded_summary["execution_succeeded"] is True
    assert padded_summary["actual_visual_inputs"] == {
        "real": 1,
        "masked_placeholders": 2,
        "total": 3,
    }
    assert padded_summary["success_count"] == 5
    assert padded_summary["success_rate"] == 0.5
    assert padded_summary["mean_return"] == 4.5
    assert padded_summary["mean_inference_latency_ms"] == 14.5
    assert padded_summary["mean_cold_inference_latency_ms"] == 16.5
    assert padded_summary["mean_steady_state_inference_latency_ms"] == 12.5

    unpadded_summary = result["conditions"]["no_padding"]
    assert unpadded_summary["success_count"] == 10
    assert unpadded_summary["mean_return"] == 14.5
    assert unpadded_summary["mean_inference_latency_ms"] == 9.5
    assert unpadded_summary["mean_cold_inference_latency_ms"] == 11.5
    assert unpadded_summary["mean_steady_state_inference_latency_ms"] == 7.5
    assert len(result["paired_episodes"]) == 10
    assert all(row["initial_hashes_match"] for row in result["paired_episodes"])
    assert result["statistical_significance_claimed"] is False


def test_compare_requires_exactly_ten_unique_scoring_seeds() -> None:
    padded, unpadded = _runs()
    padded[-1] = dict(padded[-1], seed=1008)
    with pytest.raises(ValueError, match="exact scoring seeds"):
        compare_conditions(padded, unpadded)


def test_compare_rejects_mismatched_initial_hashes() -> None:
    padded, unpadded = _runs()
    unpadded[3]["initial_observation"]["image_sha256"] = "different"
    with pytest.raises(ValueError, match="initial observation hashes differ for seed 1003"):
        compare_conditions(padded, unpadded)


def test_failed_condition_metrics_are_unavailable_not_partial_averages() -> None:
    padded, unpadded = _runs()
    unpadded[4] = _manifest(
        "no_padding",
        1004,
        success=False,
        episode_return=0.0,
        latency_ms=8.0,
        failed=True,
    )
    result = compare_conditions(padded, unpadded)
    summary = result["conditions"]["no_padding"]

    assert summary["execution_succeeded"] is False
    assert summary["metrics_available"] is False
    assert summary["success_count"] is None
    assert summary["success_rate"] is None
    assert summary["wilson_95"] is None
    assert summary["mean_return"] is None
    assert summary["mean_inference_latency_ms"] is None
    assert summary["mean_cold_inference_latency_ms"] is None
    assert summary["mean_steady_state_inference_latency_ms"] is None
    assert summary["errors"][0]["seed"] == 1004
    assert math.isfinite(result["conditions"]["padded_2"]["mean_return"])
    assert "unavailable" in render_markdown(result).lower()


def test_pre_reset_failure_makes_pairing_unavailable_instead_of_crashing() -> None:
    padded, unpadded = _runs()
    failed = _manifest(
        "no_padding",
        1004,
        success=False,
        episode_return=0.0,
        latency_ms=8.0,
        failed=True,
    )
    failed["initial_observation"] = None
    failed["prompt"] = None
    unpadded[4] = failed

    result = compare_conditions(padded, unpadded)

    pair = result["paired_episodes"][4]
    assert pair["pairing_available"] is False
    assert pair["initial_hashes_match"] is None
    assert pair["initial_observation"] is None
