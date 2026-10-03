from __future__ import annotations

import pytest

from lerobot_metaworld_baseline.manifest import build_episode_manifest
from lerobot_metaworld_baseline.protocol import episode_protocol


def _audit(condition: str, seed: int) -> dict:
    placeholders = 2 if condition == "padded_2" else 0
    return {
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
                "latency_ms": 12.5,
                "devices": {
                    "policy_parameter": "cuda:0",
                    "policy_parameter_devices": ["cuda:0"],
                    "model_inputs": {
                        "observation.images.camera1": "cuda:0",
                        "observation.state": "cuda:0",
                    },
                },
            },
            {
                "contract_valid": True,
                "visual_inputs": {
                    "real": 1,
                    "masked_placeholders": placeholders,
                    "total": 1 + placeholders,
                },
                "latency_ms": 7.5,
                "devices": {
                    "policy_parameter": "cuda:0",
                    "policy_parameter_devices": ["cuda:0"],
                    "model_inputs": {
                        "observation.images.camera1": "cuda:0",
                        "observation.state": "cuda:0",
                    },
                },
            },
        ],
        "prompt": {"text": "Push the puck to a goal", "source": "task_description"},
        "warnings": ["metadata declares 6D state; live state is 4D"],
    }


def _eval_info(seed: int) -> dict:
    return {
        "per_task": [
            {
                "task_group": "metaworld-push-v3",
                "task_id": 0,
                "metrics": {
                    "sum_rewards": [123.5],
                    "max_rewards": [10.0],
                    "successes": [True],
                    "video_paths": ["videos/episode_0.mp4"],
                },
            }
        ],
        "overall": {"n_episodes": 1, "n_success": 1},
    }


def test_build_successful_manifest_from_upstream_and_audit() -> None:
    manifest = build_episode_manifest(
        episode_protocol("padded_2", 1000),
        eval_info=_eval_info(1000),
        audit=_audit("padded_2", 1000),
    )

    assert manifest["schema_version"] == 1
    assert manifest["condition"] == "padded_2"
    assert manifest["seed"] == 1000
    assert manifest["execution_succeeded"] is True
    assert manifest["metrics_available"] is True
    assert manifest["success"] is True
    assert manifest["return"] == 123.5
    assert manifest["initial_observation"] == {
        "image_sha256": "image-1000",
        "state_sha256": "state-1000",
    }
    assert manifest["actual_visual_inputs"] == {
        "real": 1,
        "masked_placeholders": 2,
        "total": 3,
    }
    assert manifest["inference_latency_ms"] == {
        "count": 2,
        "mean_ms": 10.0,
        "median_ms": 10.0,
        "p95_ms": 12.25,
        "cold_first_ms": 12.5,
        "steady_state_mean_ms": 7.5,
    }
    assert manifest["video_path"] == "videos/episode_0.mp4"
    assert manifest["device_evidence"] == {
        "all_model_inputs_cuda": True,
        "all_policy_parameters_cuda": True,
        "cuda_available": True,
        "cuda_device_name": "Test CUDA Device",
        "model_input_devices": ["cuda:0"],
        "policy_parameter_devices": ["cuda:0"],
    }
    assert manifest["errors"] == []


def test_manifest_rejects_audit_that_does_not_match_protocol() -> None:
    bad_audit = _audit("no_padding", 1000)
    with pytest.raises(ValueError, match="audit condition"):
        build_episode_manifest(
            episode_protocol("padded_2", 1000),
            eval_info=_eval_info(1000),
            audit=bad_audit,
        )


def test_failed_manifest_preserves_exact_error_and_unavailable_metrics() -> None:
    error = {
        "type": "RuntimeError",
        "message": "camera count mismatch",
        "traceback": "Traceback (most recent call last):\nRuntimeError: camera count mismatch\n",
    }
    manifest = build_episode_manifest(
        episode_protocol("no_padding", 1001),
        eval_info=None,
        audit=_audit("no_padding", 1001),
        error=error,
    )

    assert manifest["execution_succeeded"] is False
    assert manifest["metrics_available"] is False
    assert manifest["success"] is None
    assert manifest["return"] is None
    assert manifest["inference_latency_ms"] is None
    assert manifest["errors"] == [error]


def test_manifest_requires_exactly_one_explicit_seeded_reset() -> None:
    audit = _audit("padded_2", 1000)
    audit["reset_events"].append({"seed": None})
    with pytest.raises(ValueError, match="exactly one explicit seeded reset"):
        build_episode_manifest(
            episode_protocol("padded_2", 1000),
            eval_info=_eval_info(1000),
            audit=audit,
        )


def test_pre_reset_failure_preserves_error_with_unavailable_evidence() -> None:
    audit = {
        "schema_version": 1,
        "condition": "no_padding",
        "seed": 1001,
        "runtime": {"cuda_available": False, "cuda_device_name": None},
        "reset_events": [],
        "model_calls": [],
        "prompt": None,
        "warnings": [],
        "errors": [],
        "audit_errors": [],
    }
    error = {
        "type": "RuntimeError",
        "message": "CUDA is required for scored MetaWorld evaluation",
        "traceback": "exact traceback",
    }

    manifest = build_episode_manifest(
        episode_protocol("no_padding", 1001),
        eval_info=None,
        audit=audit,
        error=error,
    )

    assert manifest["execution_succeeded"] is False
    assert manifest["initial_observation"] is None
    assert manifest["actual_visual_inputs"] is None
    assert manifest["prompt"] is None
    assert manifest["device_evidence"]["cuda_available"] is False
    assert manifest["errors"] == [error]


def test_successful_manifest_rejects_cpu_execution_evidence() -> None:
    audit = _audit("padded_2", 1000)
    audit["runtime"]["cuda_available"] = False
    with pytest.raises(ValueError, match="successful execution requires CUDA"):
        build_episode_manifest(
            episode_protocol("padded_2", 1000),
            eval_info=_eval_info(1000),
            audit=audit,
        )
