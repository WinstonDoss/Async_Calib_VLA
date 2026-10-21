from __future__ import annotations

import hashlib
import json
from pathlib import Path

from lerobot_metaworld_baseline.compare import compare_conditions
from lerobot_metaworld_baseline.evidence import (
    _check_aggregate,
    audit_selected_audits,
    audit_selected_episodes,
    audit_selected_sources,
)
from lerobot_metaworld_baseline.manifest import build_episode_manifest
from lerobot_metaworld_baseline.protocol import SCORING_SEEDS, episode_protocol


def _manifest(project_root: Path, condition: str, seed: int) -> dict:
    video = project_root / "videos" / condition / f"{seed}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"video")
    video_sha256 = hashlib.sha256(video.read_bytes()).hexdigest()
    placeholders = 2 if condition == "padded_2" else 0
    return {
        "condition": condition,
        "seed": seed,
        "execution_succeeded": True,
        "metrics_available": True,
        "success": True,
        "return": 1.0,
        "inference_latency_ms": {
            "count": 2,
            "mean_ms": 10.0,
            "median_ms": 10.0,
            "p95_ms": 11.8,
            "cold_first_ms": 12.0,
            "steady_state_mean_ms": 8.0,
        },
        "errors": [],
        "video_path": str(video),
        "video_evidence": {
            "path": str(video),
            "sha256": video_sha256,
            "size_bytes": 5,
        },
        "device_evidence": {
            "cuda_available": True,
            "cuda_device_name": "GPU",
            "policy_parameter_devices": ["cuda:0"],
            "model_input_devices": ["cuda:0"],
            "all_policy_parameters_cuda": True,
            "all_model_inputs_cuda": True,
        },
        "initial_observation": {
            "image_sha256": f"image-{seed}",
            "state_sha256": f"state-{seed}",
        },
        "prompt": {
            "source": "task_description",
            "text": "Push the puck to a goal",
            "task_id_passed_to_model": False,
        },
        "actual_visual_inputs": {
            "real": 1,
            "masked_placeholders": placeholders,
            "total": 1 + placeholders,
        },
        "protocol": episode_protocol(condition, seed).to_dict(),
    }


def test_episode_evidence_requires_twenty_valid_paired_videos(tmp_path: Path) -> None:
    manifests = {
        condition: {
            seed: _manifest(tmp_path, condition, seed) for seed in SCORING_SEEDS
        }
        for condition in ("padded_2", "no_padding")
    }

    result = audit_selected_episodes(tmp_path, manifests)

    assert result == {
        "valid": True,
        "manifest_count": 20,
        "video_count": 20,
        "paired_hash_count": 10,
        "errors": [],
    }


def test_episode_evidence_reports_missing_video_and_camera_contract(
    tmp_path: Path,
) -> None:
    manifests = {
        condition: {
            seed: _manifest(tmp_path, condition, seed) for seed in SCORING_SEEDS
        }
        for condition in ("padded_2", "no_padding")
    }
    broken = manifests["no_padding"][1003]
    Path(broken["video_path"]).unlink()
    broken["actual_visual_inputs"]["masked_placeholders"] = 2

    result = audit_selected_episodes(tmp_path, manifests)

    assert result["valid"] is False
    assert any("missing or empty video" in error for error in result["errors"])
    assert any("visual-input contract" in error for error in result["errors"])


def _audit(condition: str, seed: int, *, device: str = "cuda:0") -> dict:
    placeholders = 2 if condition == "padded_2" else 0
    return {
        "condition": condition,
        "seed": seed,
        "runtime": {"cuda_available": True, "cuda_device_name": "GPU"},
        "reset_events": [
            {
                "seed": seed,
                "initial_image_sha256": f"image-{seed}",
                "initial_state_sha256": f"state-{seed}",
            }
        ],
        "prompt": {
            "source": "task_description",
            "text": "Push the puck to a goal",
            "task_id_passed_to_model": False,
        },
        "model_calls": [
            {
                "contract_valid": True,
                "latency_ms": 10.0,
                "visual_inputs": {
                    "real": 1,
                    "masked_placeholders": placeholders,
                    "total": 1 + placeholders,
                },
                "raw_state_shape": [1, 4],
                "prepared_state_shape": [1, 32],
                "devices": {
                    "policy_parameter": device,
                    "model_inputs": {
                        "observation.state": device,
                        "observation.images.camera1": device,
                        "observation.language.tokens": device,
                    },
                },
            }
        ],
        "errors": [],
        "audit_errors": [],
        "warnings": [],
    }


def test_raw_audit_requires_cuda_and_full_runtime_contract(tmp_path: Path) -> None:
    manifests = {
        condition: {
            seed: _manifest(tmp_path, condition, seed) for seed in SCORING_SEEDS
        }
        for condition in ("padded_2", "no_padding")
    }
    audits = {
        condition: {seed: _audit(condition, seed) for seed in SCORING_SEEDS}
        for condition in ("padded_2", "no_padding")
    }

    assert audit_selected_audits(manifests, audits)["valid"] is True
    audits["padded_2"][1004]["model_calls"][0]["devices"][
        "policy_parameter"
    ] = "cpu"

    result = audit_selected_audits(manifests, audits)

    assert result["valid"] is False
    assert any("CUDA device contract" in error for error in result["errors"])


def test_aggregate_audit_recomputes_entire_comparison(tmp_path: Path) -> None:
    manifests = {
        condition: {
            seed: _manifest(tmp_path, condition, seed) for seed in SCORING_SEEDS
        }
        for condition in ("padded_2", "no_padding")
    }
    comparison = compare_conditions(
        list(manifests["padded_2"].values()),
        list(manifests["no_padding"].values()),
    )
    comparison["conditions"]["padded_2"]["wilson_95"][0] = 0.123

    errors = _check_aggregate(manifests, comparison)

    assert errors == ["aggregate comparison does not exactly recompute"]


def test_source_audit_rebuilds_raw_manifest(tmp_path: Path) -> None:
    condition = "padded_2"
    seed = 1000
    video = tmp_path / "episode.mp4"
    video.write_bytes(b"video")
    eval_info = {
        "per_task": [
            {
                "task_group": "metaworld-push-v3",
                "metrics": {
                    "successes": [True],
                    "sum_rewards": [12.5],
                    "max_rewards": [1.0],
                    "video_paths": [str(video)],
                },
            }
        ],
        "overall": {"n_episodes": 1, "n_success": 1},
    }
    audit = _audit(condition, seed)
    raw = build_episode_manifest(
        episode_protocol(condition, seed), eval_info=eval_info, audit=audit
    )
    source_dir = tmp_path / "run/selected-sources/padded_2/1000"
    source_dir.mkdir(parents=True)
    values = {
        "manifest": raw,
        "audit": audit,
        "eval_info": eval_info,
    }
    source_evidence = {}
    for name, value in values.items():
        path = source_dir / f"{name}.json"
        path.write_text(json.dumps(value) + "\n")
        source_evidence[f"{name}_bundle_path"] = str(
            path.relative_to(tmp_path / "run")
        )
        source_evidence[f"{name}_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    selected = raw | {"source_evidence": source_evidence}
    manifests = {condition: {seed: selected}}
    audits = {condition: {seed: audit}}

    result = audit_selected_sources(tmp_path, tmp_path / "run", manifests, audits)

    assert result == {"valid": True, "source_count": 1, "errors": []}
    selected["return"] = 99.0
    result = audit_selected_sources(tmp_path, tmp_path / "run", manifests, audits)
    assert any("changed raw field return" in error for error in result["errors"])
