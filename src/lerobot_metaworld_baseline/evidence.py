"""Independent consistency checks for a completed MetaWorld result bundle."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .protocol import (
    CHECKPOINT,
    CURRENT_DATASET_PROVENANCE,
    LEROBOT_REVISION,
    SCORING_SEEDS,
    VLM,
)


CONDITIONS = ("padded_2", "no_padding")


def _resolve_video(project_root: Path, value: object) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def audit_selected_episodes(
    project_root: Path,
    manifests: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Check the selected episode set without trusting the aggregate serializer."""
    errors: list[str] = []
    manifest_count = 0
    video_count = 0
    paired_hash_count = 0

    expected_seeds = set(SCORING_SEEDS)
    for condition in CONDITIONS:
        condition_manifests = manifests.get(condition, {})
        observed_seeds = set(condition_manifests)
        if observed_seeds != expected_seeds:
            errors.append(
                f"{condition} seeds are {sorted(observed_seeds)}, expected {list(SCORING_SEEDS)}"
            )
        expected_placeholders = 2 if condition == "padded_2" else 0
        expected_visual_inputs = {
            "real": 1,
            "masked_placeholders": expected_placeholders,
            "total": 1 + expected_placeholders,
        }
        for seed, manifest in sorted(condition_manifests.items()):
            manifest_count += 1
            label = f"{condition}/{seed}"
            if manifest.get("condition") != condition or manifest.get("seed") != seed:
                errors.append(f"{label} manifest identity does not match its selection")
            if not manifest.get("execution_succeeded") or not manifest.get(
                "metrics_available"
            ):
                errors.append(f"{label} did not complete with metrics")
            if manifest.get("errors") != []:
                errors.append(f"{label} contains runtime errors")
            if manifest.get("actual_visual_inputs") != expected_visual_inputs:
                errors.append(f"{label} violates the visual-input contract")
            protocol = manifest.get("protocol")
            if not isinstance(protocol, Mapping):
                errors.append(f"{label} has no protocol record")
            else:
                if protocol.get("condition") != condition or protocol.get("seed") != seed:
                    errors.append(f"{label} protocol identity mismatch")
                if protocol.get("empty_cameras") != expected_placeholders:
                    errors.append(f"{label} protocol empty_cameras mismatch")
            video = _resolve_video(project_root, manifest.get("video_path"))
            if video is None or not video.is_file() or video.stat().st_size == 0:
                errors.append(f"{label} has a missing or empty video")
            else:
                video_count += 1

    padded = manifests.get("padded_2", {})
    no_padding = manifests.get("no_padding", {})
    for seed in SCORING_SEEDS:
        if seed not in padded or seed not in no_padding:
            continue
        padded_hashes = padded[seed].get("initial_observation")
        no_padding_hashes = no_padding[seed].get("initial_observation")
        if padded_hashes != no_padding_hashes:
            errors.append(f"seed {seed} initial observation hashes do not match")
        elif not isinstance(padded_hashes, Mapping) or set(padded_hashes) != {
            "image_sha256",
            "state_sha256",
        }:
            errors.append(f"seed {seed} initial observation hashes are incomplete")
        else:
            paired_hash_count += 1

    return {
        "valid": not errors,
        "manifest_count": manifest_count,
        "video_count": video_count,
        "paired_hash_count": paired_hash_count,
        "errors": errors,
    }


def _load_selected_manifests(run_dir: Path) -> dict[str, dict[int, dict[str, Any]]]:
    selected: dict[str, dict[int, dict[str, Any]]] = {}
    for condition in CONDITIONS:
        condition_dir = run_dir / "selected-manifests" / condition
        selected[condition] = {
            int(path.stem): json.loads(path.read_text())
            for path in sorted(condition_dir.glob("*.json"))
        }
    return selected


def _check_aggregate(
    manifests: Mapping[str, Mapping[int, Mapping[str, Any]]],
    comparison: Mapping[str, Any],
) -> list[str]:
    errors: list[str] = []
    if comparison.get("comparison_valid") is not True:
        errors.append("aggregate comparison is not marked valid")
    if comparison.get("seeds") != list(SCORING_SEEDS):
        errors.append("aggregate comparison seed list is not the scoring protocol")
    if comparison.get("statistical_significance_claimed") is not False:
        errors.append("aggregate makes an unsupported significance claim")

    summaries = comparison.get("conditions")
    if not isinstance(summaries, Mapping):
        return errors + ["aggregate comparison has no condition summaries"]
    for condition in CONDITIONS:
        summary = summaries.get(condition)
        if not isinstance(summary, Mapping):
            errors.append(f"aggregate has no {condition} summary")
            continue
        episodes = list(manifests.get(condition, {}).values())
        successes = sum(bool(episode.get("success")) for episode in episodes)
        returns = [float(episode["return"]) for episode in episodes]
        latency_summaries = [episode["inference_latency_ms"] for episode in episodes]
        expected = {
            "episode_count": len(episodes),
            "completed_episodes": len(episodes),
            "failed_episodes": 0,
            "success_count": successes,
        }
        for key, value in expected.items():
            if summary.get(key) != value:
                errors.append(f"{condition} aggregate {key} does not recompute")
        numeric = {
            "success_rate": successes / len(episodes),
            "mean_return": sum(returns) / len(returns),
            "mean_inference_latency_ms": sum(
                float(summary["mean_ms"]) * int(summary["count"])
                for summary in latency_summaries
            )
            / sum(int(summary["count"]) for summary in latency_summaries),
        }
        for key, value in numeric.items():
            observed = summary.get(key)
            if not isinstance(observed, (int, float)) or not math.isclose(
                float(observed), value, rel_tol=0.0, abs_tol=1e-9
            ):
                errors.append(f"{condition} aggregate {key} does not recompute")
    return errors


def audit_result_bundle(project_root: Path, run_dir: Path) -> dict[str, Any]:
    """Audit raw evidence, immutable pins, diagnostics, and recomputed summaries."""
    manifests = _load_selected_manifests(run_dir)
    episodes = audit_selected_episodes(project_root, manifests)
    errors = list(episodes["errors"])

    comparison = json.loads((run_dir / "comparison-selected.json").read_text())
    errors.extend(_check_aggregate(manifests, comparison))

    postrun = json.loads((run_dir / "postrun-input-hashes.json").read_text())
    if postrun.get("all_unchanged") is not True:
        errors.append("one or more pinned input snapshots changed")

    inputs = json.loads((run_dir / "inputs.json").read_text())
    expected_pins = {
        "lerobot": ("commit", LEROBOT_REVISION),
        "checkpoint": ("resolved_revision", CHECKPOINT.revision),
        "vlm": ("resolved_revision", VLM.revision),
        "dataset_metadata_current_provenance_only": (
            "resolved_revision",
            CURRENT_DATASET_PROVENANCE.revision,
        ),
    }
    for name, (field, expected) in expected_pins.items():
        record = inputs.get(name)
        if not isinstance(record, Mapping) or record.get(field) != expected:
            errors.append(f"{name} immutable revision does not match protocol")
    if inputs.get("checkpoint_training_dataset_revision_claimed") is not False:
        errors.append("checkpoint training dataset revision is incorrectly claimed")

    environment = json.loads((run_dir / "environment-diagnostic.json").read_text())
    if environment.get("initial_state_shape") != [4]:
        errors.append("live environment state is not 4D")
    if environment.get("effective_horizon") != 500:
        errors.append("live environment horizon is not 500")

    model = json.loads((run_dir / "model-diagnostic.json").read_text())
    language = model.get("language_sensitivity", {})
    if not (
        language.get("noise_reused") is True
        and language.get("observation_hashes_match") is True
        and language.get("actions", {}).get("blank", {}).get("differs_from_correct") is True
        and language.get("actions", {}).get("wrong", {}).get("differs_from_correct") is True
    ):
        errors.append("fixed-input language-sensitivity diagnostic is incomplete")
    if not (
        model.get("declared_state_shape") == [6]
        and model.get("environment", {}).get("initial_state_shape") == [4]
        and model.get("max_state_dim") == 32
    ):
        errors.append("6D/4D/32D state-shape evidence is incomplete")

    runtime = json.loads((run_dir / "environment" / "runtime.json").read_text())
    if runtime.get("cuda_available") is not True:
        errors.append("captured runtime did not have CUDA available")

    smoke = json.loads((run_dir / "official-smoke" / "upstream" / "eval_info.json").read_text())
    if smoke.get("overall", {}).get("n_episodes") != 1:
        errors.append("official smoke test is not a completed one-episode evaluation")

    return {
        "schema_version": 1,
        "valid": not errors,
        "selected_episodes": {
            key: value for key, value in episodes.items() if key != "errors"
        },
        "aggregate_recomputed": not _check_aggregate(manifests, comparison),
        "immutable_inputs_unchanged": postrun.get("all_unchanged") is True,
        "official_smoke_completed": smoke.get("overall", {}).get("n_episodes") == 1,
        "cuda_runtime_captured": runtime.get("cuda_available") is True,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit_result_bundle(args.project_root.resolve(), args.run_dir.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
