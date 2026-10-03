"""Independent consistency checks for a completed MetaWorld result bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .compare import compare_conditions
from .manifest import build_episode_manifest
from .protocol import (
    CHECKPOINT,
    CURRENT_DATASET_PROVENANCE,
    LEROBOT_REVISION,
    SCORING_SEEDS,
    VLM,
    episode_protocol,
)


CONDITIONS = ("padded_2", "no_padding")


def _resolve_video(project_root: Path, value: object) -> Path | None:
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
            succeeded = manifest.get("execution_succeeded") is True
            if manifest.get("metrics_available") is not succeeded:
                errors.append(f"{label} metrics availability contradicts execution")
            if succeeded and manifest.get("errors") != []:
                errors.append(f"{label} contains runtime errors")
            if not succeeded and not manifest.get("errors"):
                errors.append(f"{label} failed without a preserved error")
            if succeeded and manifest.get("actual_visual_inputs") != expected_visual_inputs:
                errors.append(f"{label} violates the visual-input contract")
            devices = manifest.get("device_evidence")
            if succeeded and not (
                isinstance(devices, Mapping)
                and devices.get("cuda_available") is True
                and devices.get("all_policy_parameters_cuda") is True
                and devices.get("all_model_inputs_cuda") is True
            ):
                errors.append(f"{label} lacks successful CUDA device evidence")
            protocol = manifest.get("protocol")
            if not isinstance(protocol, Mapping):
                errors.append(f"{label} has no protocol record")
            else:
                if protocol.get("condition") != condition or protocol.get("seed") != seed:
                    errors.append(f"{label} protocol identity mismatch")
                if protocol.get("empty_cameras") != expected_placeholders:
                    errors.append(f"{label} protocol empty_cameras mismatch")
            video = _resolve_video(project_root, manifest.get("video_path"))
            if succeeded:
                if video is None or not video.is_file() or video.stat().st_size == 0:
                    errors.append(f"{label} has a missing or empty video")
                else:
                    video_evidence = manifest.get("video_evidence")
                    if not (
                        isinstance(video_evidence, Mapping)
                        and video_evidence.get("path") == manifest.get("video_path")
                        and video_evidence.get("size_bytes") == video.stat().st_size
                        and video_evidence.get("sha256") == _sha256_file(video)
                    ):
                        errors.append(f"{label} video digest evidence does not match")
                    video_count += 1
            elif manifest.get("video_path") is not None:
                errors.append(f"{label} failed but records a scored video")

    padded = manifests.get("padded_2", {})
    no_padding = manifests.get("no_padding", {})
    for seed in SCORING_SEEDS:
        if seed not in padded or seed not in no_padding:
            continue
        padded_hashes = padded[seed].get("initial_observation")
        no_padding_hashes = no_padding[seed].get("initial_observation")
        if isinstance(padded_hashes, Mapping) and isinstance(
            no_padding_hashes, Mapping
        ) and padded_hashes != no_padding_hashes:
            errors.append(f"seed {seed} initial observation hashes do not match")
        elif isinstance(padded_hashes, Mapping) and isinstance(
            no_padding_hashes, Mapping
        ) and (
            set(padded_hashes) != {"image_sha256", "state_sha256"}
            or set(no_padding_hashes) != {"image_sha256", "state_sha256"}
        ):
            errors.append(f"seed {seed} initial observation hashes are incomplete")
        elif isinstance(padded_hashes, Mapping) and isinstance(
            no_padding_hashes, Mapping
        ):
            paired_hash_count += 1
        elif padded[seed].get("execution_succeeded") and no_padding[seed].get(
            "execution_succeeded"
        ):
            errors.append(f"seed {seed} successful pair has no initial hashes")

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


def _load_selected_audits(run_dir: Path) -> dict[str, dict[int, dict[str, Any]]]:
    selected: dict[str, dict[int, dict[str, Any]]] = {}
    for condition in CONDITIONS:
        condition_dir = run_dir / "selected-audits" / condition
        selected[condition] = {
            int(path.stem): json.loads(path.read_text())
            for path in sorted(condition_dir.glob("*.json"))
        }
    return selected


def audit_selected_audits(
    manifests: Mapping[str, Mapping[int, Mapping[str, Any]]],
    audits: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Validate every selected raw call record, including CUDA and tensor contracts."""
    errors: list[str] = []
    audit_count = 0
    model_call_count = 0
    expected_seeds = set(SCORING_SEEDS)
    for condition in CONDITIONS:
        condition_audits = audits.get(condition, {})
        if set(condition_audits) != expected_seeds:
            errors.append(f"{condition} selected audit seeds do not match the protocol")
        expected_visual = {
            "real": 1,
            "masked_placeholders": 2 if condition == "padded_2" else 0,
            "total": 3 if condition == "padded_2" else 1,
        }
        for seed, audit in sorted(condition_audits.items()):
            audit_count += 1
            label = f"{condition}/{seed}"
            manifest = manifests.get(condition, {}).get(seed)
            if manifest is None:
                errors.append(f"{label} audit has no selected manifest")
                continue
            if audit.get("condition") != condition or audit.get("seed") != seed:
                errors.append(f"{label} raw audit identity mismatch")
            runtime = audit.get("runtime")
            if not isinstance(runtime, Mapping) or runtime.get("cuda_available") is not True:
                errors.append(f"{label} raw audit did not capture CUDA availability")
            if manifest.get("execution_succeeded") is True and (
                audit.get("errors") or audit.get("audit_errors")
            ):
                errors.append(f"{label} successful raw audit contains errors")
            resets = audit.get("reset_events")
            if not isinstance(resets, list) or len(resets) > 1:
                errors.append(f"{label} raw audit reset count is invalid")
                resets = []
            if manifest.get("execution_succeeded") is True and len(resets) != 1:
                errors.append(f"{label} successful raw audit lacks one reset")
            if resets:
                reset = resets[0]
                observed_initial = {
                    "image_sha256": reset.get("initial_image_sha256"),
                    "state_sha256": reset.get("initial_state_sha256"),
                }
                if reset.get("seed") != seed or observed_initial != manifest.get(
                    "initial_observation"
                ):
                    errors.append(f"{label} raw reset evidence differs from manifest")
            if audit.get("prompt") != manifest.get("prompt"):
                errors.append(f"{label} raw prompt evidence differs from manifest")
            calls = audit.get("model_calls")
            if not isinstance(calls, list):
                errors.append(f"{label} raw model_calls is not a list")
                calls = []
            if manifest.get("execution_succeeded") is True and not calls:
                errors.append(f"{label} successful raw audit has no model calls")
            for call in calls:
                model_call_count += 1
                if not isinstance(call, Mapping) or call.get("contract_valid") is not True:
                    errors.append(f"{label} has an invalid model-call contract")
                    continue
                if call.get("visual_inputs") != expected_visual:
                    errors.append(f"{label} has an invalid visual-input contract")
                if call.get("raw_state_shape") != [1, 4] or call.get(
                    "prepared_state_shape"
                ) != [1, 32]:
                    errors.append(f"{label} has an invalid 4D-to-32D state contract")
                devices = call.get("devices")
                model_inputs = devices.get("model_inputs") if isinstance(devices, Mapping) else None
                if not (
                    isinstance(devices, Mapping)
                    and isinstance(devices.get("policy_parameter"), str)
                    and devices["policy_parameter"].startswith("cuda")
                    and isinstance(model_inputs, Mapping)
                    and bool(model_inputs)
                    and all(
                        isinstance(device, str) and device.startswith("cuda")
                        for device in model_inputs.values()
                    )
                ):
                    errors.append(f"{label} model call violates the CUDA device contract")
    return {
        "valid": not errors,
        "audit_count": audit_count,
        "model_call_count": model_call_count,
        "errors": errors,
    }


def _resolve_source_path(
    project_root: Path, run_dir: Path, evidence: Mapping[str, Any], kind: str
) -> Path | None:
    bundle_value = evidence.get(f"{kind}_bundle_path")
    if isinstance(bundle_value, str) and bundle_value:
        return run_dir / bundle_value
    value = evidence.get(f"{kind}_path")
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else project_root / path


def audit_selected_sources(
    project_root: Path,
    run_dir: Path,
    manifests: Mapping[str, Mapping[int, Mapping[str, Any]]],
    audits: Mapping[str, Mapping[int, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Rebuild every raw manifest from its preserved audit and upstream result."""
    errors: list[str] = []
    source_count = 0
    for condition in CONDITIONS:
        for seed in SCORING_SEEDS:
            label = f"{condition}/{seed}"
            selected = manifests.get(condition, {}).get(seed)
            selected_audit = audits.get(condition, {}).get(seed)
            if selected is None or selected_audit is None:
                continue
            evidence = selected.get("source_evidence")
            if not isinstance(evidence, Mapping):
                errors.append(f"{label} has no source evidence")
                continue
            result_kind = (
                "eval_info"
                if selected.get("execution_succeeded") is True
                else "error"
            )
            paths = {
                kind: _resolve_source_path(project_root, run_dir, evidence, kind)
                for kind in ("manifest", "audit", result_kind)
            }
            if any(path is None or not path.is_file() for path in paths.values()):
                errors.append(f"{label} has missing raw source evidence")
                continue
            digest_failed = False
            for kind, path in paths.items():
                if evidence.get(f"{kind}_sha256") != _sha256_file(path):
                    errors.append(f"{label} {kind} source digest does not match")
                    digest_failed = True
            if digest_failed:
                continue
            raw_manifest = json.loads(paths["manifest"].read_text())
            raw_audit = json.loads(paths["audit"].read_text())
            if raw_audit != selected_audit:
                errors.append(f"{label} selected audit differs from its raw source")
            raw_result = json.loads(paths[result_kind].read_text())
            try:
                rebuilt = build_episode_manifest(
                    episode_protocol(condition, seed),
                    eval_info=raw_result if result_kind == "eval_info" else None,
                    audit=raw_audit,
                    error=raw_result if result_kind == "error" else None,
                )
            except (KeyError, TypeError, ValueError) as error:
                errors.append(f"{label} raw manifest cannot be rebuilt: {error}")
                continue
            if rebuilt != raw_manifest:
                errors.append(f"{label} raw manifest does not exactly rebuild")
                continue
            for key, value in raw_manifest.items():
                if key != "video_path" and selected.get(key) != value:
                    errors.append(f"{label} selected manifest changed raw field {key}")
                    break
            source_count += 1
    return {"valid": not errors, "source_count": source_count, "errors": errors}


def _check_aggregate(
    manifests: Mapping[str, Mapping[int, Mapping[str, Any]]],
    comparison: Mapping[str, Any],
) -> list[str]:
    try:
        expected = compare_conditions(
            [manifests["padded_2"][seed] for seed in SCORING_SEEDS],
            [manifests["no_padding"][seed] for seed in SCORING_SEEDS],
        )
    except (KeyError, TypeError, ValueError) as error:
        return [f"selected manifests cannot recompute aggregate: {error}"]
    return [] if comparison == expected else ["aggregate comparison does not exactly recompute"]


def audit_result_bundle(project_root: Path, run_dir: Path) -> dict[str, Any]:
    """Audit raw evidence, immutable pins, diagnostics, and recomputed summaries."""
    manifests = _load_selected_manifests(run_dir)
    episodes = audit_selected_episodes(project_root, manifests)
    errors = list(episodes["errors"])
    audits = _load_selected_audits(run_dir)
    raw_audits = audit_selected_audits(manifests, audits)
    errors.extend(raw_audits["errors"])
    sources = audit_selected_sources(project_root, run_dir, manifests, audits)
    errors.extend(sources["errors"])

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
        "selected_raw_audits": {
            key: value for key, value in raw_audits.items() if key != "errors"
        },
        "selected_sources": {
            key: value for key, value in sources.items() if key != "errors"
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
