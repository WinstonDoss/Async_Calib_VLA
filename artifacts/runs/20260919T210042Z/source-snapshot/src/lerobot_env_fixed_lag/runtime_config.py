"""Validation for the resolved LeRobot evaluator and policy configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping


def _get(config: Mapping[str, Any], dotted_path: str) -> Any:
    value: Any = config
    for part in dotted_path.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def validate_resolved_run_config(
    resolved_config: Mapping[str, Any],
    verified_inputs: Mapping[str, Any],
    protocol: Mapping[str, Any],
    *,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Require observed evaluator settings and verified pins to match the protocol."""
    checkpoint = verified_inputs.get("checkpoint", {})
    base_model = verified_inputs.get("base_model", {})
    assets = verified_inputs.get("assets", {})
    checkpoint_path = str(Path(str(checkpoint.get("path"))).resolve())
    expected: dict[str, Any] = {
        "runtime_types.env_type": "libero_fixed_lag",
        "runtime_types.env_class": "lerobot_env_fixed_lag.config.FixedLagLiberoEnvConfig",
        "env.task": protocol.get("task_suite"),
        "env.task_ids": [protocol.get("task_id")],
        "env.fps": protocol.get("fps"),
        "env.episode_length": protocol.get("episode_length"),
        "env.obs_type": protocol.get("obs_type"),
        "env.init_states": protocol.get("init_states"),
        "env.hard_reset": protocol.get("hard_reset"),
        "env.observation_height": protocol.get("observation_height"),
        "env.observation_width": protocol.get("observation_width"),
        "env.control_mode": protocol.get("control_mode"),
        "env.camera_name": ",".join(protocol.get("camera_names", [])),
        "env.visual_lag_steps": protocol.get("visual_lag_steps"),
        "eval.batch_size": protocol.get("batch_size"),
        "eval.n_episodes": protocol.get("episode_count"),
        "eval.use_async_envs": protocol.get("use_async_envs"),
        "runtime_types.policy_type": "smolvla",
        "runtime_types.policy_class": (
            "lerobot.policies.smolvla.configuration_smolvla.SmolVLAConfig"
        ),
        "policy.pretrained_path": checkpoint_path,
        "policy.pretrained_revision": None,
        "policy.n_action_steps": protocol.get("n_action_steps"),
        "policy.chunk_size": protocol.get("chunk_size"),
        "policy.device": "cuda",
        "policy.use_amp": False,
        "policy.vlm_model_name": protocol.get("base_model"),
        "output_dir": str(Path(output_dir).resolve()),
        "rename_map": protocol.get("rename_map"),
        "seed": protocol.get("seed_start"),
        "trust_remote_code": False,
    }
    mismatches = [
        f"{field}={_get(resolved_config, field)!r}, expected {expected_value!r}"
        for field, expected_value in expected.items()
        if _get(resolved_config, field) != expected_value
    ]

    pin_expectations = {
        "lerobot_commit": protocol.get("lerobot_commit"),
        "checkpoint.repo_id": protocol.get("checkpoint"),
        "checkpoint.requested_revision": protocol.get("checkpoint_revision"),
        "checkpoint.resolved_revision": protocol.get("checkpoint_revision"),
        "base_model.repo_id": protocol.get("base_model"),
        "base_model.requested_revision": protocol.get("base_model_revision"),
        "base_model.resolved_revision": protocol.get("base_model_revision"),
        "base_model.offline_main_ref_pinned": True,
        "assets.repo_id": protocol.get("assets"),
        "assets.requested_revision": protocol.get("assets_revision"),
        "assets.resolved_revision": protocol.get("assets_revision"),
        "dataset_reference_only": protocol.get("dataset_reference_only"),
        "dataset_downloaded": False,
        "checkpoint_training_dataset_revision_claimed": False,
    }
    mismatches.extend(
        f"inputs.{field}={_get(verified_inputs, field)!r}, expected {expected_value!r}"
        for field, expected_value in pin_expectations.items()
        if _get(verified_inputs, field) != expected_value
    )
    if checkpoint_path != str(_get(resolved_config, "policy.pretrained_path")):
        # Keep this explicit even though it is also in `expected`, so a malformed
        # verified input path cannot silently certify a different policy.
        mismatches.append("resolved policy path does not equal the verified checkpoint snapshot")
    if mismatches:
        raise ValueError("resolved runtime config mismatch: " + "; ".join(mismatches))

    return {
        "env_type": _get(resolved_config, "runtime_types.env_type"),
        "env_class": _get(resolved_config, "runtime_types.env_class"),
        "policy_type": _get(resolved_config, "runtime_types.policy_type"),
        "policy_class": _get(resolved_config, "runtime_types.policy_class"),
        "checkpoint_path": checkpoint_path,
        "checkpoint_revision": checkpoint.get("resolved_revision"),
        "base_model_revision": base_model.get("resolved_revision"),
        "assets_revision": assets.get("resolved_revision"),
        "batch_size": _get(resolved_config, "eval.batch_size"),
        "use_async_envs": _get(resolved_config, "eval.use_async_envs"),
        "episode_count": _get(resolved_config, "eval.n_episodes"),
        "n_action_steps": _get(resolved_config, "policy.n_action_steps"),
        "chunk_size": _get(resolved_config, "policy.chunk_size"),
        "policy_device": _get(resolved_config, "policy.device"),
        "policy_use_amp": _get(resolved_config, "policy.use_amp"),
        "rename_map": _get(resolved_config, "rename_map"),
        "seed_start": _get(resolved_config, "seed"),
        "output_dir": _get(resolved_config, "output_dir"),
    }
