"""Convert LeRobot evaluation output into a seed-paired run manifest."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .runtime_config import validate_resolved_run_config


_OBSERVED_PROTOCOL_FIELDS = (
    "task_suite",
    "task_id",
    "task",
    "fps",
    "episode_length",
    "hard_reset",
    "init_states",
    "control_mode",
    "obs_type",
    "observation_height",
    "observation_width",
    "camera_names",
    "visual_lag_steps",
)


def extract_run_manifest(
    eval_info: Mapping[str, Any],
    *,
    condition: str,
    protocol: Mapping[str, Any],
    reset_audit: Sequence[Mapping[str, Any]],
    resolved_config: Mapping[str, Any],
    verified_inputs: Mapping[str, Any],
    output_dir: str,
) -> dict[str, Any]:
    if condition not in {"clean", "lagged"}:
        raise ValueError("condition must be 'clean' or 'lagged'")
    expected_count = protocol.get("episode_count")
    if not isinstance(expected_count, int) or expected_count <= 0:
        raise ValueError("protocol episode_count must be a positive integer")
    if len(reset_audit) != expected_count:
        raise ValueError(
            f"reset audit count {len(reset_audit)} does not equal protocol episode count {expected_count}"
        )
    expected_indices = list(range(expected_count))
    episode_indices = [record.get("episode_index") for record in reset_audit]
    if episode_indices != expected_indices:
        raise ValueError(
            f"recorded episode indices {episode_indices} do not equal ordered values {expected_indices}"
        )
    if any(record.get("event") != "reset" for record in reset_audit):
        raise ValueError("reset audit must contain only reset events")
    seeds = [record.get("seed") for record in reset_audit]
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("recorded seeds must be integers")
    expected_seeds = list(range(protocol.get("seed_start", 1000), protocol.get("seed_start", 1000) + expected_count))
    if list(seeds) != expected_seeds:
        raise ValueError(
            f"recorded seeds {seeds} do not equal consecutive ordered values {expected_seeds}"
        )

    runtime_mismatches = []
    for index, record in enumerate(reset_audit):
        for field in _OBSERVED_PROTOCOL_FIELDS:
            if record.get(field) != protocol.get(field):
                runtime_mismatches.append(
                    f"episode {index} {field}={record.get(field)!r}, expected {protocol.get(field)!r}"
                )
        expected_history_capacity = protocol["visual_lag_steps"] + 1
        if record.get("history_capacity") != expected_history_capacity:
            runtime_mismatches.append(
                f"episode {index} history_capacity={record.get('history_capacity')!r}, "
                f"expected {expected_history_capacity!r}"
            )
    if runtime_mismatches:
        raise ValueError("runtime config mismatch: " + "; ".join(runtime_mismatches))

    resolved_runtime = validate_resolved_run_config(
        resolved_config,
        verified_inputs,
        protocol,
        output_dir=output_dir,
    )

    per_task = eval_info.get("per_task")
    if not isinstance(per_task, list) or len(per_task) != 1:
        raise ValueError("eval_info must contain exactly one per_task entry")
    task = per_task[0]
    if task.get("task_group") != protocol.get("task_suite"):
        raise ValueError(
            f"task_group mismatch: {task.get('task_group')!r} != {protocol.get('task_suite')!r}"
        )
    if task.get("task_id") != protocol.get("task_id"):
        raise ValueError(f"task_id mismatch: {task.get('task_id')!r} != {protocol.get('task_id')!r}")
    successes = task.get("metrics", {}).get("successes")
    if not isinstance(successes, list) or len(successes) != expected_count:
        actual = len(successes) if isinstance(successes, list) else None
        raise ValueError(
            f"per-task success episode count {actual} does not equal expected {expected_count}"
        )
    if any(not isinstance(value, bool) for value in successes):
        raise ValueError("per-task successes must be JSON booleans")

    overall = eval_info.get("overall", {})
    if overall.get("n_episodes") != expected_count:
        raise ValueError(
            f"overall episode count {overall.get('n_episodes')!r} does not equal expected {expected_count}"
        )
    success_count = sum(successes)
    if overall.get("n_success") != success_count:
        raise ValueError(
            f"overall n_success {overall.get('n_success')!r} does not equal raw outcomes {success_count}"
        )

    return {
        "condition": condition,
        "protocol": dict(protocol),
        "resolved_runtime": resolved_runtime,
        "seeds": seeds,
        "successes": successes,
        "episodes": [
            {
                "episode_index": index,
                "seed": seed,
                "success": success,
                "observed_env": dict(record),
            }
            for index, (seed, success, record) in enumerate(
                zip(seeds, successes, reset_audit, strict=True)
            )
        ],
        "source_summary": {
            "n_episodes": expected_count,
            "n_success": success_count,
            "pc_success": overall.get("pc_success"),
            "pc_success_ci95": overall.get("pc_success_ci95"),
        },
    }
