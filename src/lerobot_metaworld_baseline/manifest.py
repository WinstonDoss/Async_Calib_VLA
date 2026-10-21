"""Build strict one-episode manifests from upstream LeRobot output and audits."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .audit import latency_summary
from .protocol import EpisodeProtocol, episode_protocol


def _require_finite_number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{name} must be finite")
    return converted


def _validate_audit(
    protocol: EpisodeProtocol,
    audit: Mapping[str, Any],
    *,
    require_complete: bool,
) -> tuple[
    dict[str, str] | None,
    dict[str, int] | None,
    list[float],
    list[str],
    dict[str, Any],
]:
    if audit.get("condition") != protocol.condition.value:
        raise ValueError(
            f"audit condition {audit.get('condition')!r} does not match "
            f"protocol {protocol.condition.value!r}"
        )
    if audit.get("seed") != protocol.seed:
        raise ValueError(
            f"audit seed {audit.get('seed')!r} does not match protocol {protocol.seed}"
        )

    runtime = audit.get("runtime")
    if not isinstance(runtime, Mapping):
        raise ValueError("audit runtime must be an object")

    reset_events = audit.get("reset_events")
    if not isinstance(reset_events, list):
        raise ValueError("audit reset_events must be a list")
    if require_complete and len(reset_events) != 1:
        raise ValueError("audit must contain exactly one explicit seeded reset")
    if not require_complete and len(reset_events) > 1:
        raise ValueError("failed audit may contain at most one explicit seeded reset")
    initial = None
    if reset_events:
        reset = reset_events[0]
        if not isinstance(reset, Mapping) or reset.get("seed") != protocol.seed:
            raise ValueError("audit must contain exactly one explicit seeded reset")
        image_hash = reset.get("initial_image_sha256")
        state_hash = reset.get("initial_state_sha256")
        if not isinstance(image_hash, str) or not image_hash:
            raise ValueError("reset audit must contain an initial image hash")
        if not isinstance(state_hash, str) or not state_hash:
            raise ValueError("reset audit must contain an initial state hash")
        initial = {"image_sha256": image_hash, "state_sha256": state_hash}

    calls = audit.get("model_calls", [])
    if not isinstance(calls, list):
        raise ValueError("audit model_calls must be a list")
    expected_visual = protocol.to_dict()["expected_visual_inputs"]
    actual_visual: dict[str, int] | None = None
    latencies: list[float] = []
    policy_devices: set[str] = set()
    input_devices: set[str] = set()
    for index, call in enumerate(calls):
        if not isinstance(call, Mapping) or call.get("contract_valid") is not True:
            raise ValueError(f"model call {index} did not pass its runtime contract")
        visual = call.get("visual_inputs")
        if visual != expected_visual:
            raise ValueError(
                f"model call {index} visual inputs {visual!r} do not match "
                f"protocol {expected_visual!r}"
            )
        if actual_visual is None:
            actual_visual = dict(visual)
        elif visual != actual_visual:
            raise ValueError("model calls disagree about actual visual inputs")
        latencies.append(_require_finite_number(call.get("latency_ms"), "latency_ms"))
        devices = call.get("devices")
        if not isinstance(devices, Mapping):
            raise ValueError(f"model call {index} has no device evidence")
        recorded_policy_devices = devices.get("policy_parameter_devices")
        if isinstance(recorded_policy_devices, list) and recorded_policy_devices:
            if any(not isinstance(value, str) for value in recorded_policy_devices):
                raise ValueError(f"model call {index} has invalid policy devices")
            policy_devices.update(recorded_policy_devices)
        else:
            policy_device = devices.get("policy_parameter")
            if isinstance(policy_device, str):
                policy_devices.add(policy_device)
        model_inputs = devices.get("model_inputs")
        if not isinstance(model_inputs, Mapping) or not model_inputs:
            raise ValueError(f"model call {index} has no model-input devices")
        if any(not isinstance(value, str) for value in model_inputs.values()):
            raise ValueError(f"model call {index} has invalid model-input devices")
        input_devices.update(model_inputs.values())

    warnings = audit.get("warnings", [])
    if not isinstance(warnings, list) or any(not isinstance(item, str) for item in warnings):
        raise ValueError("audit warnings must be a list of strings")
    device_evidence = {
        "cuda_available": runtime.get("cuda_available") is True,
        "cuda_device_name": runtime.get("cuda_device_name"),
        "policy_parameter_devices": sorted(policy_devices),
        "model_input_devices": sorted(input_devices),
        "all_policy_parameters_cuda": bool(policy_devices)
        and all(device.startswith("cuda") for device in policy_devices),
        "all_model_inputs_cuda": bool(input_devices)
        and all(device.startswith("cuda") for device in input_devices),
    }
    if require_complete and not (
        device_evidence["cuda_available"]
        and device_evidence["all_policy_parameters_cuda"]
        and device_evidence["all_model_inputs_cuda"]
    ):
        raise ValueError("successful execution requires CUDA model and input evidence")
    if require_complete and (audit.get("errors") or audit.get("audit_errors")):
        raise ValueError("successful audit must not contain runtime or audit errors")
    return (
        initial,
        actual_visual,
        latencies,
        list(warnings),
        device_evidence,
    )


def _extract_upstream_episode(eval_info: Mapping[str, Any]) -> dict[str, Any]:
    per_task = eval_info.get("per_task")
    if not isinstance(per_task, list) or len(per_task) != 1:
        raise ValueError("upstream eval_info must contain exactly one per_task entry")
    task = per_task[0]
    if not isinstance(task, Mapping) or task.get("task_group") != "metaworld-push-v3":
        raise ValueError("upstream task_group must be 'metaworld-push-v3'")
    metrics = task.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("upstream per_task entry must contain metrics")

    def one_item(name: str) -> Any:
        values = metrics.get(name)
        if not isinstance(values, list) or len(values) != 1:
            raise ValueError(f"upstream {name} must contain exactly one episode")
        return values[0]

    success = one_item("successes")
    if not isinstance(success, bool):
        raise ValueError("upstream success must be a JSON boolean")
    episode_return = _require_finite_number(one_item("sum_rewards"), "sum_reward")
    _require_finite_number(one_item("max_rewards"), "max_reward")

    video_paths = metrics.get("video_paths", [])
    if not isinstance(video_paths, list) or len(video_paths) > 1:
        raise ValueError("upstream video_paths must contain at most one path")
    video_path = video_paths[0] if video_paths else None
    if video_path is not None and not isinstance(video_path, str):
        raise ValueError("upstream video path must be a string")

    overall = eval_info.get("overall")
    if not isinstance(overall, Mapping) or overall.get("n_episodes") != 1:
        raise ValueError("upstream overall.n_episodes must equal one")
    if overall.get("n_success") != int(success):
        raise ValueError("upstream overall.n_success disagrees with the raw outcome")
    return {"success": success, "return": episode_return, "video_path": video_path}


def build_episode_manifest(
    protocol: EpisodeProtocol,
    *,
    eval_info: Mapping[str, Any] | None,
    audit: Mapping[str, Any],
    error: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine one isolated upstream run and its audit into a strict manifest."""
    if (eval_info is None) == (error is None):
        raise ValueError("provide exactly one of eval_info or error")

    initial, actual_visual, latencies, warnings, device_evidence = _validate_audit(
        protocol, audit, require_complete=error is None
    )

    prompt = audit.get("prompt")
    if error is None and not isinstance(prompt, Mapping):
        raise ValueError("audit prompt must be an object")
    if prompt is not None and not isinstance(prompt, Mapping):
        raise ValueError("audit prompt must be an object or null")
    base = {
        "schema_version": 1,
        "condition": protocol.condition.value,
        "seed": protocol.seed,
        "protocol": protocol.to_dict(),
        "initial_observation": initial,
        "actual_visual_inputs": actual_visual,
        "prompt": dict(prompt) if isinstance(prompt, Mapping) else None,
        "warnings": warnings,
        "device_evidence": device_evidence,
    }
    if error is not None:
        required = ("type", "message", "traceback")
        if any(not isinstance(error.get(key), str) for key in required):
            raise ValueError("error must preserve string type, message, and traceback")
        return base | {
            "execution_succeeded": False,
            "metrics_available": False,
            "success": None,
            "return": None,
            "inference_latency_ms": None,
            "video_path": None,
            "errors": [dict(error)],
        }

    if not latencies:
        raise ValueError("successful execution must contain at least one audited model call")
    episode = _extract_upstream_episode(eval_info)
    return base | {
        "execution_succeeded": True,
        "metrics_available": True,
        **episode,
        "inference_latency_ms": latency_summary(latencies).to_dict(),
        "errors": [],
    }


def write_manifest(manifest: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--eval-info", type=Path)
    source.add_argument("--error", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    protocol_data = json.loads(args.protocol.read_text())
    protocol = episode_protocol(protocol_data["condition"], protocol_data["seed"])
    eval_info = json.loads(args.eval_info.read_text()) if args.eval_info else None
    error = json.loads(args.error.read_text()) if args.error else None
    manifest = build_episode_manifest(
        protocol,
        eval_info=eval_info,
        audit=json.loads(args.audit.read_text()),
        error=error,
    )
    write_manifest(manifest, args.output)


if __name__ == "__main__":
    main()
