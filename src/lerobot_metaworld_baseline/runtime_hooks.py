"""Transparent class-level hooks for auditing upstream MetaWorld evaluation."""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeVar

from .audit import hash_array, validate_model_inputs
from .protocol import Condition, episode_protocol


T = TypeVar("T")


def capture_error(error: BaseException) -> dict[str, str]:
    """Serialize an exception without dropping its original traceback text."""
    return {
        "type": type(error).__name__,
        "message": str(error),
        "traceback": "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        ),
    }


def classify_model_batch(batch: Mapping[str, Any]) -> dict[str, Any]:
    keys = sorted(str(key) for key in batch)
    return {
        "keys": keys,
        "image_keys": [key for key in keys if key.startswith("observation.images.")],
        "language_token_keys": [key for key in keys if "language" in key],
        "task_id_input_present": any(
            key == "task_id" or key.endswith(".task_id") for key in keys
        ),
    }


def _model_devices(policy: Any, batch: Mapping[str, Any]) -> dict[str, Any]:
    policy_devices: list[str] = []
    parameters = getattr(policy, "parameters", None)
    if callable(parameters):
        try:
            policy_devices = sorted(
                {str(parameter.device) for parameter in parameters()}
            )
        except (AttributeError, TypeError):
            pass
    input_devices = {
        str(key): str(value.device)
        for key, value in sorted(batch.items())
        if (
            str(key) == "observation.state"
            or str(key).startswith("observation.images.")
            or str(key).startswith("observation.language.")
        )
        and getattr(value, "device", None) is not None
    }
    return {
        "policy_parameter": policy_devices[0] if policy_devices else None,
        "policy_parameter_devices": policy_devices,
        "model_inputs": input_devices,
    }


class AuditRecorder:
    """Collect JSON-safe evidence while leaving wrapped results untouched."""

    def __init__(
        self,
        condition: Condition | str,
        seed: int,
        *,
        clock: Callable[[], float] = time.perf_counter,
        allowed_seeds: Sequence[int] | None = None,
    ) -> None:
        self.allowed_seeds = tuple(allowed_seeds) if allowed_seeds is not None else None
        if self.allowed_seeds is None:
            protocol = episode_protocol(condition, seed)
            self.condition = protocol.condition
            self.seed = protocol.seed
        else:
            if (not self.allowed_seeds or len(set(self.allowed_seeds)) != len(self.allowed_seeds)
                or any(type(value) is not int or value < 0 for value in self.allowed_seeds)):
                raise ValueError("allowed_seeds must be a nonempty list of unique nonnegative integers")
            if type(seed) is not int or seed not in self.allowed_seeds:
                raise ValueError("seed is not in the explicitly declared allowed_seeds")
            self.condition = Condition(condition)
            self.seed = seed
        self.clock = clock
        self.reset_events: list[dict[str, Any]] = []
        self.model_calls: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self.errors: list[dict[str, str]] = []
        self.audit_errors: list[str] = []
        self.prompt: dict[str, Any] | None = None
        self.runtime: dict[str, Any] = {
            "cuda_available": False,
            "cuda_device_name": None,
        }
        self._active_call: dict[str, Any] | None = None

    def record_runtime(
        self, *, cuda_available: bool, cuda_device_name: str | None
    ) -> None:
        self.runtime = {
            "cuda_available": bool(cuda_available),
            "cuda_device_name": cuda_device_name,
        }

    def record_reset(self, instance: Any, seed: int, result: Any) -> None:
        observation = result[0]
        if not isinstance(observation, Mapping):
            raise ValueError("reset observation must be a mapping")
        image = observation.get("pixels", observation.get("observation.image"))
        state = observation.get("agent_pos", observation.get("observation.state"))
        if image is None or state is None:
            raise ValueError("reset observation must contain image and state values")
        self.reset_events.append(
            {
                "seed": seed,
                "initial_image_sha256": hash_array(image),
                "initial_state_sha256": hash_array(state),
                "image_shape": list(getattr(image, "shape", ())),
                "state_shape": list(getattr(state, "shape", ())),
                "effective_horizon": getattr(instance, "_max_episode_steps", None),
            }
        )
        self.prompt = {
            "text": str(getattr(instance, "task_description", "")),
            "source": "task_description",
            "task_id_passed_to_model": False,
        }

    def begin_model_call(self, policy: Any, batch: Mapping[str, Any]) -> None:
        if self._active_call is not None:
            raise RuntimeError("nested model calls cannot be audited")
        classification = classify_model_batch(batch)
        self._active_call = {
            "batch": batch,
            "model_batch": classification,
            "images": None,
            "masks": None,
            "raw_state": None,
            "prepared_state": None,
            "devices": _model_devices(policy, batch),
        }
        if self.prompt is not None:
            self.prompt["task_id_passed_to_model"] = classification[
                "task_id_input_present"
            ]
        config = getattr(policy, "config", None)
        state_feature = getattr(
            config,
            "robot_state_feature",
            getattr(config, "state_feature", None),
        )
        declared_shape = getattr(state_feature, "shape", None)
        if declared_shape and tuple(declared_shape) == (6,):
            warning = (
                "checkpoint metadata declares 6D state; live/model-normalized state is 4D"
            )
            if warning not in self.warnings:
                self.warnings.append(warning)

    def capture_images(self, result: Any) -> None:
        if self._active_call is None:
            return
        images, masks = result
        self._active_call["images"] = images
        self._active_call["masks"] = masks

    def capture_state(self, batch: Mapping[str, Any], prepared_state: Any) -> None:
        if self._active_call is None:
            return
        raw_state = batch["observation.state"]
        if getattr(raw_state, "ndim", 0) > 2:
            raw_state = raw_state[:, -1, :]
        self._active_call["raw_state"] = raw_state
        self._active_call["prepared_state"] = prepared_state

    def finish_model_call(self, latency_ms: float) -> None:
        active = self._active_call
        self._active_call = None
        if active is None:
            self.audit_errors.append("model call ended without a matching start")
            return
        try:
            audited = validate_model_inputs(
                self.condition,
                active["images"],
                active["masks"],
                active["raw_state"],
                active["prepared_state"],
            ).to_dict()
            self.model_calls.append(
                audited
                | {
                    "latency_ms": latency_ms,
                    "model_batch": active["model_batch"],
                    "devices": active["devices"],
                }
            )
        except Exception as exc:  # Audit failures must not alter upstream returns.
            self.model_calls.append(
                {
                    "contract_valid": False,
                    "audit_error": str(exc),
                    "latency_ms": latency_ms,
                    "model_batch": active["model_batch"],
                    "devices": active["devices"],
                }
            )
            self.audit_errors.append(str(exc))

    def abort_model_call(self, error: BaseException) -> None:
        self._active_call = None
        self.errors.append(capture_error(error))

    def record_error(self, error: BaseException) -> None:
        captured = capture_error(error)
        if not self.errors or self.errors[-1] != captured:
            self.errors.append(captured)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "condition": self.condition.value,
            "seed": self.seed,
            "runtime": self.runtime,
            "reset_events": list(self.reset_events),
            "model_calls": list(self.model_calls),
            "prompt": self.prompt,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "audit_errors": list(self.audit_errors),
        } | ({"allowed_seeds": list(self.allowed_seeds)} if self.allowed_seeds is not None else {})

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        temporary.replace(path)


@contextmanager
def install_runtime_hooks(
    env_class: type[Any],
    policy_class: type[Any],
    recorder: AuditRecorder,
    *,
    synchronize: Callable[[], None],
):
    """Patch upstream boundaries for one process, then restore them exactly."""
    original_reset = env_class.reset
    original_prepare_images = policy_class.prepare_images
    original_prepare_state = policy_class.prepare_state
    original_get_action_chunk = policy_class._get_action_chunk

    def audited_reset(instance: Any, *args: Any, **kwargs: Any):
        seed = kwargs.get("seed", args[0] if args else None)
        result = original_reset(instance, *args, **kwargs)
        if isinstance(seed, int) and not isinstance(seed, bool):
            try:
                recorder.record_reset(instance, seed, result)
            except Exception as exc:
                recorder.audit_errors.append(f"reset audit failed: {exc}")
        return result

    def audited_prepare_images(instance: Any, batch: Mapping[str, Any]):
        result = original_prepare_images(instance, batch)
        recorder.capture_images(result)
        return result

    def audited_prepare_state(instance: Any, batch: Mapping[str, Any]):
        result = original_prepare_state(instance, batch)
        recorder.capture_state(batch, result)
        return result

    def audited_get_action_chunk(instance: Any, batch: Mapping[str, Any], *args: Any, **kwargs: Any):
        try:
            recorder.begin_model_call(instance, batch)
        except Exception as exc:
            recorder.audit_errors.append(f"model-call setup failed: {exc}")
        synchronize()
        started = recorder.clock()
        try:
            result = original_get_action_chunk(instance, batch, *args, **kwargs)
        except BaseException as exc:
            synchronize()
            recorder.abort_model_call(exc)
            raise
        synchronize()
        recorder.finish_model_call((recorder.clock() - started) * 1000.0)
        return result

    env_class.reset = audited_reset
    policy_class.prepare_images = audited_prepare_images
    policy_class.prepare_state = audited_prepare_state
    policy_class._get_action_chunk = audited_get_action_chunk
    try:
        yield
    finally:
        env_class.reset = original_reset
        policy_class.prepare_images = original_prepare_images
        policy_class.prepare_state = original_prepare_state
        policy_class._get_action_chunk = original_get_action_chunk
