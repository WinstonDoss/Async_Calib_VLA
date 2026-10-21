"""Model-independent helpers for fixed-observation language diagnostics."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

import numpy as np

from .audit import hash_array


_PROMPT_VARIANTS = ("correct", "blank", "wrong")


def _clone(value: Any) -> Any:
    clone = getattr(value, "clone", None)
    if callable(clone):
        return clone()
    if isinstance(value, np.ndarray):
        return np.array(value, copy=True)
    return copy.deepcopy(value)


def _to_numpy(value: Any) -> np.ndarray:
    converted = value
    for name in ("detach", "cpu"):
        method = getattr(converted, name, None)
        if callable(method):
            converted = method()
    numpy_method = getattr(converted, "numpy", None)
    if callable(numpy_method):
        converted = numpy_method()
    return np.asarray(converted)


def _observation_hashes(batch: Mapping[str, Any]) -> dict[str, str]:
    return {
        key: hash_array(value)
        for key, value in sorted(batch.items())
        if key == "observation.state" or key.startswith("observation.images.")
    }


def fixed_noise_language_diagnostic(
    policy: Any,
    batches: Mapping[str, Mapping[str, Any]],
    noise: Any,
) -> dict[str, Any]:
    """Compare prompts while holding processed observation and diffusion noise fixed."""
    if tuple(batches) != _PROMPT_VARIANTS:
        raise ValueError("batches must be ordered as correct, blank, and wrong")
    observation_hashes = {
        name: _observation_hashes(batches[name]) for name in _PROMPT_VARIANTS
    }
    if any(
        observation_hashes[name] != observation_hashes["correct"]
        for name in _PROMPT_VARIANTS[1:]
    ):
        raise ValueError("language diagnostic requires a fixed observation")

    outputs: dict[str, np.ndarray] = {}
    noise_hashes: list[str] = []
    for name in _PROMPT_VARIANTS:
        policy.reset()
        batch = {key: _clone(value) for key, value in batches[name].items()}
        call_noise = _clone(noise)
        noise_hashes.append(hash_array(call_noise))
        outputs[name] = _to_numpy(
            policy.predict_action_chunk(batch, noise=call_noise)
        ).copy()

    correct = outputs["correct"]
    action_records: dict[str, dict[str, Any]] = {}
    for name in _PROMPT_VARIANTS:
        delta = np.abs(outputs[name] - correct)
        action_records[name] = {
            "sha256": hash_array(outputs[name]),
            "shape": list(outputs[name].shape),
            "differs_from_correct": not np.array_equal(outputs[name], correct),
            "max_abs_delta_from_correct": float(delta.max(initial=0.0)),
        }
    return {
        "schema_version": 1,
        "observation_hashes_match": True,
        "observation_hashes": observation_hashes["correct"],
        "noise_sha256": noise_hashes[0],
        "noise_reused": len(set(noise_hashes)) == 1,
        "actions": action_records,
    }
