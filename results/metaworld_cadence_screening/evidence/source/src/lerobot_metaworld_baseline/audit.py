"""Runtime contracts and measurements for audited SmolVLA inference."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import numpy as np

from .protocol import Condition


T = TypeVar("T")


class AuditContractError(ValueError):
    """Raised when live model inputs violate the declared protocol."""


def _as_numpy(value: Any) -> np.ndarray:
    """Convert NumPy arrays and common tensor-like values without torch imports."""
    converted = value
    for method_name in ("detach", "cpu"):
        method = getattr(converted, method_name, None)
        if callable(method):
            converted = method()
    numpy_method = getattr(converted, "numpy", None)
    if callable(numpy_method):
        converted = numpy_method()
    return np.asarray(converted)


def hash_array(value: Any) -> str:
    """Hash logical array content canonically across layout and byte order."""
    array = _as_numpy(value)
    if array.dtype.hasobject or array.dtype.fields is not None:
        raise TypeError("canonical hashes require a non-object, non-structured dtype")
    canonical_dtype = array.dtype.newbyteorder("<")
    canonical = np.ascontiguousarray(array.astype(canonical_dtype, copy=False))
    metadata = json.dumps(
        {"dtype": canonical_dtype.str, "shape": list(canonical.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(metadata)
    digest.update(b"\0")
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelInputAudit:
    condition: str
    real_images: int
    masked_placeholders: int
    raw_state_shape: tuple[int, ...]
    prepared_state_shape: tuple[int, ...]
    image_shapes: tuple[tuple[int, ...], ...]
    image_hashes: tuple[str, ...]
    image_ranges: tuple[tuple[float, float], ...]
    image_mask_values: tuple[tuple[bool, ...], ...]
    raw_state_hash: str
    prepared_state_hash: str

    @property
    def visual_inputs(self) -> dict[str, int]:
        return {
            "real": self.real_images,
            "masked_placeholders": self.masked_placeholders,
            "total": self.real_images + self.masked_placeholders,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "contract_valid": True,
            "visual_inputs": self.visual_inputs,
            "raw_state_shape": list(self.raw_state_shape),
            "prepared_state_shape": list(self.prepared_state_shape),
            "image_shapes": [list(shape) for shape in self.image_shapes],
            "image_hashes": list(self.image_hashes),
            "image_ranges": [list(value_range) for value_range in self.image_ranges],
            "image_mask_values": [list(values) for values in self.image_mask_values],
            "raw_state_hash": self.raw_state_hash,
            "prepared_state_hash": self.prepared_state_hash,
        }


def validate_model_inputs(
    condition: Condition | str,
    images: Sequence[Any],
    image_masks: Sequence[Any],
    raw_state: Any,
    prepared_state: Any,
) -> ModelInputAudit:
    """Validate the exact camera-mask and state-padding inputs to SmolVLA."""
    try:
        normalized_condition = Condition(condition)
    except ValueError as exc:
        raise AuditContractError(f"unknown condition {condition!r}") from exc

    expected_placeholders = 2 if normalized_condition is Condition.PADDED_2 else 0
    expected_total = 1 + expected_placeholders
    if len(images) != expected_total:
        raise AuditContractError(
            f"expected {expected_total} model images, received {len(images)}"
        )
    if len(image_masks) != expected_total:
        raise AuditContractError(
            f"expected {expected_total} image masks, received {len(image_masks)}"
        )

    arrays = tuple(_as_numpy(image) for image in images)
    masks = tuple(_as_numpy(mask).astype(bool, copy=False) for mask in image_masks)
    first_shape = arrays[0].shape
    if any(array.shape != first_shape for array in arrays):
        raise AuditContractError("all model images must have the same shape")
    if not np.all(masks[0]):
        raise AuditContractError("real camera mask must be true")
    for placeholder, mask in zip(arrays[1:], masks[1:], strict=True):
        if np.any(mask):
            raise AuditContractError("each placeholder mask must be false")
        if not np.all(placeholder == -1):
            raise AuditContractError("each masked placeholder image must contain -1")

    raw = _as_numpy(raw_state)
    prepared = _as_numpy(prepared_state)
    if raw.ndim < 1 or raw.shape[-1] != 4:
        raise AuditContractError(f"raw state must end in 4 values, got {raw.shape}")
    if prepared.ndim != raw.ndim or prepared.shape[:-1] != raw.shape[:-1]:
        raise AuditContractError("prepared state batch dimensions must match raw state")
    if prepared.shape[-1] != 32:
        raise AuditContractError(
            f"prepared state must end in 32 values, got {prepared.shape}"
        )
    if not np.array_equal(prepared[..., :4], raw):
        raise AuditContractError("prepared state prefix must equal raw state")
    if not np.all(prepared[..., 4:] == 0):
        raise AuditContractError("prepared state tail must be zero padded")

    return ModelInputAudit(
        condition=normalized_condition.value,
        real_images=1,
        masked_placeholders=expected_placeholders,
        raw_state_shape=tuple(raw.shape),
        prepared_state_shape=tuple(prepared.shape),
        image_shapes=tuple(tuple(array.shape) for array in arrays),
        image_hashes=tuple(hash_array(array) for array in arrays),
        image_ranges=tuple(
            (float(np.min(array)), float(np.max(array))) for array in arrays
        ),
        image_mask_values=tuple(
            tuple(bool(value) for value in mask.reshape(-1)) for mask in masks
        ),
        raw_state_hash=hash_array(raw),
        prepared_state_hash=hash_array(prepared),
    )


def measure_synchronized_call(
    operation: Callable[[], T],
    *,
    synchronize: Callable[[], None],
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[T, float]:
    """Measure one call after synchronizing queued device work at both edges."""
    synchronize()
    started = clock()
    result = operation()
    synchronize()
    elapsed_ms = (clock() - started) * 1000.0
    return result, elapsed_ms


@dataclass(frozen=True)
class LatencySummary:
    count: int
    mean_ms: float
    median_ms: float
    p95_ms: float
    cold_first_ms: float
    steady_state_mean_ms: float | None

    def to_dict(self) -> dict[str, int | float | None]:
        return {
            "count": self.count,
            "mean_ms": self.mean_ms,
            "median_ms": self.median_ms,
            "p95_ms": self.p95_ms,
            "cold_first_ms": self.cold_first_ms,
            "steady_state_mean_ms": self.steady_state_mean_ms,
        }


def _linear_percentile(sorted_values: Sequence[float], percentile: float) -> float:
    position = (len(sorted_values) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] + fraction * (
        sorted_values[upper] - sorted_values[lower]
    )


def latency_summary(samples_ms: Sequence[float]) -> LatencySummary:
    """Summarize all calls while keeping cold-first and steady-state visible."""
    samples = tuple(float(sample) for sample in samples_ms)
    if not samples:
        raise ValueError("latency summary requires at least one sample")
    if any(not math.isfinite(sample) or sample < 0 for sample in samples):
        raise ValueError("latency samples must be finite and non-negative")
    ordered = sorted(samples)
    steady = samples[1:]
    return LatencySummary(
        count=len(samples),
        mean_ms=statistics.fmean(samples),
        median_ms=statistics.median(samples),
        p95_ms=_linear_percentile(ordered, 0.95),
        cold_first_ms=samples[0],
        steady_state_mean_ms=statistics.fmean(steady) if steady else None,
    )
