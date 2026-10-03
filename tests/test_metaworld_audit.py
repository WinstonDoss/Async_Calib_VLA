from __future__ import annotations

import numpy as np
import pytest

from lerobot_metaworld_baseline.audit import (
    AuditContractError,
    hash_array,
    latency_summary,
    measure_synchronized_call,
    validate_model_inputs,
)


def _valid_inputs(empty_cameras: int):
    real = np.arange(24, dtype=np.float32).reshape(1, 3, 2, 4)
    images = [real]
    masks = [np.array([True])]
    for _ in range(empty_cameras):
        images.append(np.full_like(real, -1.0))
        masks.append(np.array([False]))
    raw_state = np.array([[0.1, -0.2, 0.3, 0.4]], dtype=np.float32)
    prepared_state = np.pad(raw_state, ((0, 0), (0, 28)))
    return images, masks, raw_state, prepared_state


def test_hash_array_is_canonical_across_layout_and_byte_order() -> None:
    little_c = np.array([[1.25, -2.5], [3.0, 4.5]], dtype="<f4", order="C")
    big_f = np.array(little_c, dtype=">f4", order="F")

    assert hash_array(little_c) == hash_array(big_f)
    assert hash_array(little_c) != hash_array(little_c.astype(np.float64))
    assert hash_array(little_c) != hash_array(little_c.reshape(4))


@pytest.mark.parametrize(
    ("condition", "empty_cameras", "expected_total"),
    [("padded_2", 2, 3), ("no_padding", 0, 1)],
)
def test_validate_model_inputs_accepts_each_camera_contract(
    condition: str, empty_cameras: int, expected_total: int
) -> None:
    audit = validate_model_inputs(condition, *_valid_inputs(empty_cameras))

    assert audit.condition == condition
    assert audit.visual_inputs == {
        "real": 1,
        "masked_placeholders": empty_cameras,
        "total": expected_total,
    }
    assert audit.raw_state_shape == (1, 4)
    assert audit.prepared_state_shape == (1, 32)
    assert len(audit.image_hashes) == expected_total
    serialized = audit.to_dict()
    assert serialized["contract_valid"] is True
    assert serialized["image_mask_values"][0] == [True]
    assert serialized["image_ranges"][1:] == [[-1.0, -1.0]] * empty_cameras


def test_validate_model_inputs_rejects_camera_or_state_drift() -> None:
    images, masks, raw_state, prepared_state = _valid_inputs(2)
    masks[2] = np.array([True])
    with pytest.raises(AuditContractError, match="placeholder mask"):
        validate_model_inputs("padded_2", images, masks, raw_state, prepared_state)

    images, masks, raw_state, prepared_state = _valid_inputs(0)
    prepared_state[0, 12] = 1
    with pytest.raises(AuditContractError, match="zero padded"):
        validate_model_inputs("no_padding", images, masks, raw_state, prepared_state)

    with pytest.raises(AuditContractError, match="raw state"):
        validate_model_inputs(
            "no_padding", images, masks, raw_state[:, :3], prepared_state
        )


def test_measurement_synchronizes_immediately_around_call() -> None:
    events: list[str] = []
    clock_values = iter([10.0, 10.025])

    def synchronize() -> None:
        events.append("sync")

    def operation() -> str:
        events.append("call")
        return "result"

    result, elapsed_ms = measure_synchronized_call(
        operation, synchronize=synchronize, clock=lambda: next(clock_values)
    )

    assert result == "result"
    assert elapsed_ms == pytest.approx(25.0)
    assert events == ["sync", "call", "sync"]


def test_latency_summary_reports_all_call_cold_and_steady_statistics() -> None:
    summary = latency_summary([10.0, 20.0, 30.0, 40.0])

    assert summary.to_dict() == {
        "count": 4,
        "mean_ms": 25.0,
        "median_ms": 25.0,
        "p95_ms": 38.5,
        "cold_first_ms": 10.0,
        "steady_state_mean_ms": 30.0,
    }

    with pytest.raises(ValueError, match="at least one"):
        latency_summary([])
    with pytest.raises(ValueError, match="non-negative"):
        latency_summary([1.0, -0.1])
