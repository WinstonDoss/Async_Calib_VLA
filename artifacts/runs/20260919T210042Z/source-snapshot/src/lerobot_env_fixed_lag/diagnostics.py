"""Startup validation for actual processed LIBERO tensors."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


EXPECTED_CAMERA_KEYS = {
    "observation.images.image",
    "observation.images.image2",
}
EXPECTED_STATE_DIMENSION = 8


def _shape(value: Any) -> tuple[int, ...]:
    try:
        return tuple(int(dimension) for dimension in value.shape)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"processed value has no valid tensor shape: {value!r}") from error


def validate_processed_tensors(
    processed_observation: Mapping[str, Any],
    *,
    policy_input_metadata: Mapping[str, Sequence[int]] | None = None,
    normalizer_state_shape: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Validate live inputs and report known stale checkpoint metadata separately."""
    if "observation.state" not in processed_observation:
        raise ValueError("processed observation is missing observation.state")
    state_shape = _shape(processed_observation["observation.state"])
    if not state_shape or state_shape[-1] != EXPECTED_STATE_DIMENSION:
        raise ValueError(
            f"live processed state must end in {EXPECTED_STATE_DIMENSION}, got {state_shape}"
        )

    camera_keys = {
        key for key in processed_observation if key.startswith("observation.images.")
    }
    if camera_keys != EXPECTED_CAMERA_KEYS:
        raise ValueError(
            f"live processed camera keys must be {sorted(EXPECTED_CAMERA_KEYS)}, got {sorted(camera_keys)}"
        )
    camera_shapes = {key: list(_shape(processed_observation[key])) for key in sorted(camera_keys)}
    for key, shape in camera_shapes.items():
        if len(shape) != 4 or shape[1] != 3:
            raise ValueError(f"live processed camera {key} must be BCHW with 3 channels, got {shape}")

    if normalizer_state_shape is not None:
        normalized_shape = tuple(int(value) for value in normalizer_state_shape)
        if not normalized_shape or normalized_shape[-1] != EXPECTED_STATE_DIMENSION:
            raise ValueError(
                f"checkpoint normalizer state must end in {EXPECTED_STATE_DIMENSION}, got {normalized_shape}"
            )

    warnings: list[str] = []
    if policy_input_metadata is not None:
        declared_state = tuple(policy_input_metadata.get("observation.state", ()))
        if not declared_state or declared_state[-1] != EXPECTED_STATE_DIMENSION:
            warnings.append(
                "checkpoint config metadata declares a stale state shape; live state and normalizer are 8D"
            )
        declared_cameras = {
            key for key in policy_input_metadata if key.startswith("observation.images.")
        }
        if declared_cameras != EXPECTED_CAMERA_KEYS:
            warnings.append(
                "checkpoint config metadata declares a stale camera set; live LIBERO input uses image and image2"
            )

    return {
        "valid": True,
        "actual_state_shape": list(state_shape),
        "actual_camera_keys": sorted(camera_keys),
        "actual_camera_shapes": camera_shapes,
        "normalizer_state_shape": (
            list(int(value) for value in normalizer_state_shape)
            if normalizer_state_shape is not None
            else None
        ),
        "metadata_warnings": warnings,
        "weights_modified": False,
    }
