"""Immutable identifiers and evaluation settings for the smoke test."""

from __future__ import annotations

from typing import Any


LEROBOT_COMMIT = "5aa74557f84c54d4b458f8b9643c5aa2982acfed"
CHECKPOINT_REPO = "lerobot/smolvla_libero"
CHECKPOINT_REVISION = "31d453f7edd78c839a8bbc39744a292686daf0de"
BASE_MODEL_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
BASE_MODEL_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
ASSETS_REPO = "lerobot/libero-assets"
ASSETS_REVISION = "0b3ea86be5fe169d0fd036ae63d1070ec09e90f6"
DATASET_REFERENCE = "lerobot/libero@a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
TASK_DESCRIPTION = (
    "pick up the black bowl between the plate and the ramekin and place it on the plate"
)
RENAME_MAP = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}


def smoke_protocol(visual_lag_steps: int, *, episode_count: int = 20) -> dict[str, Any]:
    """Return the exact non-tunable protocol, parameterized only by visual lag."""
    return {
        "task_suite": "libero_spatial",
        "task_id": 0,
        "task": TASK_DESCRIPTION,
        "episode_count": episode_count,
        "seed_start": 1000,
        "checkpoint": CHECKPOINT_REPO,
        "checkpoint_revision": CHECKPOINT_REVISION,
        "base_model": BASE_MODEL_REPO,
        "base_model_revision": BASE_MODEL_REVISION,
        "lerobot_commit": LEROBOT_COMMIT,
        "assets": ASSETS_REPO,
        "assets_revision": ASSETS_REVISION,
        "dataset_reference_only": DATASET_REFERENCE,
        "fps": 20,
        "episode_length": 280,
        "hard_reset": True,
        "init_states": True,
        "batch_size": 1,
        "use_async_envs": False,
        "control_mode": "relative",
        "obs_type": "pixels_agent_pos",
        "n_action_steps": 50,
        "chunk_size": 50,
        "observation_height": 360,
        "observation_width": 360,
        "camera_names": ["agentview_image", "robot0_eye_in_hand_image"],
        "rename_map": RENAME_MAP.copy(),
        "visual_lag_steps": visual_lag_steps,
        "visual_lag_seconds": visual_lag_steps / 20,
    }
