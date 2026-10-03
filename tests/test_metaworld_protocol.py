from __future__ import annotations

from dataclasses import FrozenInstanceError, asdict

import pytest

from lerobot_metaworld_baseline.protocol import (
    CHECKPOINT,
    CURRENT_DATASET_PROVENANCE,
    LEROBOT_REVISION,
    METAWORLD_VERSION,
    SCORING_SEEDS,
    VLM,
    Condition,
    episode_protocol,
)


def test_protocol_pins_and_seed_schedule_are_exact() -> None:
    assert LEROBOT_REVISION == "5aa74557f84c54d4b458f8b9643c5aa2982acfed"
    assert METAWORLD_VERSION == "3.0.0"
    assert asdict(CHECKPOINT) == {
        "repo_id": "lerobot/smolvla_metaworld",
        "revision": "cd6778d2cfa724c1bf5fc637490548e54d81dc4c",
    }
    assert asdict(VLM) == {
        "repo_id": "HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
        "revision": "7b375e1b73b11138ff12fe22c8f2822d8fe03467",
    }
    assert asdict(CURRENT_DATASET_PROVENANCE) == {
        "repo_id": "lerobot/metaworld_mt50",
        "revision": "b46a1c185a2368660650a82ac5a5083a56722f48",
    }
    assert SCORING_SEEDS == tuple(range(1000, 1010))


def test_conditions_only_change_empty_camera_intervention() -> None:
    padded = episode_protocol(Condition.PADDED_2, 1000)
    unpadded = episode_protocol(Condition.NO_PADDING, 1000)

    assert padded.runtime_overrides() == {"empty_cameras": 2}
    assert unpadded.runtime_overrides() == {"empty_cameras": 0}

    padded_shared = padded.shared_settings()
    unpadded_shared = unpadded.shared_settings()
    assert padded_shared == unpadded_shared
    assert padded_shared == {
        "seed": 1000,
        "task": "metaworld-push-v3",
        "task_description": "Push the puck to a goal",
        "rename_map": {"observation.image": "observation.images.camera1"},
        "batch_size": 1,
        "n_episodes": 1,
        "use_async_envs": False,
        "device": "cuda",
    }


def test_episode_protocol_is_immutable_and_validates_scoring_seed() -> None:
    protocol = episode_protocol("padded_2", 1009)
    assert protocol.condition is Condition.PADDED_2

    with pytest.raises(FrozenInstanceError):
        protocol.seed = 1000  # type: ignore[misc]

    with pytest.raises(ValueError, match="1000 through 1009"):
        episode_protocol("no_padding", 999)

    with pytest.raises(ValueError, match="unknown condition"):
        episode_protocol("two_real_cameras", 1000)


def test_protocol_serialization_preserves_declared_and_derived_inputs() -> None:
    serialized = episode_protocol("padded_2", 1001).to_dict()

    assert serialized["schema_version"] == 1
    assert serialized["condition"] == "padded_2"
    assert serialized["empty_cameras"] == 2
    assert serialized["expected_visual_inputs"] == {
        "real": 1,
        "masked_placeholders": 2,
        "total": 3,
    }
    assert serialized["checkpoint"] == asdict(CHECKPOINT)
    assert serialized["vlm"] == asdict(VLM)

