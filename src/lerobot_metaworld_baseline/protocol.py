"""Immutable constants and builders for the MetaWorld comparison protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


LEROBOT_REVISION = "5aa74557f84c54d4b458f8b9643c5aa2982acfed"
METAWORLD_VERSION = "3.0.0"
SCORING_SEEDS = tuple(range(1000, 1010))


@dataclass(frozen=True)
class RevisionPin:
    """A Hugging Face repository pinned to an immutable revision."""

    repo_id: str
    revision: str


CHECKPOINT = RevisionPin(
    repo_id="lerobot/smolvla_metaworld",
    revision="cd6778d2cfa724c1bf5fc637490548e54d81dc4c",
)
VLM = RevisionPin(
    repo_id="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    revision="7b375e1b73b11138ff12fe22c8f2822d8fe03467",
)
CURRENT_DATASET_PROVENANCE = RevisionPin(
    repo_id="lerobot/metaworld_mt50",
    revision="b46a1c185a2368660650a82ac5a5083a56722f48",
)


class Condition(str, Enum):
    """The sole experimental intervention: how many empty cameras to add."""

    PADDED_2 = "padded_2"
    NO_PADDING = "no_padding"


@dataclass(frozen=True)
class EpisodeProtocol:
    """One independent evaluation episode with all shared settings explicit."""

    condition: Condition
    seed: int

    @property
    def empty_cameras(self) -> int:
        return 2 if self.condition is Condition.PADDED_2 else 0

    def runtime_overrides(self) -> dict[str, int]:
        """Return only the condition-dependent evaluator override."""
        return {"empty_cameras": self.empty_cameras}

    def shared_settings(self) -> dict[str, Any]:
        """Return settings that must remain identical between conditions."""
        return {
            "seed": self.seed,
            "task": "metaworld-push-v3",
            "task_description": "Push the puck to a goal",
            "rename_map": {
                "observation.image": "observation.images.camera1",
            },
            "batch_size": 1,
            "n_episodes": 1,
            "use_async_envs": False,
            "device": "cuda",
        }

    def to_dict(self) -> dict[str, Any]:
        placeholders = self.empty_cameras
        return {
            "schema_version": 1,
            "condition": self.condition.value,
            **self.shared_settings(),
            **self.runtime_overrides(),
            "expected_visual_inputs": {
                "real": 1,
                "masked_placeholders": placeholders,
                "total": 1 + placeholders,
            },
            "lerobot_revision": LEROBOT_REVISION,
            "metaworld_version": METAWORLD_VERSION,
            "checkpoint": asdict(CHECKPOINT),
            "vlm": asdict(VLM),
            "current_dataset_provenance": asdict(CURRENT_DATASET_PROVENANCE),
        }


def episode_protocol(condition: Condition | str, seed: int) -> EpisodeProtocol:
    """Build a validated, immutable single-episode protocol."""
    try:
        normalized_condition = Condition(condition)
    except ValueError as exc:
        choices = ", ".join(item.value for item in Condition)
        raise ValueError(f"unknown condition {condition!r}; expected one of {choices}") from exc
    if seed not in SCORING_SEEDS:
        raise ValueError("scoring seed must be 1000 through 1009 inclusive")
    return EpisodeProtocol(condition=normalized_condition, seed=seed)

