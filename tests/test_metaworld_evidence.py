from __future__ import annotations

from pathlib import Path

from lerobot_metaworld_baseline.evidence import audit_selected_episodes
from lerobot_metaworld_baseline.protocol import SCORING_SEEDS, episode_protocol


def _manifest(project_root: Path, condition: str, seed: int) -> dict:
    video = project_root / "videos" / condition / f"{seed}.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"video")
    placeholders = 2 if condition == "padded_2" else 0
    return {
        "condition": condition,
        "seed": seed,
        "execution_succeeded": True,
        "metrics_available": True,
        "success": True,
        "return": 1.0,
        "errors": [],
        "video_path": str(video),
        "initial_observation": {
            "image_sha256": f"image-{seed}",
            "state_sha256": f"state-{seed}",
        },
        "actual_visual_inputs": {
            "real": 1,
            "masked_placeholders": placeholders,
            "total": 1 + placeholders,
        },
        "protocol": episode_protocol(condition, seed).to_dict(),
    }


def test_episode_evidence_requires_twenty_valid_paired_videos(tmp_path: Path) -> None:
    manifests = {
        condition: {
            seed: _manifest(tmp_path, condition, seed) for seed in SCORING_SEEDS
        }
        for condition in ("padded_2", "no_padding")
    }

    result = audit_selected_episodes(tmp_path, manifests)

    assert result == {
        "valid": True,
        "manifest_count": 20,
        "video_count": 20,
        "paired_hash_count": 10,
        "errors": [],
    }


def test_episode_evidence_reports_missing_video_and_camera_contract(
    tmp_path: Path,
) -> None:
    manifests = {
        condition: {
            seed: _manifest(tmp_path, condition, seed) for seed in SCORING_SEEDS
        }
        for condition in ("padded_2", "no_padding")
    }
    broken = manifests["no_padding"][1003]
    Path(broken["video_path"]).unlink()
    broken["actual_visual_inputs"]["masked_placeholders"] = 2

    result = audit_selected_episodes(tmp_path, manifests)

    assert result["valid"] is False
    assert any("missing or empty video" in error for error in result["errors"])
    assert any("visual-input contract" in error for error in result["errors"])
