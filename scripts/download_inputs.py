#!/usr/bin/env python3
"""Download and verify the exact checkpoint and simulator-asset revisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from lerobot_env_fixed_lag.protocol import (
    ASSETS_REPO,
    ASSETS_REVISION,
    BASE_MODEL_REPO,
    BASE_MODEL_REVISION,
    CHECKPOINT_REPO,
    CHECKPOINT_REVISION,
    DATASET_REFERENCE,
    LEROBOT_COMMIT,
)


def download_verified(
    repo_id: str,
    revision: str,
    cache_dir: Path,
    *,
    repo_type: str = "model",
    pin_main_ref: bool = False,
) -> dict[str, Any]:
    api = HfApi()
    info = api.repo_info(repo_id=repo_id, revision=revision, repo_type=repo_type)
    if info.sha != revision:
        raise RuntimeError(f"{repo_id} resolved to {info.sha}, expected {revision}")
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            repo_type=repo_type,
            cache_dir=cache_dir,
        )
    ).resolve()
    if snapshot.name != revision:
        raise RuntimeError(f"snapshot path {snapshot} does not end in pinned revision {revision}")
    local_main_ref = None
    if pin_main_ref:
        local_main_ref = pin_local_hub_ref(snapshot, revision, ref_name="main")
    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "requested_revision": revision,
        "resolved_revision": info.sha,
        "path": str(snapshot),
        "offline_main_ref_pinned": pin_main_ref,
        "offline_main_ref_path": str(local_main_ref) if local_main_ref else None,
    }


def pin_local_hub_ref(snapshot: Path, revision: str, *, ref_name: str) -> Path:
    """Point one project-local Hub ref at an already verified exact snapshot."""
    snapshot = snapshot.resolve()
    if snapshot.parent.name != "snapshots" or snapshot.name != revision:
        raise ValueError(f"snapshot {snapshot} does not match exact revision {revision}")
    repo_cache = snapshot.parent.parent
    ref_path = repo_cache / "refs" / ref_name
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text(revision)
    if ref_path.read_text() != revision:
        raise RuntimeError(f"failed to pin local Hub ref {ref_path} to {revision}")
    return ref_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    cache_dir = root / ".cache" / "huggingface" / "hub"
    cache_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "lerobot_commit": LEROBOT_COMMIT,
        "checkpoint": download_verified(CHECKPOINT_REPO, CHECKPOINT_REVISION, cache_dir),
        "base_model": download_verified(
            BASE_MODEL_REPO,
            BASE_MODEL_REVISION,
            cache_dir,
            pin_main_ref=True,
        ),
        "assets": download_verified(
            ASSETS_REPO, ASSETS_REVISION, cache_dir, repo_type="dataset"
        ),
        "dataset_reference_only": DATASET_REFERENCE,
        "dataset_downloaded": False,
        "checkpoint_training_dataset_revision_claimed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
