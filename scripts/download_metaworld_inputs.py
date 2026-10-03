#!/usr/bin/env python3
"""Download and verify every immutable input for the MetaWorld baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from lerobot_metaworld_baseline.protocol import (
    CHECKPOINT,
    CURRENT_DATASET_PROVENANCE,
    LEROBOT_REVISION,
    VLM,
)


def pin_local_hub_ref(snapshot: Path, revision: str, *, ref_name: str) -> Path:
    snapshot = snapshot.resolve()
    if snapshot.parent.name != "snapshots" or snapshot.name != revision:
        raise ValueError(
            f"snapshot {snapshot} does not match exact revision {revision}"
        )
    ref_path = snapshot.parent.parent / "refs" / ref_name
    ref_path.parent.mkdir(parents=True, exist_ok=True)
    ref_path.write_text(revision)
    if ref_path.read_text() != revision:
        raise RuntimeError(f"failed to pin local Hub ref {ref_path}")
    return ref_path


def hash_snapshot(snapshot: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    tree = hashlib.sha256()
    for path in sorted(
        (candidate for candidate in snapshot.rglob("*") if candidate.is_file()),
        key=lambda candidate: candidate.relative_to(snapshot).as_posix(),
    ):
        relative = path.relative_to(snapshot).as_posix()
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as source:
            while chunk := source.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
        hex_digest = digest.hexdigest()
        files.append({"path": relative, "size": size, "sha256": hex_digest})
        tree.update(relative.encode("utf-8"))
        tree.update(b"\0")
        tree.update(bytes.fromhex(hex_digest))
        tree.update(b"\n")
    if not files:
        raise RuntimeError(f"snapshot {snapshot} contains no files")
    return {"tree_sha256": tree.hexdigest(), "files": files}


def download_verified(
    repo_id: str,
    revision: str,
    cache_dir: Path,
    *,
    repo_type: str = "model",
    allow_patterns: list[str] | None = None,
    pin_main_ref: bool = False,
) -> dict[str, Any]:
    info = HfApi().repo_info(
        repo_id=repo_id, revision=revision, repo_type=repo_type
    )
    if info.sha != revision:
        raise RuntimeError(f"{repo_id} resolved to {info.sha}, expected {revision}")
    snapshot = Path(
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            repo_type=repo_type,
            cache_dir=cache_dir,
            allow_patterns=allow_patterns,
        )
    ).resolve()
    if snapshot.name != revision:
        raise RuntimeError(
            f"snapshot path {snapshot} does not end in pinned revision {revision}"
        )
    local_ref = (
        pin_local_hub_ref(snapshot, revision, ref_name="main")
        if pin_main_ref
        else None
    )
    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "requested_revision": revision,
        "resolved_revision": info.sha,
        "path": str(snapshot),
        "allow_patterns": allow_patterns,
        "offline_main_ref_path": str(local_ref) if local_ref else None,
        "content": hash_snapshot(snapshot),
    }


def verify_lerobot_checkout(path: Path) -> dict[str, Any]:
    head = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != LEROBOT_REVISION:
        raise RuntimeError(
            f"LeRobot checkout is {head}, expected {LEROBOT_REVISION}"
        )
    status = subprocess.run(
        ["git", "-C", str(path), "status", "--short"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError("LeRobot checkout must be clean for scored evaluation")
    return {"path": str(path.resolve()), "commit": head, "clean": True}


def verify_existing_manifest(manifest: dict[str, Any]) -> dict[str, Any]:
    snapshots: dict[str, Any] = {}
    for name in (
        "checkpoint",
        "vlm",
        "dataset_metadata_current_provenance_only",
    ):
        if name not in manifest:
            continue
        expected = manifest[name]["content"]
        observed = hash_snapshot(Path(manifest[name]["path"]))
        snapshots[name] = {
            "path": manifest[name]["path"],
            "expected_tree_sha256": expected["tree_sha256"],
            "observed_tree_sha256": observed["tree_sha256"],
            "unchanged": observed == expected,
        }
    return {
        "schema_version": 1,
        "all_unchanged": bool(snapshots)
        and all(value["unchanged"] for value in snapshots.values()),
        "snapshots": snapshots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--lerobot-checkout", type=Path)
    parser.add_argument("--verify-existing", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.verify_existing is not None:
        verification = verify_existing_manifest(
            json.loads(args.verify_existing.read_text())
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(verification, indent=2, sort_keys=True) + "\n"
        )
        print(json.dumps(verification, indent=2, sort_keys=True))
        if not verification["all_unchanged"]:
            raise RuntimeError("one or more pinned snapshots changed during evaluation")
        return

    if args.project_root is None or args.lerobot_checkout is None:
        parser.error(
            "--project-root and --lerobot-checkout are required when downloading"
        )

    cache_dir = args.project_root.resolve() / ".cache" / "huggingface" / "hub"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "lerobot": verify_lerobot_checkout(args.lerobot_checkout.resolve()),
        "checkpoint": download_verified(
            CHECKPOINT.repo_id, CHECKPOINT.revision, cache_dir
        ),
        "vlm": download_verified(
            VLM.repo_id,
            VLM.revision,
            cache_dir,
            pin_main_ref=True,
        ),
        "dataset_metadata_current_provenance_only": download_verified(
            CURRENT_DATASET_PROVENANCE.repo_id,
            CURRENT_DATASET_PROVENANCE.revision,
            cache_dir,
            repo_type="dataset",
            allow_patterns=["meta/**", "README.md"],
        ),
        "checkpoint_training_dataset_revision": None,
        "checkpoint_training_dataset_revision_claimed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
