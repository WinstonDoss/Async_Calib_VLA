from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from scripts.download_metaworld_inputs import (
    hash_snapshot,
    pin_local_hub_ref,
    verify_existing_manifest,
)


def test_pin_local_ref_requires_and_records_exact_revision(tmp_path: Path) -> None:
    revision = "a" * 40
    snapshot = tmp_path / "models--owner--repo" / "snapshots" / revision
    snapshot.mkdir(parents=True)

    ref = pin_local_hub_ref(snapshot, revision, ref_name="main")

    assert ref.read_text() == revision
    with pytest.raises(ValueError, match="exact revision"):
        pin_local_hub_ref(snapshot, "b" * 40, ref_name="main")


def test_hash_snapshot_records_each_file_and_stable_tree_digest(tmp_path: Path) -> None:
    (tmp_path / "nested").mkdir()
    (tmp_path / "config.json").write_text("{}\n")
    (tmp_path / "nested" / "weights.bin").write_bytes(b"weights")

    result = hash_snapshot(tmp_path)

    assert [item["path"] for item in result["files"]] == [
        "config.json",
        "nested/weights.bin",
    ]
    assert result["files"][1]["sha256"] == hashlib.sha256(b"weights").hexdigest()
    assert len(result["tree_sha256"]) == 64


def test_verify_existing_manifest_detects_post_run_mutation(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    weights = checkpoint / "model.safetensors"
    weights.write_bytes(b"original")
    manifest = {
        "checkpoint": {"path": str(checkpoint), "content": hash_snapshot(checkpoint)},
    }

    assert verify_existing_manifest(manifest)["all_unchanged"] is True
    weights.write_bytes(b"mutated")
    evidence = verify_existing_manifest(manifest)
    assert evidence["all_unchanged"] is False
    assert evidence["snapshots"]["checkpoint"]["unchanged"] is False
