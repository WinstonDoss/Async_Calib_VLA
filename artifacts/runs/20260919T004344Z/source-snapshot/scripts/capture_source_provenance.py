#!/usr/bin/env python3
"""Bind one evaluation run to its imported code and a project source snapshot."""

from __future__ import annotations

import argparse
from importlib import metadata
import json
from pathlib import Path
import subprocess

import lerobot
import lerobot_env_fixed_lag

from lerobot_env_fixed_lag.protocol import LEROBOT_COMMIT
from lerobot_env_fixed_lag.provenance import snapshot_project_sources


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _direct_url(distribution_name: str) -> dict | None:
    raw = metadata.distribution(distribution_name).read_text("direct_url.json")
    return json.loads(raw) if raw else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    checkout = (project_root / ".external" / "lerobot").resolve()
    lerobot_file = Path(lerobot.__file__).resolve()
    plugin_file = Path(lerobot_env_fixed_lag.__file__).resolve()
    if not lerobot_file.is_relative_to(checkout):
        raise RuntimeError(f"imported LeRobot is outside pinned checkout: {lerobot_file}")
    if not plugin_file.is_relative_to(project_root / "src"):
        raise RuntimeError(f"imported plugin is outside project source tree: {plugin_file}")

    checkout_commit = _git(checkout, "rev-parse", "HEAD")
    checkout_status = _git(checkout, "status", "--porcelain")
    if checkout_commit != LEROBOT_COMMIT:
        raise RuntimeError(f"LeRobot checkout is {checkout_commit}, expected {LEROBOT_COMMIT}")
    if checkout_status:
        raise RuntimeError(f"LeRobot checkout is dirty:\n{checkout_status}")

    result = {
        "imported_modules": {
            "lerobot": str(lerobot_file),
            "lerobot_env_fixed_lag": str(plugin_file),
        },
        "editable_install_metadata": {
            "lerobot": _direct_url("lerobot"),
            "lerobot_env_fixed_lag": _direct_url("lerobot-env-fixed-lag"),
        },
        "lerobot_checkout": {
            "path": str(checkout),
            "commit": checkout_commit,
            "clean": True,
        },
        "project_git_status": _git(project_root, "status", "--short", "--", ".").splitlines(),
        "project_sources": snapshot_project_sources(project_root, args.snapshot_dir),
        "source_snapshot": str(args.snapshot_dir.resolve()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
