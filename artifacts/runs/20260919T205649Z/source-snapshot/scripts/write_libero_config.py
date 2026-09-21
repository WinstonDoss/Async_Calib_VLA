#!/usr/bin/env python3
"""Write an isolated LIBERO path configuration without importing LIBERO."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path

import yaml


def package_root() -> Path:
    distribution = importlib.metadata.distribution("hf-libero")
    candidate = Path(distribution.locate_file("libero/libero")).resolve()
    if not (candidate / "bddl_files").is_dir() or not (candidate / "init_files").is_dir():
        raise RuntimeError(f"hf-libero package data is incomplete at {candidate}")
    return candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--config-dir", type=Path, required=True)
    args = parser.parse_args()

    root = args.project_root.resolve()
    inputs = json.loads(args.inputs.read_text())
    assets_snapshot = Path(inputs["assets"]["path"])
    assets_path = assets_snapshot / "assets" if (assets_snapshot / "assets").is_dir() else assets_snapshot
    libero_root = package_root()
    config = {
        "benchmark_root": str(libero_root),
        "bddl_files": str(libero_root / "bddl_files"),
        "init_states": str(libero_root / "init_files"),
        "datasets": str(root / ".cache" / "libero" / "datasets"),
        "assets": str(assets_path),
    }
    for key in ("bddl_files", "init_states", "assets"):
        if not Path(config[key]).exists():
            raise RuntimeError(f"configured {key} path does not exist: {config[key]}")
    Path(config["datasets"]).mkdir(parents=True, exist_ok=True)
    args.config_dir.mkdir(parents=True, exist_ok=True)
    output = args.config_dir / "config.yaml"
    output.write_text(yaml.safe_dump(config, sort_keys=True))
    print(output)


if __name__ == "__main__":
    main()
