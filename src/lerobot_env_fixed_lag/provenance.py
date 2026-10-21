"""Deterministic source snapshots for evaluation provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from typing import Any


_ROOT_SOURCE_NAMES = {
    ".gitignore",
    "README.md",
    "environment.yml",
    "environment.metaworld.yml",
    "pyproject.toml",
}
_SOURCE_DIRECTORIES = ("src", "scripts", "tests")


def _source_paths(project_root: Path) -> list[Path]:
    paths = [
        project_root / name
        for name in sorted(_ROOT_SOURCE_NAMES)
        if (project_root / name).is_file()
    ]
    for directory_name in _SOURCE_DIRECTORIES:
        directory = project_root / directory_name
        if not directory.is_dir():
            continue
        paths.extend(
            path
            for path in directory.rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix not in {".pyc", ".pyo"}
        )
    return sorted(paths, key=lambda path: path.relative_to(project_root).as_posix())


def snapshot_project_sources(project_root: Path, output_dir: Path) -> dict[str, Any]:
    """Copy project-owned sources and return deterministic SHA-256 evidence."""
    project_root = project_root.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    files = []
    tree_hasher = hashlib.sha256()
    for source in _source_paths(project_root):
        relative = source.relative_to(project_root)
        content = source.read_bytes()
        digest = hashlib.sha256(content).hexdigest()
        destination = output_dir / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        relative_text = relative.as_posix()
        files.append({"path": relative_text, "size": len(content), "sha256": digest})
        tree_hasher.update(relative_text.encode("utf-8"))
        tree_hasher.update(b"\0")
        tree_hasher.update(bytes.fromhex(digest))
        tree_hasher.update(b"\n")
    if not files:
        raise RuntimeError(f"no project source files found under {project_root}")
    return {"tree_sha256": tree_hasher.hexdigest(), "files": files}
