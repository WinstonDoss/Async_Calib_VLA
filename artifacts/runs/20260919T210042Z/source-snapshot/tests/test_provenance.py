from __future__ import annotations

import hashlib
from pathlib import Path
import tempfile
import unittest

from lerobot_env_fixed_lag.provenance import snapshot_project_sources


class ProvenanceTest(unittest.TestCase):
    def test_snapshots_sources_with_per_file_and_tree_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            output = Path(directory) / "snapshot"
            (root / "src" / "pkg").mkdir(parents=True)
            (root / "scripts").mkdir()
            (root / "src" / "pkg" / "module.py").write_text("VALUE = 1\n")
            (root / "scripts" / "run.sh").write_text("#!/bin/sh\n")
            (root / "README.md").write_text("proof\n")
            (root / "artifacts").mkdir()
            (root / "artifacts" / "ignored.txt").write_text("ignore me")

            result = snapshot_project_sources(root, output)

            names = [entry["path"] for entry in result["files"]]
            self.assertEqual(names, ["README.md", "scripts/run.sh", "src/pkg/module.py"])
            self.assertEqual(
                result["files"][0]["sha256"],
                hashlib.sha256(b"proof\n").hexdigest(),
            )
            self.assertEqual((output / "src" / "pkg" / "module.py").read_text(), "VALUE = 1\n")
            self.assertEqual(len(result["tree_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
