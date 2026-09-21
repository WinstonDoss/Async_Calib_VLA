from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from scripts.download_inputs import pin_local_hub_ref


class DownloadInputsTest(unittest.TestCase):
    def test_pins_project_local_main_ref_to_exact_snapshot(self) -> None:
        revision = "a" * 40
        with tempfile.TemporaryDirectory() as directory:
            repo_cache = Path(directory) / "models--owner--repo"
            snapshot = repo_cache / "snapshots" / revision
            snapshot.mkdir(parents=True)

            ref_path = pin_local_hub_ref(snapshot, revision, ref_name="main")

            self.assertEqual(ref_path, repo_cache / "refs" / "main")
            self.assertEqual(ref_path.read_text(), revision)

    def test_ref_pin_rejects_a_snapshot_for_another_revision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            snapshot = Path(directory) / "models--owner--repo" / "snapshots" / ("a" * 40)
            snapshot.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "snapshot"):
                pin_local_hub_ref(snapshot, "b" * 40, ref_name="main")


if __name__ == "__main__":
    unittest.main()
