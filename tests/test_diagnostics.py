from __future__ import annotations

import unittest

import torch

from lerobot_env_fixed_lag.diagnostics import validate_processed_tensors


class ProcessedTensorDiagnosticTest(unittest.TestCase):
    def test_accepts_actual_eight_state_dimensions_and_two_cameras(self) -> None:
        processed = {
            "observation.state": torch.zeros(1, 8),
            "observation.images.image": torch.zeros(1, 3, 360, 360),
            "observation.images.image2": torch.zeros(1, 3, 360, 360),
        }
        stale_metadata = {
            "observation.state": (6,),
            "observation.images.image": (3, 256, 256),
            "observation.images.image2": (3, 256, 256),
            "observation.images.image3": (3, 256, 256),
        }

        report = validate_processed_tensors(
            processed,
            policy_input_metadata=stale_metadata,
            normalizer_state_shape=(8,),
        )

        self.assertTrue(report["valid"])
        self.assertEqual(report["actual_state_shape"], [1, 8])
        self.assertEqual(len(report["actual_camera_keys"]), 2)
        self.assertEqual(len(report["metadata_warnings"]), 2)

    def test_rejects_wrong_live_state_or_camera_set(self) -> None:
        with self.assertRaisesRegex(ValueError, "state"):
            validate_processed_tensors(
                {
                    "observation.state": torch.zeros(1, 6),
                    "observation.images.image": torch.zeros(1, 3, 360, 360),
                    "observation.images.image2": torch.zeros(1, 3, 360, 360),
                }
            )
        with self.assertRaisesRegex(ValueError, "camera"):
            validate_processed_tensors(
                {
                    "observation.state": torch.zeros(1, 8),
                    "observation.images.image": torch.zeros(1, 3, 360, 360),
                }
            )

    def test_rejects_incompatible_normalizer_state(self) -> None:
        with self.assertRaisesRegex(ValueError, "normalizer"):
            validate_processed_tensors(
                {
                    "observation.state": torch.zeros(1, 8),
                    "observation.images.image": torch.zeros(1, 3, 360, 360),
                    "observation.images.image2": torch.zeros(1, 3, 360, 360),
                },
                normalizer_state_shape=(6,),
            )


if __name__ == "__main__":
    unittest.main()
