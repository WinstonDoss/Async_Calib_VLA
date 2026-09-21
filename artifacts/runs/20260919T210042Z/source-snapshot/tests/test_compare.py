from __future__ import annotations

import unittest

from lerobot_env_fixed_lag.compare import compare_runs, wilson_interval


def manifest(condition: str, lag: int, successes: list[bool]) -> dict:
    seeds = list(range(1000, 1000 + len(successes)))
    return {
        "condition": condition,
        "protocol": {
            "task_suite": "libero_spatial",
            "task_id": 0,
            "task": "pick up the black bowl between the plate and the ramekin and place it on the plate",
            "episode_count": len(successes),
            "checkpoint": "lerobot/smolvla_libero",
            "checkpoint_revision": "31d453f7edd78c839a8bbc39744a292686daf0de",
            "fps": 20,
            "episode_length": 280,
            "hard_reset": True,
            "init_states": True,
            "batch_size": 1,
            "use_async_envs": False,
            "control_mode": "relative",
            "n_action_steps": 50,
            "visual_lag_steps": lag,
        },
        "seeds": seeds,
        "successes": successes,
        "episodes": [
            {"episode_index": index, "seed": seed, "success": success, "observed_env": {}}
            for index, (seed, success) in enumerate(zip(seeds, successes, strict=True))
        ],
    }


class ComparisonTest(unittest.TestCase):
    def test_wilson_interval_contains_observed_rate(self) -> None:
        low, high = wilson_interval(12, 20)
        self.assertLess(low, 0.6)
        self.assertGreater(high, 0.6)
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_compares_paired_runs(self) -> None:
        clean = [True] * 12 + [False] * 8
        lagged = [True] * 7 + [False] * 5 + [True] + [False] * 7
        clean_manifest = manifest("clean", 0, clean)
        lagged_manifest = manifest("lagged", 10, lagged)
        clean_manifest["protocol"]["visual_lag_seconds"] = 0.0
        lagged_manifest["protocol"]["visual_lag_seconds"] = 0.5

        result = compare_runs(clean_manifest, lagged_manifest)

        self.assertEqual(result["clean"]["success_count"], 12)
        self.assertEqual(result["lagged"]["success_count"], 8)
        self.assertAlmostEqual(result["absolute_change_percentage_points"], -20.0)
        self.assertEqual(result["paired"]["clean_only_success_seeds"], [1007, 1008, 1009, 1010, 1011])
        self.assertEqual(result["paired"]["lagged_only_success_seeds"], [1012])
        self.assertTrue(result["clean_gate_met"])
        self.assertTrue(result["degradation_threshold_met"])
        self.assertFalse(result["statistical_significance_claimed"])

    def test_rejects_unpaired_or_mismatched_protocols(self) -> None:
        clean = manifest("clean", 0, [True, False])
        lagged = manifest("lagged", 10, [False, False])
        lagged["seeds"] = [1000, 1002]
        with self.assertRaisesRegex(ValueError, "seed"):
            compare_runs(clean, lagged)

        lagged = manifest("lagged", 10, [False, False])
        lagged["protocol"]["fps"] = 30
        with self.assertRaisesRegex(ValueError, "fps"):
            compare_runs(clean, lagged)

    def test_requires_clean_zero_lag_and_delayed_nonzero_lag(self) -> None:
        with self.assertRaisesRegex(ValueError, "zero visual lag"):
            compare_runs(manifest("clean", 1, [True]), manifest("lagged", 10, [False]))
        with self.assertRaisesRegex(ValueError, "positive visual lag"):
            compare_runs(manifest("clean", 0, [True]), manifest("lagged", 0, [False]))

    def test_requires_condition_episode_count_and_episode_records(self) -> None:
        clean = manifest("lagged", 0, [True, False])
        with self.assertRaisesRegex(ValueError, "condition"):
            compare_runs(clean, manifest("lagged", 10, [False, False]))

        clean = manifest("clean", 0, [True, False])
        clean["protocol"]["episode_count"] = 3
        with self.assertRaisesRegex(ValueError, "episode_count"):
            compare_runs(clean, manifest("lagged", 10, [False, False]))

        clean = manifest("clean", 0, [True, False])
        clean["episodes"][1]["seed"] = 1002
        with self.assertRaisesRegex(ValueError, "episode records"):
            compare_runs(clean, manifest("lagged", 10, [False, False]))


if __name__ == "__main__":
    unittest.main()
