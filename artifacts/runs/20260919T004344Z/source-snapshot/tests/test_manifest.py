from __future__ import annotations

import unittest

from lerobot_env_fixed_lag.manifest import extract_run_manifest
from lerobot_env_fixed_lag.protocol import smoke_protocol


def reset_audit(protocol: dict, seeds: list[int]) -> list[dict]:
    return [
        {
            "event": "reset",
            "episode_index": index,
            "seed": seed,
            "task_suite": protocol["task_suite"],
            "task_id": protocol["task_id"],
            "task": protocol["task"],
            "fps": protocol["fps"],
            "episode_length": protocol["episode_length"],
            "configured_episode_length": protocol["episode_length"],
            "hard_reset": protocol["hard_reset"],
            "init_states": protocol["init_states"],
            "control_mode": protocol["control_mode"],
            "obs_type": protocol["obs_type"],
            "observation_height": protocol["observation_height"],
            "observation_width": protocol["observation_width"],
            "camera_names": protocol["camera_names"],
            "visual_lag_steps": protocol["visual_lag_steps"],
            "history_capacity": protocol["visual_lag_steps"] + 1,
        }
        for index, seed in enumerate(seeds)
    ]


class ManifestTest(unittest.TestCase):
    def test_extracts_ordered_task_successes(self) -> None:
        eval_info = {
            "per_task": [
                {
                    "task_group": "libero_spatial",
                    "task_id": 0,
                    "metrics": {"successes": [True, False, True]},
                }
            ],
            "overall": {"n_episodes": 3, "n_success": 2},
        }
        protocol = smoke_protocol(visual_lag_steps=0, episode_count=3)

        result = extract_run_manifest(
            eval_info,
            condition="clean",
            protocol=protocol,
            reset_audit=reset_audit(protocol, [1000, 1001, 1002]),
        )

        self.assertEqual(result["successes"], [True, False, True])
        self.assertEqual(result["seeds"], [1000, 1001, 1002])
        self.assertEqual(result["protocol"]["visual_lag_steps"], 0)
        self.assertEqual(result["episodes"][1]["seed"], 1001)
        self.assertFalse(result["episodes"][1]["success"])
        self.assertEqual(result["episodes"][1]["observed_env"]["fps"], 20)

    def test_rejects_wrong_task_or_episode_count(self) -> None:
        eval_info = {
            "per_task": [
                {
                    "task_group": "libero_goal",
                    "task_id": 0,
                    "metrics": {"successes": [True]},
                }
            ],
            "overall": {"n_episodes": 1, "n_success": 1},
        }
        with self.assertRaisesRegex(ValueError, "task_group"):
            extract_run_manifest(
                eval_info,
                condition="clean",
                protocol=(protocol := smoke_protocol(0, episode_count=1)),
                reset_audit=reset_audit(protocol, [1000]),
            )

        eval_info["per_task"][0]["task_group"] = "libero_spatial"
        with self.assertRaisesRegex(ValueError, "episode"):
            extract_run_manifest(
                eval_info,
                condition="clean",
                protocol=(protocol := smoke_protocol(0, episode_count=2)),
                reset_audit=reset_audit(protocol, [1000, 1001]),
            )

    def test_rejects_inferred_or_mismatched_runtime_seeds_and_config(self) -> None:
        eval_info = {
            "per_task": [
                {
                    "task_group": "libero_spatial",
                    "task_id": 0,
                    "metrics": {"successes": [True, False]},
                }
            ],
            "overall": {"n_episodes": 2, "n_success": 1},
        }
        protocol = smoke_protocol(0, episode_count=2)
        audit = reset_audit(protocol, [1000, 1002])
        with self.assertRaisesRegex(ValueError, "recorded seeds"):
            extract_run_manifest(
                eval_info,
                condition="clean",
                protocol=protocol,
                reset_audit=audit,
            )

        audit = reset_audit(protocol, [1000, 1001])
        audit[1]["fps"] = 30
        with self.assertRaisesRegex(ValueError, "runtime config"):
            extract_run_manifest(
                eval_info,
                condition="clean",
                protocol=protocol,
                reset_audit=audit,
            )


if __name__ == "__main__":
    unittest.main()
