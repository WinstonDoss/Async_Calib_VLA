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


def runtime_evidence(protocol: dict, condition: str) -> dict:
    checkpoint_path = f"/cache/snapshots/{protocol['checkpoint_revision']}"
    output_dir = f"/runs/{condition}"
    resolved_config = {
        "env": {
            "task": protocol["task_suite"],
            "task_ids": [protocol["task_id"]],
            "fps": protocol["fps"],
            "episode_length": protocol["episode_length"],
            "obs_type": protocol["obs_type"],
            "init_states": protocol["init_states"],
            "hard_reset": protocol["hard_reset"],
            "observation_height": protocol["observation_height"],
            "observation_width": protocol["observation_width"],
            "control_mode": protocol["control_mode"],
            "camera_name": ",".join(protocol["camera_names"]),
            "visual_lag_steps": protocol["visual_lag_steps"],
        },
        "eval": {
            "batch_size": protocol["batch_size"],
            "n_episodes": protocol["episode_count"],
            "use_async_envs": protocol["use_async_envs"],
        },
        "policy": {
            "pretrained_path": checkpoint_path,
            "pretrained_revision": None,
            "n_action_steps": protocol["n_action_steps"],
            "chunk_size": protocol["chunk_size"],
            "device": "cuda",
            "use_amp": False,
            "vlm_model_name": protocol["base_model"],
        },
        "output_dir": output_dir,
        "rename_map": protocol["rename_map"],
        "seed": protocol["seed_start"],
        "trust_remote_code": False,
        "runtime_types": {
            "env_type": "libero_fixed_lag",
            "policy_type": "smolvla",
            "env_class": "lerobot_env_fixed_lag.config.FixedLagLiberoEnvConfig",
            "policy_class": "lerobot.policies.smolvla.configuration_smolvla.SmolVLAConfig",
        },
    }
    verified_inputs = {
        "lerobot_commit": protocol["lerobot_commit"],
        "checkpoint": {
            "repo_id": protocol["checkpoint"],
            "requested_revision": protocol["checkpoint_revision"],
            "resolved_revision": protocol["checkpoint_revision"],
            "path": checkpoint_path,
        },
        "base_model": {
            "repo_id": protocol["base_model"],
            "requested_revision": protocol["base_model_revision"],
            "resolved_revision": protocol["base_model_revision"],
            "offline_main_ref_pinned": True,
        },
        "assets": {
            "repo_id": protocol["assets"],
            "requested_revision": protocol["assets_revision"],
            "resolved_revision": protocol["assets_revision"],
        },
        "dataset_reference_only": protocol["dataset_reference_only"],
        "dataset_downloaded": False,
        "checkpoint_training_dataset_revision_claimed": False,
    }
    return {
        "resolved_config": resolved_config,
        "verified_inputs": verified_inputs,
        "output_dir": output_dir,
    }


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
            **runtime_evidence(protocol, "clean"),
        )

        self.assertEqual(result["successes"], [True, False, True])
        self.assertEqual(result["seeds"], [1000, 1001, 1002])
        self.assertEqual(result["protocol"]["visual_lag_steps"], 0)
        self.assertEqual(result["resolved_runtime"]["n_action_steps"], 50)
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
                **runtime_evidence(protocol, "clean"),
            )

        eval_info["per_task"][0]["task_group"] = "libero_spatial"
        with self.assertRaisesRegex(ValueError, "episode"):
            extract_run_manifest(
                eval_info,
                condition="clean",
                protocol=(protocol := smoke_protocol(0, episode_count=2)),
                reset_audit=reset_audit(protocol, [1000, 1001]),
                **runtime_evidence(protocol, "clean"),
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
                **runtime_evidence(protocol, "clean"),
            )

        audit = reset_audit(protocol, [1000, 1001])
        audit[1]["fps"] = 30
        with self.assertRaisesRegex(ValueError, "runtime config"):
            extract_run_manifest(
                eval_info,
                condition="clean",
                protocol=protocol,
                reset_audit=audit,
                **runtime_evidence(protocol, "clean"),
            )


if __name__ == "__main__":
    unittest.main()
