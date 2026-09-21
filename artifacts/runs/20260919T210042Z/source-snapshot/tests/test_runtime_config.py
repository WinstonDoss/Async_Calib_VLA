from __future__ import annotations

import unittest

from lerobot_env_fixed_lag.protocol import smoke_protocol
from lerobot_env_fixed_lag.runtime_config import validate_resolved_run_config


def resolved_config(protocol: dict, checkpoint_path: str, output_dir: str) -> dict:
    return {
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


def verified_inputs(protocol: dict, checkpoint_path: str) -> dict:
    return {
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


class ResolvedRuntimeConfigTest(unittest.TestCase):
    def test_validates_resolved_evaluator_policy_and_input_pins(self) -> None:
        protocol = smoke_protocol(10, episode_count=20)
        checkpoint_path = f"/cache/snapshots/{protocol['checkpoint_revision']}"
        config = resolved_config(protocol, checkpoint_path, "/runs/lagged")

        result = validate_resolved_run_config(
            config,
            verified_inputs(protocol, checkpoint_path),
            protocol,
            output_dir="/runs/lagged",
        )

        self.assertEqual(result["checkpoint_path"], checkpoint_path)
        self.assertEqual(result["checkpoint_revision"], protocol["checkpoint_revision"])
        self.assertEqual(result["batch_size"], 1)
        self.assertEqual(result["n_action_steps"], 50)
        self.assertEqual(result["rename_map"], protocol["rename_map"])

    def test_rejects_different_checkpoint_or_policy_and_evaluator_settings(self) -> None:
        protocol = smoke_protocol(0, episode_count=20)
        checkpoint_path = f"/cache/snapshots/{protocol['checkpoint_revision']}"
        inputs = verified_inputs(protocol, checkpoint_path)

        for field, value in (("batch_size", 2), ("use_async_envs", True)):
            config = resolved_config(protocol, checkpoint_path, "/runs/clean")
            config["eval"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "resolved runtime config"):
                validate_resolved_run_config(config, inputs, protocol, output_dir="/runs/clean")

        for field, value in (("n_action_steps", 25), ("pretrained_path", "/other/checkpoint")):
            config = resolved_config(protocol, checkpoint_path, "/runs/clean")
            config["policy"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "resolved runtime config"):
                validate_resolved_run_config(config, inputs, protocol, output_dir="/runs/clean")

        config = resolved_config(protocol, checkpoint_path, "/runs/clean")
        config["rename_map"] = {}
        with self.assertRaisesRegex(ValueError, "resolved runtime config"):
            validate_resolved_run_config(config, inputs, protocol, output_dir="/runs/clean")


if __name__ == "__main__":
    unittest.main()
