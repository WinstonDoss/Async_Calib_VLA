from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lerobot_env_fixed_lag.visual_lag import FixedVisualLagWrapper

import gymnasium as gym
import numpy as np


class SequenceEnv(gym.Env):
    def __init__(self) -> None:
        self.observation_space = gym.spaces.Dict(
            {
                "pixels": gym.spaces.Dict(
                    {
                        "image": gym.spaces.Box(0, 255, (2, 2, 3), np.uint8),
                        "image2": gym.spaces.Box(0, 255, (2, 2, 3), np.uint8),
                    }
                ),
                "robot_state": gym.spaces.Dict(
                    {"eef": gym.spaces.Dict({"pos": gym.spaces.Box(-np.inf, np.inf, (3,))})}
                ),
            }
        )
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.t = 0

    def _observation(self) -> dict:
        return {
            "pixels": {
                "image": np.full((2, 2, 3), self.t, dtype=np.uint8),
                "image2": np.full((2, 2, 3), 100 + self.t, dtype=np.uint8),
            },
            "robot_state": {"eef": {"pos": np.full(3, self.t, dtype=np.float32)}},
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._observation(), {"base": "reset"}

    def step(self, action):
        self.t += 1
        return self._observation(), float(self.t), False, False, {"base": "step"}


class FixedVisualLagWrapperTest(unittest.TestCase):
    def test_rejects_invalid_lag_and_capacity(self) -> None:
        for invalid in (-1, 1.5, True):
            with self.subTest(invalid=invalid), self.assertRaises((TypeError, ValueError)):
                FixedVisualLagWrapper(SequenceEnv(), invalid)
        with self.assertRaises(ValueError):
            FixedVisualLagWrapper(SequenceEnv(), 3, history_capacity=3)

    def test_preserves_space_and_keys_without_exposing_supervision(self) -> None:
        base = SequenceEnv()
        wrapped = FixedVisualLagWrapper(base, 2)
        observation, info = wrapped.reset(seed=1000)

        self.assertIs(wrapped.observation_space, base.observation_space)
        self.assertEqual(set(observation), {"pixels", "robot_state"})
        self.assertNotIn("visual_lag_steps_requested", observation)
        self.assertEqual(info["visual_lag_steps_requested"], 2)
        self.assertEqual(info["visual_lag_steps_effective"], 0)
        self.assertEqual(info["visual_step_index"], 0)
        self.assertEqual(info["proprio_step_index"], 0)

    def test_delays_both_cameras_but_not_robot_state(self) -> None:
        wrapped = FixedVisualLagWrapper(SequenceEnv(), 2)
        wrapped.reset()

        observations = [wrapped.step(np.array([step, -step], np.float32))[0] for step in range(1, 4)]

        self.assertEqual([int(obs["pixels"]["image"][0, 0, 0]) for obs in observations], [0, 0, 1])
        self.assertEqual([int(obs["pixels"]["image2"][0, 0, 0]) for obs in observations], [100, 100, 101])
        self.assertEqual([int(obs["robot_state"]["eef"]["pos"][0]) for obs in observations], [1, 2, 3])

    def test_warmup_reports_effective_lag_and_indices(self) -> None:
        wrapped = FixedVisualLagWrapper(SequenceEnv(), 2)
        _, reset_info = wrapped.reset()
        infos = [reset_info]
        for _ in range(3):
            *_, info = wrapped.step(np.zeros(2, np.float32))
            infos.append(info)

        self.assertEqual([info["visual_lag_steps_effective"] for info in infos], [0, 1, 2, 2])
        self.assertEqual([info["visual_step_index"] for info in infos], [0, 0, 0, 1])
        self.assertEqual([info["proprio_step_index"] for info in infos], [0, 1, 2, 3])

    def test_histories_are_bounded_timestamped_and_deep_copied(self) -> None:
        wrapped = FixedVisualLagWrapper(SequenceEnv(), 1, history_capacity=3)
        observation, _ = wrapped.reset()
        observation["pixels"]["image"][...] = 255
        observation["robot_state"]["eef"]["pos"][...] = 255

        actions = []
        for step in range(5):
            action = np.array([step, -step], np.float32)
            actions.append(action.copy())
            wrapped.step(action)
            action[...] = 99

        self.assertEqual([entry.step_index for entry in wrapped.image_history], [3, 4, 5])
        self.assertEqual([entry.step_index for entry in wrapped.state_history], [3, 4, 5])
        self.assertEqual([entry.step_index for entry in wrapped.action_history], [2, 3, 4])
        self.assertEqual(int(wrapped.image_history[0].value["image"][0, 0, 0]), 3)
        self.assertEqual(int(wrapped.state_history[0].value["eef"]["pos"][0]), 3)
        np.testing.assert_array_equal(wrapped.action_history[-1].value, actions[-1])

        external_history = wrapped.image_history
        external_history[0].value["image"][...] = 77
        self.assertEqual(int(wrapped.image_history[0].value["image"][0, 0, 0]), 3)

    def test_reset_clears_prior_episode_history(self) -> None:
        wrapped = FixedVisualLagWrapper(SequenceEnv(), 2)
        wrapped.reset()
        wrapped.step(np.zeros(2, np.float32))
        wrapped.step(np.ones(2, np.float32))

        wrapped.reset()

        self.assertEqual([entry.step_index for entry in wrapped.image_history], [0])
        self.assertEqual([entry.step_index for entry in wrapped.state_history], [0])
        self.assertEqual(wrapped.action_history, ())

    def test_requires_current_robot_state(self) -> None:
        env = SequenceEnv()
        original_observation = env._observation
        env._observation = lambda: {"pixels": original_observation()["pixels"]}
        wrapped = FixedVisualLagWrapper(env, 2)

        with self.assertRaisesRegex(ValueError, "robot_state"):
            wrapped.reset(seed=1000)

    def test_records_received_seed_and_effective_config_when_audit_is_enabled(self) -> None:
        env = SequenceEnv()
        env.task_id = 0
        env.task_description = "test task"
        env.control_freq = 20
        env.episode_length = 280
        env._max_episode_steps = 280
        env.hard_reset = True
        env.init_states = True
        env.control_mode = "relative"
        env.obs_type = "pixels_agent_pos"
        env.observation_height = 360
        env.observation_width = 360
        env.camera_name = ["agentview_image", "robot0_eye_in_hand_image"]

        with tempfile.TemporaryDirectory() as directory:
            audit_path = os.path.join(directory, "reset-audit.jsonl")
            with patch.dict(os.environ, {"IDL_VLA_EPISODE_AUDIT_PATH": audit_path}):
                wrapped = FixedVisualLagWrapper(
                    env,
                    10,
                    audit_context={"task_suite": "libero_spatial"},
                )
                wrapped.reset(seed=1000)
                wrapped.reset(seed=1001)

            records = [json.loads(line) for line in Path(audit_path).read_text().splitlines()]

        self.assertEqual([record["seed"] for record in records], [1000, 1001])
        self.assertEqual([record["episode_index"] for record in records], [0, 1])
        self.assertEqual(records[0]["task_suite"], "libero_spatial")
        self.assertEqual(records[0]["task_id"], 0)
        self.assertEqual(records[0]["task"], "test task")
        self.assertEqual(records[0]["fps"], 20)
        self.assertEqual(records[0]["episode_length"], 280)
        self.assertEqual(records[0]["visual_lag_steps"], 10)
        self.assertEqual(records[0]["camera_names"], ["agentview_image", "robot0_eye_in_hand_image"])


if __name__ == "__main__":
    unittest.main()
