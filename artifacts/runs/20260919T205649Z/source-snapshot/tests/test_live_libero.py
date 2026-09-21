from __future__ import annotations

import os

import numpy as np
import pytest


pytestmark = pytest.mark.live


@pytest.mark.skipif(os.environ.get("RUN_LIVE_LIBERO") != "1", reason="set RUN_LIVE_LIBERO=1")
def test_live_egl_reset_and_step_delays_pixels_only() -> None:
    from lerobot_env_fixed_lag.config import FixedLagLiberoEnvConfig

    config = FixedLagLiberoEnvConfig(
        task="libero_spatial",
        task_ids=[0],
        visual_lag_steps=2,
        observation_height=256,
        observation_width=256,
    )
    vector_env = config.create_envs(n_envs=1, use_async_envs=False)["libero_spatial"][0]
    try:
        reset_observation, reset_info = vector_env.reset(seed=[1000])
        reset_main = reset_observation["pixels"]["image"].copy()
        reset_wrist = reset_observation["pixels"]["image2"].copy()
        reset_state = reset_observation["robot_state"]["eef"]["pos"].copy()

        observation, _, _, _, info = vector_env.step(np.zeros((1, 7), dtype=np.float32))

        np.testing.assert_array_equal(observation["pixels"]["image"], reset_main)
        np.testing.assert_array_equal(observation["pixels"]["image2"], reset_wrist)
        assert not np.shares_memory(observation["robot_state"]["eef"]["pos"], reset_state)
        assert int(info["visual_lag_steps_requested"][0]) == 2
        assert int(info["visual_lag_steps_effective"][0]) == 1
        assert int(info["visual_step_index"][0]) == 0
        assert int(info["proprio_step_index"][0]) == 1
        assert "visual_lag_steps_requested" not in observation
        assert reset_info["visual_lag_steps_effective"][0] == 0
    finally:
        vector_env.close()
