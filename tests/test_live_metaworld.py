from __future__ import annotations

import os

import numpy as np
import pytest


pytestmark = pytest.mark.live


@pytest.mark.skipif(
    os.environ.get("IDL_VLA_RUN_METAWORLD_LIVE") != "1",
    reason="set IDL_VLA_RUN_METAWORLD_LIVE=1 in the isolated MetaWorld environment",
)
def test_live_metaworld_reset_and_step() -> None:
    from lerobot.envs.metaworld import MetaworldEnv

    env = MetaworldEnv("metaworld-push-v3", obs_type="pixels_agent_pos")
    try:
        observation, _ = env.reset(seed=1000)
        assert observation["pixels"].ndim == 3
        assert observation["agent_pos"].shape == (4,)
        next_observation, reward, terminated, truncated, info = env.step(
            np.zeros(4, dtype=np.float32)
        )
        assert next_observation["agent_pos"].shape == (4,)
        assert np.isfinite(reward)
        assert isinstance(terminated, bool)
        assert isinstance(truncated, bool)
        assert "is_success" in info
    finally:
        env.close()
