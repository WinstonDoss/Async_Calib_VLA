from __future__ import annotations

from lerobot.envs.configs import EnvConfig

import lerobot_env_fixed_lag  # noqa: F401
from lerobot_env_fixed_lag.config import _pin_libero_assets


def test_registers_fixed_lag_environment_config() -> None:
    config_class = EnvConfig.get_choice_class("libero_fixed_lag")
    config = config_class(task="libero_spatial", task_ids=[0], visual_lag_steps=10)
    assert config.type == "libero_fixed_lag"
    assert config.visual_lag_steps == 10
    assert config.fps == 20
    assert config.hard_reset is True
    assert config.init_states is True


def test_pins_libero_asset_cache_to_configured_existing_path(tmp_path) -> None:
    class LiberoModule:
        _assets_path_cache = None

    module = LiberoModule()
    resolved = _pin_libero_assets(module, tmp_path)
    assert resolved == tmp_path.resolve()
    assert module._assets_path_cache == str(tmp_path.resolve())
