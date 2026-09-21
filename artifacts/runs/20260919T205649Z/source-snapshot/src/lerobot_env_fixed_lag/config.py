"""LeRobot environment configuration registered as ``libero_fixed_lag``."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import gymnasium as gym

from lerobot.envs.configs import EnvConfig, LiberoEnv as LiberoEnvConfig, _make_vec_env_cls
from .visual_lag import FixedVisualLagWrapper, _validate_nonnegative_integer


def _pin_libero_assets(libero_module: Any, configured_path: str | Path) -> Path:
    """Force hf-libero's resolver cache to honor the pinned YAML asset path."""
    path = Path(configured_path).resolve()
    if not path.is_dir():
        raise RuntimeError(f"configured pinned LIBERO asset path does not exist: {path}")
    libero_module._assets_path_cache = str(path)
    return path


def _wrap_factory(
    factory: Callable[[], gym.Env],
    visual_lag_steps: int,
    history_capacity: int | None,
    audit_context: dict[str, Any],
) -> FixedVisualLagWrapper:
    return FixedVisualLagWrapper(
        factory(),
        visual_lag_steps=visual_lag_steps,
        history_capacity=history_capacity,
        audit_context=audit_context,
    )


def create_fixed_lag_libero_envs(
    *,
    task: str,
    n_envs: int,
    visual_lag_steps: int,
    history_capacity: int | None,
    gym_kwargs: dict[str, Any] | None = None,
    camera_name: str | Sequence[str] = "agentview_image,robot0_eye_in_hand_image",
    init_states: bool = True,
    env_cls: Callable[[Sequence[Callable[[], Any]]], Any] | None = None,
    control_mode: str = "relative",
    episode_length: int | None = None,
    camera_name_mapping: dict[str, str] | None = None,
    is_libero_plus: bool = False,
) -> dict[str, dict[int, Any]]:
    """Create LIBERO scalar envs, wrap each one, then vectorize it."""
    # Keep simulator import side effects (including LIBERO_CONFIG_PATH setup)
    # out of plugin registration and comparison-only processes.
    from lerobot.envs.libero import (
        _LazyAsyncVectorEnv,
        _get_suite,
        _make_env_fns,
        _select_task_ids,
    )
    from lerobot.envs.utils import parse_camera_names
    import libero.libero as libero_module

    _pin_libero_assets(libero_module, libero_module.get_libero_path("assets"))

    if env_cls is None or not callable(env_cls):
        raise ValueError("env_cls must be a callable vector environment constructor")
    if not isinstance(n_envs, int) or isinstance(n_envs, bool) or n_envs <= 0:
        raise ValueError(f"n_envs must be a positive integer, got {n_envs!r}")

    kwargs = dict(gym_kwargs or {})
    task_ids_filter = kwargs.pop("task_ids", None)
    camera_names = parse_camera_names(camera_name)
    suite_names = [name.strip() for name in str(task).split(",") if name.strip()]
    if not suite_names:
        raise ValueError("task must contain at least one LIBERO suite name")

    is_async = env_cls is gym.vector.AsyncVectorEnv
    is_sync = env_cls is gym.vector.SyncVectorEnv
    output: dict[str, dict[int, Any]] = defaultdict(dict)
    for suite_name in suite_names:
        suite = _get_suite(suite_name)
        selected = _select_task_ids(len(suite.tasks), task_ids_filter)
        if not selected:
            raise ValueError(f"No tasks selected for suite {suite_name!r}")

        cached_obs_space = None
        cached_act_space = None
        cached_metadata = None
        for task_id in selected:
            base_fns = _make_env_fns(
                suite=suite,
                episode_length=episode_length,
                suite_name=suite_name,
                task_id=task_id,
                n_envs=n_envs,
                camera_names=camera_names,
                init_states=init_states,
                gym_kwargs=kwargs,
                control_mode=control_mode,
                camera_name_mapping=camera_name_mapping,
                is_libero_plus=is_libero_plus,
            )
            wrapped_fns = [
                partial(
                    _wrap_factory,
                    fn,
                    visual_lag_steps,
                    history_capacity,
                    {"task_suite": suite_name},
                )
                for fn in base_fns
            ]
            if is_async:
                vector_env = _LazyAsyncVectorEnv(
                    wrapped_fns, cached_obs_space, cached_act_space, cached_metadata
                )
                if cached_obs_space is None:
                    cached_obs_space = vector_env.observation_space
                    cached_act_space = vector_env.action_space
                    cached_metadata = vector_env.metadata
            elif is_sync:
                vector_env = gym.vector.SyncVectorEnv(
                    wrapped_fns, autoreset_mode=gym.vector.AutoresetMode.NEXT_STEP
                )
            else:
                vector_env = env_cls(wrapped_fns)
            output[suite_name][task_id] = vector_env

    return {suite: dict(task_map) for suite, task_map in output.items()}


@EnvConfig.register_subclass("libero_fixed_lag")
@dataclass
class FixedLagLiberoEnvConfig(LiberoEnvConfig):
    """Native LIBERO config plus a pixel-only delay at the raw boundary."""

    visual_lag_steps: int = 0
    history_capacity: int | None = None

    def __post_init__(self) -> None:
        super().__post_init__()
        self.visual_lag_steps = _validate_nonnegative_integer(
            "visual_lag_steps", self.visual_lag_steps
        )
        if self.history_capacity is not None:
            self.history_capacity = _validate_nonnegative_integer(
                "history_capacity", self.history_capacity
            )
            if self.history_capacity < self.visual_lag_steps + 1:
                raise ValueError("history_capacity must be at least visual_lag_steps + 1")

    def create_envs(self, n_envs: int, use_async_envs: bool = False):
        env_cls = _make_vec_env_cls(use_async_envs, n_envs)
        return create_fixed_lag_libero_envs(
            task=self.task,
            n_envs=n_envs,
            visual_lag_steps=self.visual_lag_steps,
            history_capacity=self.history_capacity,
            camera_name=self.camera_name,
            init_states=self.init_states,
            gym_kwargs=self.gym_kwargs,
            env_cls=env_cls,
            control_mode=self.control_mode,
            episode_length=self.episode_length,
            camera_name_mapping=self.camera_name_mapping,
            is_libero_plus=self.is_libero_plus,
        )
