"""A raw-observation wrapper that applies a fixed delay to pixels only."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
import operator
import os
from pathlib import Path
from typing import Any, Generic, TypeVar

import gymnasium as gym


T = TypeVar("T")


@dataclass(frozen=True)
class HistoryEntry(Generic[T]):
    """A deep-copied value and its simulator observation/action index."""

    step_index: int
    value: T


def _validate_nonnegative_integer(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{name} must be nonnegative, got {value}")
    return value


class FixedVisualLagWrapper(gym.Wrapper):
    """Delay all raw pixel observations while preserving current robot state.

    Histories are captured immediately after the wrapped scalar environment has
    formatted its raw observation and before any LeRobot environment or policy
    processors run. During the first ``d`` steps, the reset pixels are repeated;
    no extra simulator actions are taken to fill the history.
    """

    def __init__(
        self,
        env: gym.Env,
        visual_lag_steps: int,
        history_capacity: int | None = None,
        audit_context: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(env)
        self._visual_lag_steps = _validate_nonnegative_integer(
            "visual_lag_steps", visual_lag_steps
        )
        minimum_capacity = self._visual_lag_steps + 1
        if history_capacity is None:
            history_capacity = minimum_capacity
        history_capacity = _validate_nonnegative_integer("history_capacity", history_capacity)
        if history_capacity < minimum_capacity:
            raise ValueError(
                "history_capacity must be at least visual_lag_steps + 1 "
                f"({minimum_capacity}), got {history_capacity}"
            )
        self._history_capacity = history_capacity
        self._image_history: deque[HistoryEntry[dict[str, Any]]] = deque(
            maxlen=history_capacity
        )
        self._state_history: deque[HistoryEntry[Any]] = deque(maxlen=history_capacity)
        self._action_history: deque[HistoryEntry[Any]] = deque(maxlen=history_capacity)
        self._step_index: int | None = None
        self._episode_index = 0
        self._audit_context = dict(audit_context or {})

    @property
    def visual_lag_steps(self) -> int:
        return self._visual_lag_steps

    @property
    def history_capacity(self) -> int:
        return self._history_capacity

    @property
    def image_history(self) -> tuple[HistoryEntry[dict[str, Any]], ...]:
        return deepcopy(tuple(self._image_history))

    @property
    def state_history(self) -> tuple[HistoryEntry[Any], ...]:
        return deepcopy(tuple(self._state_history))

    @property
    def action_history(self) -> tuple[HistoryEntry[Any], ...]:
        return deepcopy(tuple(self._action_history))

    def _record_observation(self, observation: dict[str, Any], step_index: int) -> None:
        if "pixels" not in observation or not isinstance(observation["pixels"], dict):
            raise ValueError("FixedVisualLagWrapper requires a mapping at observation['pixels']")
        if "robot_state" not in observation:
            raise ValueError("FixedVisualLagWrapper requires current observation['robot_state']")
        self._image_history.append(HistoryEntry(step_index, deepcopy(observation["pixels"])))
        self._state_history.append(
            HistoryEntry(step_index, deepcopy(observation["robot_state"]))
        )

    def _write_reset_audit(self, seed: int | None) -> None:
        audit_path = os.environ.get("IDL_VLA_EPISODE_AUDIT_PATH")
        if audit_path is None:
            return
        if seed is None:
            normalized_seed = None
        else:
            try:
                normalized_seed = operator.index(seed)
            except TypeError as error:
                raise TypeError(f"reset seed must be an integer or None, got {seed!r}") from error

        base = self.env.unwrapped
        record = self._audit_context | {
            "event": "reset",
            "episode_index": self._episode_index,
            "seed": normalized_seed,
            "task_id": getattr(base, "task_id", None),
            "task": getattr(base, "task_description", None),
            "fps": getattr(base, "control_freq", None),
            "episode_length": getattr(base, "_max_episode_steps", None),
            "configured_episode_length": getattr(base, "episode_length", None),
            "hard_reset": getattr(base, "hard_reset", None),
            "init_states": getattr(base, "init_states", None),
            "control_mode": getattr(base, "control_mode", None),
            "obs_type": getattr(base, "obs_type", None),
            "observation_height": getattr(base, "observation_height", None),
            "observation_width": getattr(base, "observation_width", None),
            "camera_names": list(getattr(base, "camera_name", [])),
            "visual_lag_steps": self._visual_lag_steps,
            "history_capacity": self._history_capacity,
        }
        path = Path(audit_path)
        if not path.parent.is_dir():
            raise RuntimeError(f"reset audit parent directory does not exist: {path.parent}")
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")

    def _apply_lag(
        self, observation: dict[str, Any], info: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self._step_index is not None
        effective_lag = min(self._step_index, self._visual_lag_steps)
        visual_step_index = self._step_index - effective_lag
        try:
            delayed_images = next(
                entry.value
                for entry in reversed(self._image_history)
                if entry.step_index == visual_step_index
            )
        except StopIteration as error:
            raise RuntimeError(
                f"visual history does not contain required step {visual_step_index}"
            ) from error

        lagged_observation = deepcopy(observation)
        lagged_observation["pixels"] = deepcopy(delayed_images)
        lag_info = dict(info)
        lag_info.update(
            {
                "visual_lag_steps_requested": self._visual_lag_steps,
                "visual_lag_steps_effective": effective_lag,
                "visual_step_index": visual_step_index,
                "proprio_step_index": self._step_index,
            }
        )
        return lagged_observation, lag_info

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        observation, info = self.env.reset(seed=seed, options=options)
        self._image_history.clear()
        self._state_history.clear()
        self._action_history.clear()
        self._step_index = 0
        self._record_observation(observation, self._step_index)
        self._write_reset_audit(seed)
        self._episode_index += 1
        return self._apply_lag(observation, info)

    def step(self, action: Any):
        if self._step_index is None:
            raise RuntimeError("reset() must be called before step()")
        self._action_history.append(HistoryEntry(self._step_index, deepcopy(action)))
        observation, reward, terminated, truncated, info = self.env.step(action)
        self._step_index += 1
        self._record_observation(observation, self._step_index)
        observation, info = self._apply_lag(observation, info)
        return observation, reward, terminated, truncated, info
