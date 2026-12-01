"""Rows, tails, and age masks for one live delayed episode.

A live episode stores one arm state, one executed command, and one image age
at every step. The photo at step ``t`` is already the late frame. Its label
is ``age[t]``, and the matching log row is step ``t - age[t]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MAX_AGE = 24
N_SLOTS = MAX_AGE + 1
STATE_DIM = 4
RELATIVE_DIM = 3
FACT_DIMS = {"state": STATE_DIM, "motion": STATE_DIM, "command": STATE_DIM, "gap": STATE_DIM}


@dataclass(frozen=True)
class GroupStats:
    """Per-group location and scale, fit on training steps only."""

    state_mean: np.ndarray
    state_std: np.ndarray
    motion_mean: np.ndarray
    motion_std: np.ndarray
    command_mean: np.ndarray
    command_std: np.ndarray

    def as_dict(self) -> dict[str, np.ndarray]:
        return {
            "state_mean": self.state_mean,
            "state_std": self.state_std,
            "motion_mean": self.motion_mean,
            "motion_std": self.motion_std,
            "command_mean": self.command_mean,
            "command_std": self.command_std,
        }

    @classmethod
    def from_dict(cls, values: dict[str, np.ndarray]) -> "GroupStats":
        return cls(**{key: np.asarray(values[key], dtype=np.float32) for key in (
            "state_mean", "state_std", "motion_mean", "motion_std",
            "command_mean", "command_std",
        )})


def episode_groups(state: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """State, motion into that step, and the command applied on the previous step.

    Step 0 has no previous command and no previous state, so its motion and
    command are zero. Later, the command that produced the arrival at ``s`` is
    ``action[s - 1]``.
    """
    state = np.asarray(state, dtype=np.float32)
    action = np.asarray(action, dtype=np.float32)
    if state.ndim != 2 or state.shape[1] != STATE_DIM:
        raise ValueError(f"state must be (T, 4), got {state.shape}")
    if action.shape != state.shape:
        raise ValueError(f"action shape {action.shape} does not match state {state.shape}")
    if len(state) < 1:
        raise ValueError("episode has no steps")
    motion = np.diff(state, axis=0, prepend=state[:1]).astype(np.float32)
    motion[0] = 0
    command = np.zeros_like(state)
    command[1:] = action[:-1]
    return state, motion, command


def _mean_std(parts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    values = np.concatenate(parts, axis=0)
    mean = values.mean(axis=0).astype(np.float32)
    std = values.std(axis=0).astype(np.float32)
    std = np.clip(std, 1e-5, None)
    return mean, std


def fit_group_stats(episodes: list[tuple[np.ndarray, np.ndarray]]) -> GroupStats:
    """Fit state, motion, and command statistics separately."""
    if not episodes:
        raise ValueError("no episodes to fit")
    states, motions, commands = [], [], []
    for state, action in episodes:
        state, motion, command = episode_groups(state, action)
        states.append(state)
        motions.append(motion)
        commands.append(command)
    state_mean, state_std = _mean_std(states)
    motion_mean, motion_std = _mean_std(motions)
    command_mean, command_std = _mean_std(commands)
    return GroupStats(state_mean, state_std, motion_mean, motion_std, command_mean, command_std)


def standardize(state, motion, command, stats: GroupStats):
    return (
        (state - stats.state_mean) / stats.state_std,
        (motion - stats.motion_mean) / stats.motion_std,
        (command - stats.command_mean) / stats.command_std,
    )


def input_dim(facts: tuple[str, ...], relative: bool) -> int:
    unknown = set(facts) - set(FACT_DIMS)
    if unknown:
        raise ValueError(f"unknown facts {sorted(unknown)}")
    width = sum(FACT_DIMS[name] for name in facts)
    if relative:
        width += RELATIVE_DIM
    if width == 0:
        raise ValueError("a row needs at least one fact")
    return width


def valid_steps(age: np.ndarray) -> np.ndarray:
    """Steps whose labeled capture time is still inside the episode."""
    age = np.asarray(age)
    if age.ndim != 1:
        raise ValueError(f"age must be rank 1, got {age.shape}")
    steps = np.arange(len(age))
    keep = (age >= 0) & (age <= MAX_AGE) & (age <= steps)
    return steps[keep].astype(np.int64)


def age_mask(t: int) -> np.ndarray:
    """True for ages whose step ``t - d`` is at or after step 0."""
    if t < 0:
        raise ValueError(f"step must be nonnegative, got {t}")
    return np.arange(N_SLOTS) <= t


def tail_length(context: int) -> int:
    if context < 0:
        raise ValueError(f"context must be nonnegative, got {context}")
    return N_SLOTS + context


def _place(values: np.ndarray, t: int, context: int) -> tuple[np.ndarray, int, int, int]:
    length = tail_length(context)
    start = t - MAX_AGE - context
    left = max(0, -start)
    src_lo = max(0, start)
    src_hi = t + 1
    copied = src_hi - src_lo
    out = np.zeros((length, values.shape[1]), dtype=np.float32)
    out[left : left + copied] = values[src_lo:src_hi]
    return out, left, copied, src_lo


def assemble_tail(
    raw_state: np.ndarray,
    std_state: np.ndarray,
    std_motion: np.ndarray,
    std_command: np.ndarray,
    t: int,
    context: int,
    facts: tuple[str, ...],
    relative: bool,
    stats: GroupStats,
) -> tuple[np.ndarray, np.ndarray]:
    """Tail ending at ``t`` from groups that were already standardized."""
    if not 0 <= t < len(raw_state):
        raise ValueError(f"step {t} is outside an episode of length {len(raw_state)}")
    placed = {
        "state": _place(std_state, t, context),
        "motion": _place(std_motion, t, context),
        "command": _place(std_command, t, context),
    }
    parts = [placed[name][0] for name in facts if name != "gap"]
    if "gap" in facts:
        parts.append(placed["motion"][0] - placed["command"][0])
    if relative:
        left, copied, src_lo = placed["state"][1:]
        rel = np.zeros((tail_length(context), RELATIVE_DIM), dtype=np.float32)
        window = raw_state[src_lo : src_lo + copied, :3] - raw_state[t, :3]
        rel[left : left + copied] = window / stats.state_std[:3]
        parts.append(rel)
    if not parts:
        raise ValueError("a row needs at least one fact")
    rows = np.concatenate(parts, axis=1).astype(np.float32)
    if rows.shape != (tail_length(context), input_dim(facts, relative)):
        raise RuntimeError(f"unexpected tail shape {rows.shape}")
    return rows, age_mask(t)


def build_tail(
    state: np.ndarray,
    action: np.ndarray,
    stats: GroupStats,
    t: int,
    context: int,
    facts: tuple[str, ...],
    relative: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Chronological tail ending at ``t``, then the age mask.

    The tail is steps ``t - 24 - context`` through ``t``. Positions before
    step 0 are zeros in standardized space. The last row is step ``t``.
    """
    raw_state, raw_motion, raw_command = episode_groups(state, action)
    std_state, std_motion, std_command = standardize(raw_state, raw_motion, raw_command, stats)
    return assemble_tail(
        raw_state, std_state, std_motion, std_command, t, context, facts, relative, stats
    )


def order_candidates(sequence: np.ndarray, context: int) -> np.ndarray:
    """Put age 0 in slot 0.

    ``sequence`` is chronological and ends at the query. The last
    ``N_SLOTS`` rows run from age 24 down to age 0, so flipping them makes
    slot ``d`` the row for age ``d``.
    """
    if sequence.shape[-2] != tail_length(context):
        raise ValueError(
            f"expected tail length {tail_length(context)}, got {sequence.shape[-2]}"
        )
    candidates = sequence[..., context:, :]
    return np.flip(candidates, axis=-2).copy()


def capture_index(t: int, age: int) -> int:
    if age < 0 or age > t or age > MAX_AGE:
        raise ValueError(f"age {age} is not a stored step at query {t}")
    return t - age


def photo_index(t: int) -> int:
    """The delivered frame is stored at the query, not at the capture step."""
    if t < 0:
        raise ValueError(f"step must be nonnegative, got {t}")
    return t
