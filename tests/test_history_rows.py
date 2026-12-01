import numpy as np
import pytest

from lerobot_metaworld_delay.history_rows import (
    N_SLOTS,
    age_mask,
    build_tail,
    capture_index,
    episode_groups,
    fit_group_stats,
    photo_index,
    standardize,
    tail_length,
    valid_steps,
)


def _episode(steps=8):
    state = np.arange(steps * 4, dtype=np.float32).reshape(steps, 4)
    action = (np.arange(steps * 4, dtype=np.float32).reshape(steps, 4) + 3) * 0.01
    return state, action


def test_motion_and_command_align_with_the_previous_step():
    state, action = _episode()
    _state, motion, command = episode_groups(state, action)
    assert np.all(motion[0] == 0)
    assert np.all(command[0] == 0)
    np.testing.assert_array_equal(motion[1:], np.diff(state, axis=0))
    np.testing.assert_array_equal(command[1:], action[:-1])


def test_groups_are_standardized_separately():
    state = np.zeros((4, 4), dtype=np.float32)
    state[:, 0] = [0, 0, 100, 100]
    action = np.zeros((4, 4), dtype=np.float32)
    action[:, 0] = [0, 0.2, 0, 0.2]
    stats = fit_group_stats([(state, action)])
    assert stats.state_std[0] > stats.command_std[0] * 10
    raw_state, motion, command = episode_groups(state, action)
    std_state, _motion, std_command = standardize(raw_state, motion, command, stats)
    assert std_state[:, 0].std() == pytest.approx(1)
    assert std_command[:, 0].std() == pytest.approx(1)
    rows, _mask = build_tail(state, action, stats, t=3, context=0, facts=("state", "motion", "command", "gap"), relative=False)
    copied = rows[-4:, :]
    assert copied.shape[1] == 16
    np.testing.assert_allclose(copied[:, 12:], copied[:, 4:8] - copied[:, 8:12])


def test_age_mask_and_tail_stop_at_the_query():
    state, action = _episode(12)
    stats = fit_group_stats([(state, action)])
    rows, mask = build_tail(state, action, stats, t=5, context=4, facts=("state",), relative=False)
    assert rows.shape == (tail_length(4), 4)
    np.testing.assert_array_equal(mask, age_mask(5))
    assert mask[:6].all()
    assert not mask[6:].any()
    std_state, _, _ = standardize(*episode_groups(state, action), stats)
    np.testing.assert_allclose(rows[-1], std_state[5])
    real = rows[rows.any(axis=1)]
    assert real.shape[0] == 6
    np.testing.assert_allclose(real, std_state[:6])
    assert not np.any(np.all(np.isclose(rows, std_state[6]), axis=1))


def test_padding_before_step_zero_is_empty_and_does_not_cross_episodes():
    state, action = _episode()
    other = state + 50
    stats = fit_group_stats([(other, action), (state, action)])
    rows, mask = build_tail(state, action, stats, t=0, context=0, facts=("state",), relative=False)
    assert rows.shape[0] == N_SLOTS
    assert np.all(rows[:-1] == 0)
    assert mask[0] and not mask[1:].any()
    std_state, _, _ = standardize(*episode_groups(state, action), stats)
    np.testing.assert_allclose(rows[-1], std_state[0])


def test_photo_index_is_the_query_and_capture_index_is_earlier():
    assert photo_index(10) == 10
    assert capture_index(10, 4) == 6
    with pytest.raises(ValueError):
        capture_index(10, 11)


def test_valid_steps_require_the_capture_inside_the_episode():
    age = np.array([4, 4, 4, 1, 0, 25])
    np.testing.assert_array_equal(valid_steps(age), [3, 4])
