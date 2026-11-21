import numpy as np
import pytest
import torch

from lerobot_metaworld_delay.estimator_data import (
    HISTORY,
    MAX_DELAY,
    SPLITS,
    records,
    window,
)
from lerobot_metaworld_delay.estimator_models import DelayMatcher, PositionMatcher
from lerobot_metaworld_delay.estimator_training import Dataset


def test_dataset_split_and_raw_alignment():
    seeds = [seed for group in SPLITS.values() for seed in group]
    assert len(seeds) == len(set(seeds)) == 160
    state = np.arange(41 * 4).reshape(41, 4).astype(np.float32)
    action = np.flip(state[:-1], axis=0)
    rows = records(state, action)
    np.testing.assert_array_equal(rows[0, 4:], 0)
    np.testing.assert_array_equal(rows[1:, 8:], action)
    np.testing.assert_array_equal(rows[1:, 4:8], np.diff(state, axis=0))
    with pytest.raises(ValueError):
        records(state, action[:-1])


@pytest.mark.parametrize(
    "step,requested", [(0, 34), (13, 29), (40, 0), (40, 34), (140, 16)]
)
def test_offline_window_matches_online_and_known_position(step, requested):
    # Put this episode after a different trajectory, so a cross-episode read is visible.
    state = np.arange(150 * 4).reshape(150, 4).astype(np.float32)
    action = np.ones_like(state[:-1])
    rows = records(state, action)
    data = Dataset.__new__(Dataset)
    data.rows = torch.tensor(np.concatenate([-rows, rows]))
    data.features = data.rows[:, :3]
    x, h, mask, age, xyz = data.batch(np.array([[len(rows), step, requested]]))
    first = max(0, step - HISTORY)
    online = records(state[first : step + 1], action[first:step])
    history, valid = window(online, len(online) - 1)
    torch.testing.assert_close(h[0], torch.tensor(history))
    np.testing.assert_array_equal(mask[0], valid)
    model = PositionMatcher()
    model.position = torch.nn.Identity()
    scores, _ = model(x, h, mask)
    assert int(scores.argmax(1)) == int(age) == min(requested, step)
    torch.testing.assert_close(x, xyz)


def test_matcher_is_causal_and_masks_startup():
    torch.manual_seed(42)
    model = DelayMatcher().eval()
    x = torch.randn(1, 8192)
    h = torch.randn(1, HISTORY, 12)
    mask = torch.arange(MAX_DELAY + 1)[None] <= 8
    scores = model(x, h, mask)[0]
    assert scores.softmax(1)[0, 9:].sum() == 0
    h[:, -8:] += 100
    # The candidate 8 steps ago cannot use later states or actions.
    torch.testing.assert_close(model(x, h, mask)[0][:, 8], scores[:, 8])
