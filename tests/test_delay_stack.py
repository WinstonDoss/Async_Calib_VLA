import torch
from dataclasses import replace

import pytest

from lerobot_metaworld_delay.delay_stack import age_estimator_config, build_stack
from lerobot_metaworld_delay.history_rows import N_SLOTS, tail_length


def _batch(config):
    features = torch.randn(2, 8192)
    rows = torch.randn(2, tail_length(config.context), config.width)
    mask = torch.zeros(2, N_SLOTS, dtype=torch.bool)
    mask[:, :4] = True
    return features, rows, mask


def test_age_estimator_is_facts_state_attention_without_pose():
    config = age_estimator_config()
    assert config.name == "age-estimator"
    assert config.facts == ("state",)
    assert config.direction == "bidirectional"
    assert config.context == 24
    assert config.mixer == "conv"
    assert config.relative is False
    assert config.epochs == 30
    assert config.matcher == "attention"
    assert config.pose is False


def test_attention_without_pose_returns_scores_only():
    config = age_estimator_config()
    model = build_stack(config).eval()
    features, rows, mask = _batch(config)
    scores = model(features, rows, mask)
    assert isinstance(scores, torch.Tensor)
    assert scores.shape == (2, N_SLOTS)
    assert "xyz.weight" not in model.state_dict()
    assert torch.isneginf(scores[:, 4:]).all()
    assert torch.isfinite(scores[:, :4]).all()


def test_mlp_with_pose_returns_xyz():
    config = replace(age_estimator_config(), name="mlp-pose", matcher="mlp", pose=True)
    model = build_stack(config).eval()
    features, rows, mask = _batch(config)
    logits, xyz = model(features, rows, mask)
    assert logits.shape == (2, N_SLOTS)
    assert xyz.shape == (2, 3)
    assert torch.isfinite(logits[:, :4]).all()
    assert torch.isneginf(logits[:, 4:]).all()


def test_unknown_matcher_is_rejected():
    with pytest.raises(ValueError, match="unknown matcher"):
        replace(age_estimator_config(), matcher="none")
