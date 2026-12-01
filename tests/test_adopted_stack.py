import torch

from lerobot_metaworld_delay.adopted_stack import AdoptedDelayModel, history_config
from lerobot_metaworld_delay.history_rows import N_SLOTS, tail_length


def test_adopted_stack_uses_the_facts_state_encoder_and_scores_every_age():
    config = history_config()
    assert config.facts == ("state",)
    assert config.direction == "bidirectional"
    assert config.context == 24
    assert config.mixer == "conv"
    model = AdoptedDelayModel(config).eval()
    features = torch.randn(2, 8192)
    rows = torch.randn(2, tail_length(config.context), config.width)
    mask = torch.zeros(2, N_SLOTS, dtype=torch.bool)
    mask[:, :4] = True
    logits, xyz = model(features, rows, mask)
    assert logits.shape == (2, N_SLOTS)
    assert xyz.shape == (2, 3)
    assert torch.isneginf(logits[:, 4:]).all()
    assert torch.isfinite(logits[:, :4]).all()
