import torch
from torch import nn

from lerobot_metaworld_delay.history_encoder import (
    DilatedBlock,
    HistoryEncoder,
    LiveDelayModel,
    fact_configs,
    slots_from_tail,
)
from lerobot_metaworld_delay.history_rows import N_SLOTS, tail_length
from lerobot_metaworld_delay.history_training import lowest_mae


def test_encoder_slots_are_ordered_from_age_zero():
    context = 6
    hidden = torch.arange(tail_length(context), dtype=torch.float32).view(1, -1, 1)
    slots = slots_from_tail(hidden, context)
    assert slots.shape[1] == N_SLOTS
    assert slots[0, 0, 0] == hidden[0, -1, 0]
    assert slots[0, -1, 0] == hidden[0, context, 0]


def test_causal_dilation_ignores_the_future_and_bidirectional_uses_it():
    torch.manual_seed(0)
    values = torch.randn(2, 128, 24)
    changed = values.clone()
    changed[:, :, 12:] += 4
    causal = DilatedBlock(2, "causal").eval()
    torch.testing.assert_close(causal(values)[:, :, :12], causal(changed)[:, :, :12])
    both = DilatedBlock(1, "bidirectional").eval()
    nn.init.constant_(both.backward_conv.weight, 0.05)
    nn.init.zeros_(both.backward_conv.bias)
    assert not torch.allclose(both(values)[:, :, :12], both(changed)[:, :, :12])


def test_joint_model_masks_ages_before_the_episode():
    config = fact_configs()[0]
    model = LiveDelayModel(config).eval()
    features = torch.randn(2, 8192)
    rows = torch.randn(2, tail_length(config.context), config.width)
    mask = torch.zeros(2, N_SLOTS, dtype=torch.bool)
    mask[0, :6] = True
    mask[1] = True
    logits, xyz = model(features, rows, mask)
    assert logits.shape == (2, N_SLOTS)
    assert xyz.shape == (2, 3)
    assert torch.isneginf(logits[0, 6:]).all()
    assert torch.isfinite(logits[0, :6]).all()
    assert torch.isfinite(logits[1]).all()


def test_mixer_outputs_cover_every_candidate():
    context = 8
    rows = torch.randn(2, tail_length(context), 4)
    for mixer in ("pointwise", "conv", "gru"):
        encoded = HistoryEncoder(4, mixer, "bidirectional").eval()(rows, context)
        assert encoded.shape == (2, N_SLOTS, 128)


def test_tied_development_mae_keeps_the_earlier_config():
    earlier, later = fact_configs()[:2]
    chosen = lowest_mae([(earlier, {"mae_steps": 1.5}), (later, {"mae_steps": 1.5})])
    assert chosen.name == earlier.name
    chosen = lowest_mae([(earlier, {"mae_steps": 2.0}), (later, {"mae_steps": 1.0})])
    assert chosen.name == later.name
