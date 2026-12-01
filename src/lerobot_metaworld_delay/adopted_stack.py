"""The stack kept from both branches.

ResNet-18 supplies the 8192-d image features. The history encoder is the
facts-state bidirectional conv from feature/history-encoder. The matcher is
the M6 candidate self-attention scorer from the v2 matcher ablation, sized to
this encoder's 25 age slots.
"""

from __future__ import annotations

import torch
from torch import nn

from .history_encoder import WIDTH, EncoderConfig, HistoryEncoder
from .history_rows import N_SLOTS

RESNET_FEATURES = 8192


def history_config() -> EncoderConfig:
    """The trained facts-state winner: state only, bidirectional, context 24."""
    return EncoderConfig(
        name="facts-state",
        facts=("state",),
        direction="bidirectional",
        context=24,
        mixer="conv",
        relative=False,
        epochs=30,
    )


class SelfAttentionMatcher(nn.Module):
    """M6: the candidate ages attend to each other, then one score per age."""

    def __init__(self, n_slots: int = N_SLOTS):
        super().__init__()
        self.reduce = nn.Linear(WIDTH * 4, WIDTH)
        self.age_position = nn.Parameter(torch.empty(n_slots, WIDTH))
        nn.init.normal_(self.age_position, std=0.02)
        self.context = nn.TransformerEncoderLayer(
            WIDTH, 4, dim_feedforward=192, dropout=0, batch_first=True, norm_first=True
        )
        self.head = nn.Linear(WIDTH, 1)

    def forward(self, pair: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        hidden = self.context(self.reduce(pair) + self.age_position, src_key_padding_mask=~mask)
        return self.head(hidden).squeeze(-1)


class AdoptedDelayModel(nn.Module):
    """ResNet features, the facts-state history encoder, and the M6 matcher."""

    def __init__(self, config: EncoderConfig | None = None):
        super().__init__()
        self.config = history_config() if config is None else config
        self.visual = nn.Sequential(nn.Linear(RESNET_FEATURES, WIDTH), nn.LayerNorm(WIDTH), nn.ReLU())
        self.xyz = nn.Linear(WIDTH, 3)
        self.history = HistoryEncoder(self.config.width, self.config.mixer, self.config.direction)
        self.matcher = SelfAttentionMatcher()

    def forward(self, features: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor):
        visual = self.visual(features)
        hist = self.history(rows, self.config.context)
        visual_slots = visual[:, None].expand_as(hist)
        pair = torch.cat([visual_slots, hist, visual_slots * hist, (visual_slots - hist).abs()], -1)
        logits = self.matcher(pair, mask)
        return logits.masked_fill(~mask, -torch.inf), self.xyz(visual)
