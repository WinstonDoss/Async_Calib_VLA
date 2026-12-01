"""Selectable delay stack.

ResNet-18 supplies the 8192-d image features. A stack config chooses the
history encoder, the matcher, and whether a pose head is attached. The
submission config is ``age-estimator``: facts-state, the self-attention
matcher, and no pose head.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from .history_encoder import WIDTH, EncoderConfig, HistoryEncoder
from .history_rows import N_SLOTS, input_dim

RESNET_FEATURES = 8192
MATCHERS = ("mlp", "attention")


@dataclass(frozen=True)
class StackConfig:
    """History-encoder fields plus the matcher and the pose head."""

    name: str
    facts: tuple[str, ...]
    direction: str
    context: int
    mixer: str
    relative: bool
    epochs: int
    matcher: str
    pose: bool

    def __post_init__(self) -> None:
        if self.matcher not in MATCHERS:
            raise ValueError(f"unknown matcher {self.matcher}")
        if not isinstance(self.pose, bool):
            raise ValueError(f"pose must be true or false, got {self.pose}")
        self.encoder()

    def encoder(self) -> EncoderConfig:
        return EncoderConfig(
            name=self.name,
            facts=self.facts,
            direction=self.direction,
            context=self.context,
            mixer=self.mixer,
            relative=self.relative,
            epochs=self.epochs,
        )

    @property
    def width(self) -> int:
        return input_dim(self.facts, self.relative)

    def as_dict(self) -> dict:
        values = asdict(self)
        values["facts"] = list(self.facts)
        return values

    @classmethod
    def from_dict(cls, raw: dict) -> "StackConfig":
        return cls(
            name=raw["name"],
            facts=tuple(raw["facts"]),
            direction=raw["direction"],
            context=int(raw["context"]),
            mixer=raw["mixer"],
            relative=bool(raw["relative"]),
            epochs=int(raw["epochs"]),
            matcher=raw["matcher"],
            pose=bool(raw["pose"]),
        )


def age_estimator_config() -> StackConfig:
    """The submission run: facts-state history, self-attention, no pose head."""
    return StackConfig(
        name="age-estimator",
        facts=("state",),
        direction="bidirectional",
        context=24,
        mixer="conv",
        relative=False,
        epochs=30,
        matcher="attention",
        pose=False,
    )


def named_stacks() -> dict[str, StackConfig]:
    config = age_estimator_config()
    return {config.name: config}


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


class DelayStack(nn.Module):
    """Image projection, history encoder, and the matcher named by the config."""

    def __init__(self, config: StackConfig):
        super().__init__()
        self.config = config
        self.visual = nn.Sequential(nn.Linear(RESNET_FEATURES, WIDTH), nn.LayerNorm(WIDTH), nn.ReLU())
        self.history = HistoryEncoder(config.width, config.mixer, config.direction)
        if config.matcher == "attention":
            self.matcher = SelfAttentionMatcher()
        else:
            self.matcher = nn.Sequential(nn.Linear(WIDTH * 4, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))
        self.xyz = nn.Linear(WIDTH, 3) if config.pose else None

    def forward(self, features: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor):
        visual = self.visual(features)
        hist = self.history(rows, self.config.context)
        visual_slots = visual[:, None].expand_as(hist)
        pair = torch.cat(
            [visual_slots, hist, visual_slots * hist, (visual_slots - hist).abs()], -1
        )
        if self.config.matcher == "attention":
            logits = self.matcher(pair, mask)
        else:
            logits = self.matcher(pair).squeeze(-1)
        logits = logits.masked_fill(~mask, -torch.inf)
        if self.xyz is None:
            return logits
        return logits, self.xyz(visual)


def build_stack(config: StackConfig) -> DelayStack:
    return DelayStack(config)
