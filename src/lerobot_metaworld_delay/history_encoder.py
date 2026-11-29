"""History encoder and the joint age model trained on live episodes.

The encoder reads one short tail and writes a 128-d vector on every candidate
age. The image projection and the comparison scorer train with it. ResNet-18
stays outside this module and stays frozen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F

from .history_rows import N_SLOTS, input_dim, tail_length

WIDTH = 128
DILATIONS = (1, 2, 4, 8)


@dataclass(frozen=True)
class EncoderConfig:
    name: str
    facts: tuple[str, ...]
    direction: str
    context: int
    mixer: str
    relative: bool
    epochs: int

    def __post_init__(self) -> None:
        if self.direction not in ("causal", "bidirectional"):
            raise ValueError(f"unknown direction {self.direction}")
        if self.mixer not in ("conv", "pointwise", "gru"):
            raise ValueError(f"unknown mixer {self.mixer}")
        if self.context < 0:
            raise ValueError(f"context must be nonnegative, got {self.context}")
        if self.epochs < 1:
            raise ValueError(f"epochs must be positive, got {self.epochs}")
        input_dim(self.facts, self.relative)

    @property
    def width(self) -> int:
        return input_dim(self.facts, self.relative)

    def as_dict(self) -> dict:
        values = asdict(self)
        values["facts"] = list(self.facts)
        return values


def _base(**overrides) -> dict:
    values = {
        "direction": "bidirectional",
        "context": 24,
        "mixer": "conv",
        "relative": False,
        "epochs": 10,
    }
    values.update(overrides)
    return values


def fact_configs() -> tuple[EncoderConfig, ...]:
    """Bidirectional dilated conv, context 24, adding one fact group at a time."""
    groups = (
        ("facts-state", ("state",)),
        ("facts-motion", ("state", "motion")),
        ("facts-command", ("state", "motion", "command")),
        ("facts-gap", ("state", "motion", "command", "gap")),
    )
    shared = _base()
    return tuple(EncoderConfig(name, facts, **shared) for name, facts in groups)


def with_name(config: EncoderConfig, name: str, **changes) -> EncoderConfig:
    return replace(config, name=name, **changes)


class DilatedBlock(nn.Module):
    """Kernel-3 dilated conv. Causal sees only the past. Bidirectional also sees the future."""

    def __init__(self, dilation: int, direction: str):
        super().__init__()
        self.dilation = dilation
        self.direction = direction
        self.forward_conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)
        if direction == "bidirectional":
            self.backward_conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)

    def _causal(self, conv: nn.Conv1d, values: torch.Tensor) -> torch.Tensor:
        pad = 2 * self.dilation
        return conv(F.pad(values, (pad, 0)))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        forward = self._causal(self.forward_conv, values)
        if self.direction == "causal":
            mixed = forward
        else:
            backward = self._causal(self.backward_conv, values.flip(-1)).flip(-1)
            mixed = forward + backward
        return values + mixed.relu()


def slots_from_tail(hidden: torch.Tensor, context: int) -> torch.Tensor:
    """Flip the chronological candidate rows so slot 0 is age 0."""
    candidates = hidden[:, context:].flip(1)
    if candidates.shape[1] != N_SLOTS:
        raise RuntimeError(f"expected {N_SLOTS} candidate slots, got {candidates.shape[1]}")
    return candidates


class HistoryEncoder(nn.Module):
    """One pass over the tail. Slot 0 is age 0, the query step."""

    def __init__(self, in_dim: int, mixer: str, direction: str):
        super().__init__()
        self.context_mixer = mixer
        self.project = nn.Linear(in_dim, WIDTH)
        if mixer == "pointwise":
            self.mix = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH))
        elif mixer == "conv":
            self.mix = nn.ModuleList(DilatedBlock(dilation, direction) for dilation in DILATIONS)
        elif mixer == "gru":
            self.mix = nn.GRU(
                WIDTH, WIDTH, batch_first=True, bidirectional=direction == "bidirectional"
            )
            self.readout = nn.Linear(WIDTH * (2 if direction == "bidirectional" else 1), WIDTH)
        else:
            raise ValueError(f"unknown mixer {mixer}")
        self.output = nn.Linear(WIDTH, WIDTH)

    def forward(self, rows: torch.Tensor, context: int) -> torch.Tensor:
        if rows.shape[1] != tail_length(context):
            raise ValueError(f"expected tail {tail_length(context)}, got {rows.shape[1]}")
        hidden = self.project(rows).relu()
        if self.context_mixer == "pointwise":
            hidden = hidden + self.mix(hidden)
        elif self.context_mixer == "conv":
            hidden = hidden.transpose(1, 2)
            for block in self.mix:
                hidden = block(hidden)
            hidden = hidden.transpose(1, 2)
        else:
            hidden, _ = self.mix(hidden)
            hidden = self.readout(hidden).relu()
        return self.output(slots_from_tail(hidden, context))


class LiveDelayModel(nn.Module):
    """Photo projection, history encoder, and the shared comparison scorer."""

    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.visual = nn.Sequential(nn.Linear(8192, WIDTH), nn.LayerNorm(WIDTH), nn.ReLU())
        self.xyz = nn.Linear(WIDTH, 3)
        self.history = HistoryEncoder(config.width, config.mixer, config.direction)
        self.score = nn.Sequential(nn.Linear(WIDTH * 4, WIDTH), nn.ReLU(), nn.Linear(WIDTH, 1))

    def forward(self, features: torch.Tensor, rows: torch.Tensor, mask: torch.Tensor):
        visual = self.visual(features)
        hist = self.history(rows, self.config.context)
        visual_slots = visual[:, None].expand_as(hist)
        pair = torch.cat([visual_slots, hist, visual_slots * hist, (visual_slots - hist).abs()], -1)
        logits = self.score(pair).squeeze(-1)
        return logits.masked_fill(~mask, -torch.inf), self.xyz(visual)
