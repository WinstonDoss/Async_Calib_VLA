"""Run beside the archived v2-multitask protocol (pass its directory as argv[1])."""
import json
import os
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

protocol = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(protocol))
import run as v2
from lerobot_metaworld_delay.estimator_data import HISTORY, MAX_DELAY
from lerobot_metaworld_delay.estimator_models import DelayMatcher

ENCODERS = ("dilated", "state-mlp", "bidirectional", "transformer")


class HistoryMatcher(DelayMatcher):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind in ("bidirectional", "dilated"):
            # Same weights and receptive-field width in both directional variants.
            rates = (1, 3, 6, 9)
            self.convs = nn.ModuleList(nn.Conv1d(128, 128, 3, dilation=d) for d in rates)
        elif kind == "state-mlp":
            self.convs = nn.ModuleList(nn.Linear(128, 128) for _ in range(2))
        elif kind == "transformer":
            del self.convs
            self.position = nn.Parameter(torch.empty(HISTORY, 128))
            nn.init.normal_(self.position, std=0.02)
            self.attention = nn.TransformerEncoderLayer(
                128, 4, dim_feedforward=192, dropout=0, batch_first=True, norm_first=True
            )
        else:
            raise ValueError(kind)

    def forward(self, features, packed, mask):
        history, valid = packed
        state = self.state(history).relu()
        if self.kind == "transformer":
            state = self.attention(state + self.position, src_key_padding_mask=~valid)
        elif self.kind == "state-mlp":
            for layer in self.convs:
                state = state + layer(state).relu()
        else:
            state = state.transpose(1, 2)
            for layer in self.convs:
                d = layer.dilation[0]
                padding = (2*d, 0) if self.kind == "dilated" else (d, d)
                state = state + layer(F.pad(state, padding)).relu()
            state = state.transpose(1, 2)
        state = state[:, -(MAX_DELAY + 1):].flip([1])
        visual = self.visual(features)
        v = visual[:, None].expand_as(state)
        pair = torch.cat([v, state, v * state, (v - state).abs()], -1)
        return self.score(pair).squeeze(-1).masked_fill(~mask, -torch.inf), self.xyz(visual)


class ObservedData(v2.Data):
    def batch(self, ep, t, mean, std):
        features, history, mask, age, target = super().batch(ep, t, mean, std)
        valid = torch.as_tensor(t, device=self.lags.device)[:, None] + self.lags >= 0
        return features, (history, valid), mask, age, target


def main():
    output = Path(sys.argv[2]).resolve()
    seed = int(sys.argv[3])
    os.chdir(protocol)
    torch.set_num_threads(3)
    items = json.loads(Path("manifest.json").read_text())
    train = ObservedData("train", items)
    dev = ObservedData("dev", items)
    for name in ENCODERS:
        v2.OUT = output / name
        v2.OUT.mkdir(exist_ok=True, parents=True)
        v2.DelayMatcher = lambda: HistoryMatcher(name)
        if not (v2.OUT / f"all-{seed}.json").exists():
            print("training", name, flush=True)
            v2.train(train, dev, "all", seed)
    del train, dev
    test = ObservedData("test", items)
    for name in ENCODERS:
        v2.OUT = output / name
        v2.DelayMatcher = lambda: HistoryMatcher(name)
        v2.evaluate(test, "all", seed)


if __name__ == "__main__":
    main()
