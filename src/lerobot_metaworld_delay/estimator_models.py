"""Frozen visual backbone and two separately trainable delay estimators."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .estimator_data import MAX_DELAY


class VisualFeatures(nn.Module):
    def __init__(self, weights):
        super().__init__()
        net = resnet18()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.layers = nn.Sequential(*list(net.children())[:-2])
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.requires_grad_(False).eval()

    def forward(self, rgb):
        x = rgb.permute(0, 3, 1, 2).float().div(255)
        return self.layers((x - self.mean) / self.std).flatten(1)


class PositionMatcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.position = nn.Sequential(
            nn.Linear(512 * 4 * 4, 128), nn.ReLU(), nn.Linear(128, 3)
        )

    def forward(self, features, history, mask):
        xyz = self.position(features)
        candidates = history[:, -(MAX_DELAY + 1) :, :3].flip([1])
        scores = -(candidates - xyz[:, None]).square().sum(-1)
        return scores.masked_fill(~mask, -torch.inf), xyz


class DelayMatcher(nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = nn.Sequential(
            nn.Linear(512 * 4 * 4, 128), nn.LayerNorm(128), nn.ReLU()
        )
        self.xyz = nn.Linear(128, 3)
        self.state = nn.Linear(12, 128)
        self.convs = nn.ModuleList(nn.Conv1d(128, 128, 3) for _ in range(2))
        self.score = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, features, history, mask):
        visual = self.visual(features)
        state = self.state(history).relu().transpose(1, 2)
        for conv in self.convs:
            state = state + conv(F.pad(state, (2, 0))).relu()
        state = state.transpose(1, 2)[:, -(MAX_DELAY + 1) :].flip([1])
        v = visual[:, None].expand_as(state)
        pair = torch.cat([v, state, v * state, (v - state).abs()], -1)
        logits = self.score(pair).squeeze(-1)
        return logits.masked_fill(~mask, -torch.inf), self.xyz(visual)
