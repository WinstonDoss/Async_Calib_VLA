"""Matcher (fusion + scoring) ablation on the bidirectional-history v2 protocol.

Run from v2-matcher-ablation beside v2-history-ablation:
    PYTHONPATH=../../../src python run_matchers.py ../v2-multitask scores <seed>
Set SMOKE=1 for a 48-step shape/finite-loss check into a separate folder.
"""
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v2-history-ablation"))
from run_ablation import MAX_DELAY, HistoryMatcher, ObservedData, protocol, v2  # noqa: E402

NAMES = ("M0-current", "M1-concat", "M2-deep", "M3-cosine", "M4-bilinear", "M5-spatial", "M6-contextual")
ARMS = ("all", "heldout")
# Whole task families are held out so no near-duplicate variant stays in training.
HELDOUT = frozenset({"door-close-v3", "door-lock-v3", "door-open-v3", "door-unlock-v3",
                     "window-close-v3", "window-open-v3"})
BASELINE = protocol.parent / "v2-history-ablation" / "scores" / "bidirectional"

_allowed = v2.allowed


def allowed(task, arm):
    return task not in HELDOUT if arm == "heldout" else _allowed(task, arm)


v2.allowed = allowed


class Matcher(HistoryMatcher):
    """Bidirectional history trunk and global visual/XYZ heads as M0; only the pair scorer changes."""

    def __init__(self, kind):
        super().__init__("bidirectional")
        self.kind = kind
        if kind == "concat":
            self.score = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))
        elif kind == "deep":
            self.score = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(),
                                       nn.Linear(128, 1))
        elif kind == "cosine":
            del self.score
            self.project_v = nn.Linear(128, 128)
            self.project_h = nn.Linear(128, 128)
            # A raw cosine caps logits at +-1; a learned CLIP-style temperature lets softmax sharpen.
            self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        elif kind == "bilinear":
            del self.score
            self.bilinear = nn.Bilinear(128, 128, 1)
        elif kind == "spatial":
            # Cached features are VisualFeatures.flatten(1) of 512x4x4: channel-major, 16 positions.
            self.tokens = nn.Linear(512, 128)
            self.token_position = nn.Parameter(torch.empty(16, 128))
            nn.init.normal_(self.token_position, std=0.02)
            self.token_norm = nn.LayerNorm(128)
            self.query_norm = nn.LayerNorm(128)
            self.cross = nn.MultiheadAttention(128, 4, batch_first=True)
        elif kind == "contextual":
            del self.score
            self.reduce = nn.Linear(512, 128)
            self.age_position = nn.Parameter(torch.empty(MAX_DELAY + 1, 128))
            nn.init.normal_(self.age_position, std=0.02)
            self.context = nn.TransformerEncoderLayer(128, 4, dim_feedforward=192, dropout=0,
                                                      batch_first=True, norm_first=True)
            self.head = nn.Linear(128, 1)
        else:
            raise ValueError(kind)

    def encode(self, packed):
        history, _ = packed
        state = self.state(history).relu().transpose(1, 2)
        for layer in self.convs:
            d = layer.dilation[0]
            state = state + layer(F.pad(state, (d, d))).relu()
        return state.transpose(1, 2)[:, -(MAX_DELAY + 1):].flip([1])

    def forward(self, features, packed, mask):
        state = self.encode(packed)
        visual = self.visual(features)
        if self.kind == "spatial":
            tokens = features.view(-1, 512, 16).transpose(1, 2)
            tokens = self.token_norm(self.tokens(tokens) + self.token_position)
            v, _ = self.cross(self.query_norm(state), tokens, tokens, need_weights=False)
        else:
            v = visual[:, None].expand_as(state)
        if self.kind == "cosine":
            scale = self.log_scale.clamp(max=math.log(100.0)).exp()
            logits = scale * F.cosine_similarity(self.project_v(v), self.project_h(state), dim=-1)
        elif self.kind == "bilinear":
            logits = self.bilinear(v.contiguous(), state).squeeze(-1)
        elif self.kind == "concat":
            logits = self.score(torch.cat([v, state], -1)).squeeze(-1)
        else:
            pair = torch.cat([v, state, v * state, (v - state).abs()], -1)
            if self.kind == "contextual":
                x = self.context(self.reduce(pair) + self.age_position, src_key_padding_mask=~mask)
                logits = self.head(x).squeeze(-1)
            else:
                logits = self.score(pair).squeeze(-1)
        return logits.masked_fill(~mask, -torch.inf), self.xyz(visual)


KINDS = dict(zip(NAMES[1:], ("concat", "deep", "cosine", "bilinear", "spatial", "contextual")))


def build(name):
    return HistoryMatcher("bidirectional") if name == "M0-current" else Matcher(KINDS[name])


def query_index(data):
    ep = np.repeat(np.arange(len(data.meta)), [m["length"] for m in data.meta])
    t = np.arange(len(ep)) - data.offset[ep]
    keep = t % np.array([m["k"] for m in data.meta])[ep] == 0
    return ep[keep], t[keep]


@torch.inference_mode()
def save_logits(data, name, arm, seed):
    ck = torch.load(v2.OUT / f"{arm}-{seed}.pt", weights_only=True)
    model = build(name).cuda().eval()
    model.load_state_dict(ck["model"])
    ep, t = query_index(data)
    logits, ages = [], []
    for at in range(0, len(ep), 512):
        x, h, mask, age, _ = data.batch(ep[at:at+512], t[at:at+512], ck["mean"], ck["std"])
        logits.append(model(x, h, mask)[0].float().cpu().numpy())
        ages.append(age.cpu().numpy())
    path = v2.OUT / f"logits-{arm}-{seed}.npz"
    np.savez_compressed(path.with_suffix(".tmp.npz"), ep=ep, t=t, age=np.concatenate(ages),
                        logits=np.concatenate(logits))
    path.with_suffix(".tmp.npz").replace(path)


def save_queries(data, output):
    """Model-independent motion descriptors of every test policy query, from raw XYZ rows."""
    path = output / "queries.npz"
    if path.exists():
        return
    ep, t = query_index(data)
    xyz = data.rows[:, :3].cpu().numpy()
    ages = data.ages.cpu().numpy()
    start = data.offset[ep]
    now = start + t
    age = ages[now]
    capture = now - np.minimum(age, t)
    speed = np.linalg.norm(xyz[capture] - xyz[np.maximum(capture - 1, start)], axis=1)
    d = np.arange(MAX_DELAY + 1)
    cand = now[:, None] - d
    dist = np.linalg.norm(xyz[np.maximum(cand, start[:, None])] - xyz[capture][:, None], axis=2)
    dist[d > t[:, None]] = 0
    # Revisit: a candidate >= 3 steps from the true age returns within 5 mm of the capture pose
    # after the path between them left by more than 1 cm. Standing still is not a revisit.
    revisit = np.zeros(len(ep), bool)
    for j in range(MAX_DELAY + 1):
        lo, hi = np.minimum(j, age), np.maximum(j, age)
        between = (d >= lo[:, None]) & (d <= hi[:, None])
        excursion = np.where(between, dist, 0).max(1)
        revisit |= (j <= t) & (np.abs(j - age) >= 3) & (dist[:, j] < 0.005) & (excursion > 0.01)
    np.savez_compressed(path.with_suffix(".tmp.npz"), ep=ep, t=t, age=age, speed=speed, revisit=revisit,
                        task=np.array([data.meta[i]["task"] for i in ep]))
    path.with_suffix(".tmp.npz").replace(path)


def check_heldout(data, dev, arm, seed):
    info = json.loads((v2.OUT / f"{arm}-{seed}.json").read_text())
    if arm != "heldout":
        return
    seen = [m["task"] not in HELDOUT for m in data.meta]
    assert info["eligible_of"] == sum(seen), info
    assert info["dev_episodes"] == sum(m["task"] not in HELDOUT for m in dev.meta), info


def main():
    output = Path(sys.argv[2]).resolve()
    seed = int(sys.argv[3])
    if os.environ.get("SMOKE"):
        v2.STEPS, v2.INTERVAL = 48, 24  # 48x128 draws cover all 6,114 episodes
        output = output.with_name(output.name + "-smoke")
    os.chdir(protocol)
    torch.set_num_threads(3)
    items = json.loads(Path("manifest.json").read_text())
    jobs = [(arm, name) for arm in ARMS for name in NAMES]
    # M0 on all 34 tasks is the archived bidirectional history-ablation model.
    (output / "M0-current").mkdir(parents=True, exist_ok=True)
    if not os.environ.get("SMOKE"):
        for suffix in (".pt", ".json"):
            target = output / "M0-current" / f"all-{seed}{suffix}"
            if not target.exists():
                shutil.copy2(BASELINE / f"all-{seed}{suffix}", target)
    train = ObservedData("train", items)
    dev = ObservedData("dev", items)
    for arm, name in jobs:
        v2.OUT = output / name
        v2.OUT.mkdir(exist_ok=True, parents=True)
        v2.DelayMatcher = lambda name=name: build(name)
        if not (v2.OUT / f"{arm}-{seed}.json").exists():
            model = build(name)
            print("training", arm, name, sum(p.numel() for p in model.parameters()), "parameters", flush=True)
            v2.train(train, dev, arm, seed)
        check_heldout(train, dev, arm, seed)
    del train, dev
    test = ObservedData("test", items)
    save_queries(test, output)
    for arm, name in jobs:
        v2.OUT = output / name
        v2.DelayMatcher = lambda name=name: build(name)
        v2.evaluate(test, arm, seed)
        save_logits(test, name, arm, seed)


if __name__ == "__main__":
    main()
