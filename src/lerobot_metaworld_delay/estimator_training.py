"""Dataset preparation, supervised training and paired evaluation."""

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .estimator_data import (
    ENCODERS,
    HISTORY,
    MAX_DELAY,
    PROTOCOL,
    PROTOCOLS,
    SPLITS,
    K,
    checkpoint_path,
    digest,
    encoder_suffix,
    records,
    save_atomic,
    save_json,
    window,
)
from .estimator_models import (
    FEATURE_SIZE,
    IMAGE_SIZE,
    DelayMatcher,
    PositionMatcher,
    VisualFeatures,
    receive_frames,
)
from .siglip_camera import SIGLIP_FEATURE_SIZE, receive_frames_siglip

MODELS = {"position": PositionMatcher, "matcher": DelayMatcher}
DEVICE = "cuda"
MODEL_SEED = 1729


FEATURE_SIZES = {"resnet18": FEATURE_SIZE, "siglip-mw": SIGLIP_FEATURE_SIZE}


def visual_encoder(encoder="resnet18"):
    if encoder == "siglip-mw":
        from .siglip_camera import SigLIPFeatures

        return SigLIPFeatures().to(DEVICE)
    if encoder != "resnet18":
        raise ValueError(f"unknown encoder {encoder!r}; choose from {list(ENCODERS)}")
    path = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
    if not digest(path).startswith("f37072fd"):
        raise ValueError("unexpected ImageNet ResNet-18 weights")
    return VisualFeatures(path).to(DEVICE)


def receive(encoder, frames):
    """Camera frame(s) as numpy -> the encoder's uint8 input tensor on the GPU."""
    if encoder == "siglip-mw":
        return receive_frames_siglip(frames).to(DEVICE)
    frames = np.asarray(frames)
    if frames.shape[-3:] == (IMAGE_SIZE, IMAGE_SIZE, 3):
        # Already resized when the dataset was collected (schema 1).
        return torch.from_numpy(frames).to(DEVICE)
    return receive_frames(frames).to(DEVICE)


def build_model(name, encoder="resnet18"):
    return MODELS[name](feature_size=FEATURE_SIZES[encoder])


class Dataset:
    def __init__(self, out, encoder="resnet18"):
        manifest = json.loads((out / "dataset.json").read_text())
        expected = {
            str(seed): split for split, seeds in SPLITS.items() for seed in seeds
        }
        actual = {key: row["split"] for key, row in manifest["episodes"].items()}
        if expected != actual or manifest["protocol"] not in PROTOCOLS.values():
            raise ValueError("incomplete dataset or incompatible split/protocol")
        if ENCODERS[encoder]["raw_frames"] and manifest["protocol"] == PROTOCOL:
            raise ValueError(
                f"{encoder} needs raw frames, but {out} stores 128 x 128 frames; "
                "collect a schema-2 dataset with --frames raw"
            )
        self.protocol = manifest["protocol"]
        size = FEATURE_SIZES[encoder]
        tag = ENCODERS[encoder]["cache"]
        encoder_net = None
        rows, maps = [], []
        self.episodes = {split: [] for split in SPLITS}
        start = 0
        for seed, split in expected.items():
            shard = out / "episodes" / f"{seed}.npz"
            sha = digest(shard)
            if sha != manifest["episodes"][seed]["sha256"]:
                raise ValueError(f"shard digest mismatch: {seed}")
            cache = out / "features" / f"{tag}-{sha}.npy"
            with np.load(shard, allow_pickle=False) as episode:
                r = records(episode["state"], episode["action"])
                if not cache.exists():
                    encoder_net = encoder_net or visual_encoder(encoder)
                    with torch.no_grad():
                        rgb = episode["rgb"]
                        features = torch.cat(
                            [
                                encoder_net(receive(encoder, rgb[i : i + 32]))
                                .half()
                                .cpu()
                                for i in range(0, len(rgb), 32)
                            ]
                        )
                    save_atomic(
                        cache, lambda f, features=features: np.save(f, features.numpy())
                    )
            features = np.load(cache, allow_pickle=False)
            if features.shape != (len(r), size):
                raise ValueError(f"invalid features: {seed}")
            self.episodes[split].append((start, len(r)))
            rows.append(r)
            maps.append(features)
            start += len(r)
        train_rows = np.concatenate(rows[: len(SPLITS["train"])])
        self.mean = torch.tensor(train_rows.mean(0), device=DEVICE)
        self.std = torch.tensor(train_rows.std(0).clip(1e-5), device=DEVICE)
        self.rows = (
            torch.from_numpy(np.concatenate(rows)).cuda() - self.mean
        ) / self.std
        self.features = torch.from_numpy(np.concatenate(maps)).cuda()

    def batch(self, triples):
        start, step, requested = torch.as_tensor(triples, device=self.rows.device).T
        age = torch.minimum(step, requested)
        index = start + step
        # Exclude all history from earlier episodes.
        h = step[:, None] + torch.arange(1 - HISTORY, 1, device=self.rows.device)
        history = self.rows[start[:, None] + h.clamp_min(0)].masked_fill(
            (h < 0)[:, :, None], 0
        )
        mask = torch.arange(MAX_DELAY + 1, device=self.rows.device) <= step[:, None]
        return (
            self.features[index - age].float(),
            history,
            mask,
            age,
            self.rows[index - age, :3],
        )

    def grid(self, split):
        # Query times strictly before terminal observations, at deployment cadence.
        return np.array(
            [
                (start, t, d)
                for start, length in self.episodes[split]
                for t in range(0, length - 1, K)
                for d in range(MAX_DELAY + 1)
            ]
        )

    def draw(self, rng):
        starts, lengths = np.array(self.episodes["train"]).T
        episode = rng.integers(len(starts), size=128)
        steps = rng.integers(lengths[episode] - 1)
        return np.stack(
            [starts[episode], steps, rng.integers(MAX_DELAY + 1, size=128)], 1
        )


@torch.no_grad()
def predictions(model, data, grid):
    logits, ages = [], []
    model.eval()
    for first in range(0, len(grid), 128):
        x, h, mask, age, _ = data.batch(grid[first : first + 128])
        logits.append(model(x, h, mask)[0].cpu())
        ages.append(age.cpu())
    return torch.cat(logits), torch.cat(ages)


def temperature(scores, ages):
    # Positive scalar, selected only on held-out validation episodes.
    grid = torch.logspace(-1, 1, 161)
    losses = [F.cross_entropy(scores / t, ages) for t in grid]
    return float(grid[torch.stack(losses).argmin()])


def train(out, encoder="resnet18"):
    data = Dataset(out, encoder)
    validation = data.grid("validation")
    post = validation[:, 1] >= MAX_DELAY
    manifest_hash = digest(out / "dataset.json")
    for name, factory in MODELS.items():
        torch.manual_seed(MODEL_SEED)
        rng = np.random.default_rng(MODEL_SEED)
        model = build_model(name, encoder).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
        best = float("inf")
        log = []
        for epoch in range(1, 31):
            model.train()
            losses = []
            for _ in range(64):
                x, h, mask, age, xyz = data.batch(data.draw(rng))
                scores, prediction = model(x, h, mask)
                loss = F.smooth_l1_loss(prediction, xyz)
                if name == "matcher":
                    loss = F.cross_entropy(scores, age) + 0.1 * loss
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
            scores, ages = predictions(model, data, validation)
            mae = (scores.argmax(1)[post] - ages[post]).abs().float().mean().item()
            log.append(
                {"epoch": epoch, "loss": float(np.mean(losses)), "validation_mae": mae}
            )
            if mae < best:
                best = mae
                checkpoint = {
                    "name": name,
                    "encoder": encoder,
                    "model": model.state_dict(),
                    "mean": data.mean.cpu(),
                    "std": data.std.cpu(),
                    "epoch": epoch,
                    "manifest_hash": manifest_hash,
                    "temperature": temperature(scores, ages)
                    if name == "matcher"
                    else 1.0,
                }
                save_atomic(
                    checkpoint_path(out, name, encoder),
                    lambda f, checkpoint=checkpoint: torch.save(checkpoint, f),
                )
            print(name, epoch, "validation MAE", round(mae, 3), flush=True)
        save_json(out / f"{name}{encoder_suffix(encoder)}-training.json", log)


def load_model(out, name, encoder="resnet18"):
    path = checkpoint_path(out, name, encoder)
    ck = torch.load(path, map_location=DEVICE, weights_only=True)
    if ck["manifest_hash"] != digest(out / "dataset.json") or ck["name"] != name:
        raise ValueError("incompatible dataset/checkpoint")
    # Checkpoints from before the encoder option are ResNet-18.
    if ck.setdefault("encoder", "resnet18") != encoder:
        raise ValueError(f"{path} was trained with {ck['encoder']}, not {encoder}")
    model = build_model(name, encoder).cuda().eval()
    model.load_state_dict(ck["model"])
    return model, ck


def metrics(scores, ages, temp, probabilistic):
    error = scores.argmax(1) - ages
    result = {
        "count": len(ages),
        "mae_steps": error.abs().float().mean().item(),
        "signed_steps": error.float().mean().item(),
        "accuracy": (error == 0).float().mean().item(),
    }
    result["mae_ms"] = 12.5 * result["mae_steps"]
    if probabilistic:
        p = (scores / temp).softmax(-1)
        vals, order = p.sort(descending=True)
        inside = (vals.cumsum(1) - vals) < 0.90
        covered = ((order == ages[:, None]) & inside).any(1)
        result.update(
            nll=F.cross_entropy(scores / temp, ages).item(),
            coverage90=covered.float().mean().item(),
            mean_set_size90=inside.sum(1).float().mean().item(),
        )
    return result


def evaluate(out, encoder="resnet18"):
    data = Dataset(out, encoder)
    grid = data.grid("test")
    post = grid[:, 1] >= MAX_DELAY
    result = {}
    for name in MODELS:
        model, ck = load_model(out, name, encoder)
        scores, ages = predictions(model, data, grid)
        groups = {
            "startup": ~post,
            "post_startup": post,
            "200ms": post & (grid[:, 2] == 16),
            "400ms": post & (grid[:, 2] == 32),
        }
        result[name] = {
            key: metrics(scores[m], ages[m], ck["temperature"], name == "matcher")
            for key, m in groups.items()
        }
    save_json(out / f"offline{encoder_suffix(encoder)}.json", result)
    print(json.dumps(result, indent=2))


class OnlineEstimator:
    def __init__(self, encoder, model, checkpoint):
        self.encoder, self.model, self.ck = encoder, model, checkpoint
        self.encoder_name = checkpoint.get("encoder", "resnet18")
        expected = {"resnet18": "VisualFeatures", "siglip-mw": "SigLIPFeatures"}
        if type(encoder).__name__ != expected[self.encoder_name]:
            raise ValueError(
                f"checkpoint needs {expected[self.encoder_name]}, "
                f"got {type(encoder).__name__}"
            )

    @torch.inference_mode()
    def __call__(self, image, states, actions):
        torch.cuda.synchronize()
        begin = time.perf_counter()
        t = len(states) - 1
        # Match offline deltas even at the left edge of a truncated window.
        first = max(0, t - HISTORY)
        rows = records(
            np.asarray(states[first:]), np.asarray(actions[first:]).reshape(-1, 4)
        )
        h, mask = window(rows, len(rows) - 1)
        hist = (torch.from_numpy(h).cuda() - self.ck["mean"]) / self.ck["std"]
        hist[: max(HISTORY - t - 1, 0)] = 0
        if self.encoder_name == "resnet18":
            x = self.encoder(receive_frames(image).cuda()).half().float()
        else:
            x = self.encoder(receive(self.encoder_name, image)).half().float()
        scores, _ = self.model(x, hist[None], torch.from_numpy(mask[None]).cuda())
        shift = int(scores.argmax(1))
        audit = {}
        if self.ck["name"] == "matcher":
            audit["probabilities"] = (
                (scores[0] / self.ck["temperature"]).softmax(0).tolist()
            )
        torch.cuda.synchronize()
        audit["estimator_ms"] = 1000 * (time.perf_counter() - begin)
        return shift, audit


def pilot(controller, out, encoder="resnet18"):
    suffix = encoder_suffix(encoder)
    protocol = json.loads((out / "dataset.json").read_text())["protocol"]
    net = visual_encoder(encoder)
    estimators = {
        name: OnlineEstimator(net, *load_model(out, name, encoder)) for name in MODELS
    }
    signatures = {name: digest(checkpoint_path(out, name, encoder)) for name in MODELS}
    cells = [("sync", 0)] + [
        (c, d) for d in (16, 32) for c in ("naive", "oracle", *MODELS)
    ]
    totals = Counter()
    for seed in range(10200, 10205):
        for name, delay in cells:
            path = out / f"pilot{suffix}" / f"{seed}-{name}-{delay}.json"
            if path.exists():
                row = json.loads(path.read_text())
                if row["checkpoints"] != signatures or row["protocol"] != protocol:
                    raise ValueError("existing pilot is for another model or protocol")
            else:
                row, _ = controller.episode(seed, delay, name, estimators.get(name))
                row.update(checkpoints=signatures, protocol=protocol, encoder=encoder)
                save_json(path, row)
            totals[f"{name}-{delay}"] += int(row["success"])
            print("pilot", seed, name, delay, row["success"], row["steps"], flush=True)
    save_json(
        out / f"pilot-summary{suffix}.json",
        {"successes": dict(totals), "seeds": list(range(10200, 10205))},
    )
    from .estimator_report import write_report

    write_report(out, suffix)
