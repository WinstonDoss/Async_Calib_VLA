"""Cache live-episode features and train one history-encoder configuration.

Development positions choose the checkpoint. The test split is not read unless
a caller asks for the final report.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .adopted_stack import StackConfig, build_stack
from .estimator_data import digest, save_atomic, save_json
from .estimator_models import VisualFeatures
from .history_encoder import EncoderConfig, LiveDelayModel, fact_configs, with_name
from .history_rows import (
    MAX_AGE,
    GroupStats,
    assemble_tail,
    build_tail,
    capture_index,
    episode_groups,
    fit_group_stats,
    photo_index,
    standardize,
    valid_steps,
)

DEVICE = "cuda"
MODEL_SEED = 1729
BATCH = 128
BATCHES_PER_EPOCH = 64
LEARNING_RATE = 3e-4
TIE_DISTANCE_M = 0.01
FEATURE_BATCH = 64
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"


@dataclass
class SplitData:
    paths: list[Path]
    states: list[np.ndarray]
    actions: list[np.ndarray]
    ages: list[np.ndarray]
    features: list[Path]
    valid: list[np.ndarray]

    @property
    def usable(self) -> list[int]:
        return [index for index, steps in enumerate(self.valid) if len(steps)]


def episode_paths(root: Path, split: str) -> list[Path]:
    folder = Path(root) / split
    paths = sorted(
        path for path in folder.glob("*/*.npz") if not path.name.endswith(".partial.npz")
    )
    if not paths:
        raise ValueError(f"no episodes in {folder}")
    return paths


def feature_path(cache: Path, dataset: Path, split: str, episode: Path) -> Path:
    relative = episode.relative_to(Path(dataset) / split)
    return Path(cache) / split / relative.with_suffix(".npy")


def frozen_visual() -> VisualFeatures:
    if not digest(WEIGHTS).startswith("f37072fd"):
        raise ValueError("unexpected ImageNet ResNet-18 weights")
    return VisualFeatures(WEIGHTS).to(DEVICE)


def _feature_shape_ok(path: Path, steps: int) -> bool:
    if not path.exists():
        return False
    cached = np.load(path, mmap_mode="r")
    return cached.dtype == np.float16 and cached.shape == (steps, 8192)


def cache_features(dataset: Path, split: str, cache: Path, *, allow_test: bool = False) -> None:
    """Write one float16 ResNet-18 file per episode. Skip files that already match."""
    if split == "test" and not allow_test:
        raise ValueError("test features are cached only for the final report")
    encoder = frozen_visual()
    paths = episode_paths(dataset, split)
    for done, episode in enumerate(paths, start=1):
        dest = feature_path(cache, dataset, split, episode)
        with np.load(episode, allow_pickle=False) as stored:
            steps = len(stored["state"])
        if _feature_shape_ok(dest, steps):
            continue
        with np.load(episode, allow_pickle=False) as stored:
            images = stored["image"]
        if images.shape[0] != steps:
            raise ValueError(f"{episode} image count does not match its states")
        parts = []
        with torch.inference_mode():
            for start in range(0, steps, FEATURE_BATCH):
                batch = torch.from_numpy(np.ascontiguousarray(images[start : start + FEATURE_BATCH])).to(DEVICE)
                parts.append(encoder(batch).half().cpu().numpy())
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_name(dest.stem + ".partial.npy")
        np.save(temporary, np.concatenate(parts, axis=0))
        temporary.replace(dest)
        if done % 50 == 0 or done == len(paths):
            print(f"features {split} {done}/{len(paths)}", flush=True)


def load_split(dataset: Path, split: str, cache: Path) -> SplitData:
    paths = episode_paths(dataset, split)
    states, actions, ages, features, valid = [], [], [], [], []
    for episode in paths:
        with np.load(episode, allow_pickle=False) as stored:
            state = stored["state"].astype(np.float32)
            action = stored["action"].astype(np.float32)
            age = stored["age"].astype(np.int64)
        if age.max(initial=0) > MAX_AGE:
            raise ValueError(f"{episode} has an age above {MAX_AGE}")
        cached = feature_path(cache, dataset, split, episode)
        if not _feature_shape_ok(cached, len(state)):
            raise ValueError(f"missing features for {episode}")
        states.append(state)
        actions.append(action)
        ages.append(age)
        features.append(cached)
        valid.append(valid_steps(age))
    return SplitData(paths, states, actions, ages, features, valid)


def fit_training_stats(data: SplitData) -> GroupStats:
    return fit_group_stats(list(zip(data.states, data.actions)))


def _query_arrays(
    data: SplitData,
    stats: GroupStats,
    config: EncoderConfig,
    index: int,
    step: int,
    feature: np.ndarray | None = None,
):
    age = int(data.ages[index][step])
    rows, mask = build_tail(
        data.states[index],
        data.actions[index],
        stats,
        step,
        config.context,
        config.facts,
        config.relative,
    )
    if feature is None:
        feature = np.load(data.features[index], mmap_mode="r")
    photo = np.asarray(feature[photo_index(step)], dtype=np.float32)
    state, motion, command = episode_groups(data.states[index], data.actions[index])
    std_state, _, _ = standardize(state, motion, command, stats)
    xyz = std_state[capture_index(step, age), :3].astype(np.float32)
    return photo, rows, mask, age, xyz


def sample_batch(data: SplitData, stats: GroupStats, config: EncoderConfig, rng: np.random.Generator):
    if not data.usable:
        raise ValueError("split has no steps whose capture time is inside the episode")
    chosen = rng.choice(np.asarray(data.usable), size=BATCH)
    photos, rows, masks, ages, xyzs = [], [], [], [], []
    for index in chosen:
        steps = data.valid[int(index)]
        step = int(steps[rng.integers(len(steps))])
        photo, row, mask, age, xyz = _query_arrays(data, stats, config, int(index), step)
        photos.append(photo)
        rows.append(row)
        masks.append(mask)
        ages.append(age)
        xyzs.append(xyz)
    return (
        torch.from_numpy(np.stack(photos)).to(DEVICE),
        torch.from_numpy(np.stack(rows)).to(DEVICE),
        torch.from_numpy(np.stack(masks)).to(DEVICE),
        torch.tensor(ages, dtype=torch.long, device=DEVICE),
        torch.from_numpy(np.stack(xyzs)).to(DEVICE),
    )


def _tie_flags(state: np.ndarray, steps: np.ndarray, age: np.ndarray) -> np.ndarray:
    xyz = state[:, :3]
    flags = np.zeros(len(steps), dtype=bool)
    query_age = age[steps]
    for slot in range(MAX_AGE + 1):
        eligible = (query_age != slot) & (steps >= slot)
        if not np.any(eligible):
            continue
        chosen = np.flatnonzero(eligible)
        origin = xyz[steps[chosen] - query_age[chosen]]
        other = xyz[steps[chosen] - slot]
        close = np.linalg.norm(other - origin, axis=1) < TIE_DISTANCE_M
        flags[chosen[close]] = True
    return flags


def _age_scores(output: torch.Tensor | tuple) -> torch.Tensor:
    if isinstance(output, tuple):
        return output[0]
    return output


def _build_model(config: EncoderConfig | StackConfig) -> nn.Module:
    if isinstance(config, StackConfig):
        return build_stack(config)
    return LiveDelayModel(config)


def _loss(model: nn.Module, features, rows, mask, age, xyz) -> torch.Tensor:
    output = model(features, rows, mask)
    loss = F.cross_entropy(_age_scores(output), age)
    if isinstance(output, tuple):
        loss = loss + 0.1 * F.smooth_l1_loss(output[1], xyz)
    return loss


@torch.inference_mode()
def evaluate(model: nn.Module, data: SplitData, stats: GroupStats, config: EncoderConfig | StackConfig) -> dict:
    model.eval()
    errors, hits, tie_errors = [], [], []
    for index, steps in enumerate(data.valid):
        if len(steps) == 0:
            continue
        feature = np.load(data.features[index])
        raw_state, raw_motion, raw_command = episode_groups(data.states[index], data.actions[index])
        std_state, std_motion, std_command = standardize(raw_state, raw_motion, raw_command, stats)
        photos, rows, masks, ages = [], [], [], []
        for step in steps:
            step = int(step)
            row, mask = assemble_tail(
                raw_state,
                std_state,
                std_motion,
                std_command,
                step,
                config.context,
                config.facts,
                config.relative,
                stats,
            )
            photos.append(np.asarray(feature[photo_index(step)], dtype=np.float32))
            rows.append(row)
            masks.append(mask)
            ages.append(int(data.ages[index][step]))
        predicted = []
        age_tensor = torch.tensor(ages, dtype=torch.long)
        for start in range(0, len(steps), BATCH):
            stop = start + BATCH
            scores = _age_scores(model(
                torch.from_numpy(np.stack(photos[start:stop])).to(DEVICE),
                torch.from_numpy(np.stack(rows[start:stop])).to(DEVICE),
                torch.from_numpy(np.stack(masks[start:stop])).to(DEVICE),
            ))
            predicted.append(scores.argmax(1).cpu())
        guess = torch.cat(predicted)
        error = (guess - age_tensor).abs().numpy()
        errors.append(error)
        hits.append((guess == age_tensor).numpy())
        ties = _tie_flags(data.states[index], steps, data.ages[index])
        if np.any(ties):
            tie_errors.append(error[ties])
    joined = np.concatenate(errors)
    mae = float(joined.mean())
    result = {
        "count": int(joined.size),
        "mae_steps": mae,
        "mae_ms": 12.5 * mae,
        "accuracy": float(np.concatenate(hits).mean()),
        "tie_count": int(sum(len(part) for part in tie_errors)),
        "tie_mae_steps": None
        if not tie_errors
        else float(np.concatenate(tie_errors).mean()),
    }
    if result["tie_mae_steps"] is not None:
        result["tie_mae_ms"] = 12.5 * result["tie_mae_steps"]
    return result


def _save_checkpoint(path: Path, config: EncoderConfig, model, stats: GroupStats, epoch: int, mae: float):
    payload = {
        "name": config.name,
        "config": config.as_dict(),
        "model": model.state_dict(),
        "stats": stats.as_dict(),
        "epoch": epoch,
        "mae_steps": mae,
    }
    save_atomic(path, lambda handle: torch.save(payload, handle))


def train_config(
    config: EncoderConfig | StackConfig,
    dataset: Path,
    out: Path,
    cache: Path,
    seed: int = MODEL_SEED,
    max_steps: int | None = None,
) -> dict:
    """Train one config. Development MAE chooses the checkpoint.

    ``max_steps`` runs that many optimizer steps, saves a checkpoint, and
    leaves ``metrics.json`` unwritten so a later full run is not skipped.
    """
    out.mkdir(parents=True, exist_ok=True)
    finished = out / "metrics.json"
    if max_steps is None and finished.exists():
        stored = json.loads(finished.read_text())
        if stored.get("epochs_completed", 0) >= config.epochs and stored.get("name") == config.name:
            print(f"reuse {config.name} mae {stored['mae_steps']:.3f}", flush=True)
            return stored
    cache_features(dataset, "train", cache)
    if max_steps is None:
        cache_features(dataset, "dev", cache)
    training = load_split(dataset, "train", cache)
    development = None if max_steps is not None else load_split(dataset, "dev", cache)
    stats = fit_training_stats(training)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = _build_model(config).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    if max_steps is not None:
        if max_steps < 1:
            raise ValueError(f"max_steps must be positive, got {max_steps}")
        model.train()
        losses = []
        for _ in range(max_steps):
            features, rows, mask, age, xyz = sample_batch(training, stats, config, rng)
            loss = _loss(model, features, rows, mask, age, xyz)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        mean_loss = float(np.mean(losses))
        _save_checkpoint(out / "model.pt", config, model, stats, 0, mean_loss)
        loaded, loaded_config, _ = load_checkpoint(out / "model.pt")
        if loaded_config.name != config.name:
            raise RuntimeError(f"reloaded {loaded_config.name}, expected {config.name}")
        if not isinstance(loaded, nn.Module):
            raise RuntimeError("reloaded checkpoint is not a module")
        print(f"{config.name} smoke loss {mean_loss:.3f}", flush=True)
        return {"name": config.name, "loss": mean_loss, "seed": seed, "steps": max_steps}
    best = float("inf")
    best_epoch = 0
    history = []
    for epoch in range(1, config.epochs + 1):
        model.train()
        losses = []
        for _ in range(BATCHES_PER_EPOCH):
            features, rows, mask, age, xyz = sample_batch(training, stats, config, rng)
            loss = _loss(model, features, rows, mask, age, xyz)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics = evaluate(model, development, stats, config)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **metrics})
        if metrics["mae_steps"] < best:
            best = metrics["mae_steps"]
            best_epoch = epoch
            _save_checkpoint(out / "model.pt", config, model, stats, epoch, best)
        print(
            f"{config.name} epoch {epoch} loss {np.mean(losses):.3f} "
            f"dev MAE {metrics['mae_steps']:.3f}",
            flush=True,
        )
    save_json(out / "training.json", history)
    chosen = min(history, key=lambda row: row["mae_steps"])
    report = {
        "name": config.name,
        "seed": seed,
        "epochs_completed": config.epochs,
        "best_epoch": best_epoch,
        **{key: chosen[key] for key in chosen if key not in ("epoch", "loss")},
        "config": config.as_dict(),
    }
    save_json(finished, report)
    save_json(out / "config.json", config.as_dict())
    return report


@torch.inference_mode()
def signed_age_error(model: LiveDelayModel, data: SplitData, stats: GroupStats, config: EncoderConfig) -> dict:
    """Predicted age minus true age. Negative means the guess is too young."""
    model.eval()
    signed = []
    for index, steps in enumerate(data.valid):
        if len(steps) == 0:
            continue
        feature = np.load(data.features[index])
        raw_state, raw_motion, raw_command = episode_groups(data.states[index], data.actions[index])
        std_state, std_motion, std_command = standardize(raw_state, raw_motion, raw_command, stats)
        photos, rows, masks, ages = [], [], [], []
        for step in steps:
            step = int(step)
            row, mask = assemble_tail(
                raw_state, std_state, std_motion, std_command, step,
                config.context, config.facts, config.relative, stats,
            )
            photos.append(np.asarray(feature[photo_index(step)], dtype=np.float32))
            rows.append(row)
            masks.append(mask)
            ages.append(int(data.ages[index][step]))
        guessed = []
        truth = torch.tensor(ages, dtype=torch.long)
        for start in range(0, len(steps), BATCH):
            stop = start + BATCH
            scores = _age_scores(model(
                torch.from_numpy(np.stack(photos[start:stop])).to(DEVICE),
                torch.from_numpy(np.stack(rows[start:stop])).to(DEVICE),
                torch.from_numpy(np.stack(masks[start:stop])).to(DEVICE),
            ))
            guessed.append(scores.argmax(1).cpu())
        error = torch.cat(guessed) - truth
        signed.append(error.numpy())
    joined = np.concatenate(signed).astype(np.float64)
    too_young = joined <= -4  # 50 ms, four simulator steps
    return {
        "count": int(joined.size),
        "signed_steps": float(joined.mean()),
        "signed_ms": float(joined.mean() * 12.5),
        "mae_steps": float(np.abs(joined).mean()),
        "too_young_50ms": int(too_young.sum()),
        "too_young_50ms_rate": float(too_young.mean()),
    }


def _config_from_checkpoint(raw: dict) -> EncoderConfig | StackConfig:
    if "matcher" in raw:
        return StackConfig.from_dict(raw)
    return EncoderConfig(
        name=raw["name"],
        facts=tuple(raw["facts"]),
        direction=raw["direction"],
        context=raw["context"],
        mixer=raw["mixer"],
        relative=raw["relative"],
        epochs=raw["epochs"],
    )


def load_checkpoint(path: Path) -> tuple[nn.Module, EncoderConfig | StackConfig, GroupStats]:
    saved = torch.load(path, map_location=DEVICE, weights_only=False)
    config = _config_from_checkpoint(saved["config"])
    model = _build_model(config).to(DEVICE).eval()
    model.load_state_dict(saved["model"])
    return model, config, GroupStats.from_dict(saved["stats"])


def load_trained(path: Path) -> tuple[LiveDelayModel, EncoderConfig, GroupStats]:
    model, config, stats = load_checkpoint(path)
    if not isinstance(model, LiveDelayModel) or not isinstance(config, EncoderConfig):
        raise ValueError(f"{path} is a stack checkpoint; load it with load_checkpoint")
    return model, config, stats


def evaluate_split(run: Path, dataset: Path, cache: Path, split: str) -> dict:
    model, config, stats = load_checkpoint(run / "model.pt")
    if split == "test":
        cache_features(dataset, split, cache, allow_test=True)
    data = load_split(dataset, split, cache)
    report = evaluate(model, data, stats, config)
    report["name"] = config.name
    report["split"] = split
    save_json(run / f"{split}.json", report)
    return report


def lowest_mae(runs: list[tuple[EncoderConfig, dict]]) -> EncoderConfig:
    """Prefer the earlier config when development MAE ties."""
    if not runs:
        raise ValueError("no runs to compare")
    index = min(range(len(runs)), key=lambda item: (runs[item][1]["mae_steps"], item))
    return runs[index][0]


def run_sweep(dataset: Path, out: Path, cache: Path) -> dict:
    """Compare one axis at a time, then train the winner for 30 epochs."""
    def run(config: EncoderConfig) -> tuple[EncoderConfig, dict]:
        report = train_config(config, dataset, out / config.name, cache)
        print(
            f"selected-stage {config.name} mae {report['mae_steps']:.3f} "
            f"tie {report['tie_mae_steps']}",
            flush=True,
        )
        return config, report

    fact_runs = [run(config) for config in fact_configs()]
    best = lowest_mae(fact_runs)
    causal = run(with_name(best, "dir-causal", direction="causal", epochs=10))
    best = lowest_mae([(best, fact_report(fact_runs, best)), causal])
    context_runs = [(best, lookup_report(out, best))]
    for context in (0, 8, 24):
        if context == best.context:
            continue
        context_runs.append(run(with_name(best, f"ctx-{context}", context=context, epochs=10)))
    best = lowest_mae(context_runs)
    mixer_runs = [(best, lookup_report(out, best))]
    for mixer in ("pointwise", "conv", "gru"):
        if mixer == best.mixer:
            continue
        mixer_runs.append(run(with_name(best, f"mix-{mixer}", mixer=mixer, epochs=10)))
    best = lowest_mae(mixer_runs)
    relative = run(with_name(best, "rel-pose", relative=True, epochs=10))
    best = lowest_mae([(best, lookup_report(out, best)), relative])
    winner = with_name(best, "winner", epochs=30)
    winner_report = train_config(winner, dataset, out / winner.name, cache)
    test_report = evaluate_split(out / winner.name, dataset, cache, "test")
    summary = {
        "winner": winner.as_dict(),
        "development": winner_report,
        "test": test_report,
    }
    save_json(out / "sweep.json", summary)
    return summary


def fact_report(runs: list[tuple[EncoderConfig, dict]], config: EncoderConfig) -> dict:
    for candidate, report in runs:
        if candidate.name == config.name:
            return report
    raise KeyError(config.name)


def lookup_report(out: Path, config: EncoderConfig) -> dict:
    return json.loads((out / config.name / "metrics.json").read_text())
