"""Zero-shot transfer protocol. Run workers 0, 1 and 2 against disjoint seeds.

Set DELAY_ENCODER=siglip-mw to evaluate the SigLIP estimators trained in
artifacts/estimators/v2-raw; results go to results/faucet_transfer-siglip-mw.
"""

import argparse
import fcntl
import json
import os
from pathlib import Path

from delay_estimators import ROOT, Controller

from lerobot_metaworld_baseline.runner import build_runtime_environment
from lerobot_metaworld_delay.estimator_data import (
    ENCODERS,
    PROTOCOL,
    REVISION,
    WEIGHTS,
    K,
    checkpoint_path,
    digest,
    encoder_suffix,
    save_json,
)

TASK = "faucet-open-v3"
SEEDS = range(11000, 11030)
DELAYS = (16, 32)
ENCODER = os.environ.get("DELAY_ENCODER", "resnet18")
if ENCODER not in ENCODERS:
    raise ValueError(f"DELAY_ENCODER must be one of {list(ENCODERS)}, got {ENCODER!r}")
if ENCODER == "resnet18":
    SOURCE = ROOT / "artifacts/estimators/v1"
    OUTPUT = ROOT / "results/faucet_transfer"
    HASHES = {
        "matcher": "12e358c6ca3b7aa371e1dc6cc96f78da8466c1515aec03dd1712f0444f462b2b",
        "position": "b751c47544f426fe6c04a37a299dd7cadbeab7a772e653a53cb933466d3d0f01",
    }
else:
    # No published checkpoints yet: pin whatever was trained, and refuse to
    # resume if the checkpoints change.
    SOURCE = ROOT / "artifacts/estimators/v2-raw"
    OUTPUT = ROOT / f"results/faucet_transfer{encoder_suffix(ENCODER)}"
    HASHES = {
        name: digest(checkpoint_path(SOURCE, name, ENCODER))
        if checkpoint_path(SOURCE, name, ENCODER).exists()
        else None
        for name in ("matcher", "position")
    }


def checkpoint_hashes():
    return {
        name: digest(checkpoint_path(SOURCE, name, ENCODER)) for name in HASHES
    }


SPEC = {
    **PROTOCOL,
    **({} if ENCODER == "resnet18" else {"encoder": ENCODER}),
    "task": TASK,
    "trained_on": PROTOCOL["task"],
    "seeds": list(SEEDS),
    "delays": list(DELAYS),
    "estimator_sha256": HASHES,
    "replay_after_step": 34,
    "replay": "causal delayed views of each synchronized trajectory at policy query times",
}


def replay(estimators, trajectory):
    images, states, actions = trajectory
    queries = []
    for step in range(0, len(actions), K):
        for delay in DELAYS:
            age = min(step, delay)
            shifts = {
                name: estimate(images[step - age], states[: step + 1], actions[:step])[
                    0
                ]
                for name, estimate in estimators.items()
            }
            queries.append({"step": step, "delay": delay, "age": age, **shifts})
    return queries


def run(worker):
    os.environ.update(
        build_runtime_environment(
            ROOT / ".worktrees/metaworld-single-camera", offline=True
        )
    )
    import torch

    from lerobot_metaworld_delay.estimator_training import (
        OnlineEstimator,
        load_model,
        visual_encoder,
    )

    torch.set_num_threads(2)
    assert checkpoint_hashes() == HASHES
    checkpoint = (
        Path(os.environ["HF_HOME"])
        / "hub/models--lerobot--smolvla_metaworld/snapshots"
        / REVISION
    )
    # The sync replay feeds recorded frames to the estimators: SigLIP needs raw ones.
    controller = Controller(checkpoint, TASK, raw_frames=ENCODERS[ENCODER]["raw_frames"])
    try:
        assert controller.env.task == TASK
        encoder = visual_encoder(ENCODER)
        models = {
            name: OnlineEstimator(encoder, *load_model(SOURCE, name, ENCODER))
            for name in HASHES
        }
        cells = [("sync", 0)] + [
            (name, delay)
            for delay in DELAYS
            for name in ("naive", "position", "matcher", "oracle")
        ]
        for seed in list(SEEDS)[worker::3]:
            for name, delay in cells:
                path = OUTPUT / "episodes" / f"{seed}-{name}-{delay}.json"
                if path.exists():
                    row = json.loads(path.read_text())
                    if (
                        row["seed"],
                        row["condition"],
                        row["delay"],
                        row["task"],
                        row["estimator_sha256"],
                    ) != (seed, name, delay, TASK, HASHES):
                        raise ValueError(f"incompatible saved episode: {path}")
                    continue
                row, trajectory = controller.episode(
                    seed, delay, name, models.get(name), collect=name == "sync"
                )
                if name == "sync":
                    row["replay"] = replay(models, trajectory)
                row.update(
                    task=TASK,
                    instruction=controller.env.task_description,
                    estimator_sha256=HASHES,
                )
                save_json(path, row)
                print(seed, name, delay, row["success"], row["steps"], flush=True)
    finally:
        controller.env.close()
        assert digest(controller.weights) == WEIGHTS
        assert checkpoint_hashes() == HASHES


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int, choices=range(3), required=True)
    worker = parser.parse_args().worker
    locks = ROOT / "artifacts/estimators/faucet-transfer"
    locks.mkdir(exist_ok=True, parents=True)
    with (locks / f"{worker}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        save_json(OUTPUT / "protocol.json", SPEC)
        run(worker)
