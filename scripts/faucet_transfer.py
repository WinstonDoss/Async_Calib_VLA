"""Zero-shot transfer protocol. Run workers 0, 1 and 2 against disjoint seeds."""

import argparse
import fcntl
import json
import os
from pathlib import Path

from delay_estimators import ROOT, Controller

from lerobot_metaworld_baseline.runner import build_runtime_environment
from lerobot_metaworld_delay.estimator_data import (
    PROTOCOL,
    REVISION,
    WEIGHTS,
    K,
    digest,
    save_json,
)

TASK = "faucet-open-v3"
SEEDS = range(11000, 11030)
DELAYS = (16, 32)
SOURCE = ROOT / "artifacts/estimators/v1"
OUTPUT = ROOT / "results/faucet_transfer"
HASHES = {
    "matcher": "12e358c6ca3b7aa371e1dc6cc96f78da8466c1515aec03dd1712f0444f462b2b",
    "position": "b751c47544f426fe6c04a37a299dd7cadbeab7a772e653a53cb933466d3d0f01",
}
SPEC = {
    **PROTOCOL,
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
    assert {name: digest(SOURCE / f"{name}.pt") for name in HASHES} == HASHES
    checkpoint = (
        Path(os.environ["HF_HOME"])
        / "hub/models--lerobot--smolvla_metaworld/snapshots"
        / REVISION
    )
    controller = Controller(checkpoint, TASK)
    try:
        assert controller.env.task == TASK
        encoder = visual_encoder()
        models = {
            name: OnlineEstimator(encoder, *load_model(SOURCE, name)) for name in HASHES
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
        assert {name: digest(SOURCE / f"{name}.pt") for name in HASHES} == HASHES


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
