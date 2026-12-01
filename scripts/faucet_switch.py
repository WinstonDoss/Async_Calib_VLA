"""Validation-selected fixed offset and paired hidden-delay interventions on faucet-open.

With DELAY_ENCODER=siglip-mw, results go to results/faucet_switch/siglip-mw and
use the same seeds and switch times as the ResNet-18 run, so the matcher arms
are paired. The fixed and oracle arms do not use the encoder: the ResNet run's
validation/ and selection.json can be copied in to skip the validation stage.
"""

import argparse
import fcntl
import json
import os
import random
from pathlib import Path

from delay_estimators import ROOT, Controller
from faucet_transfer import ENCODER, HASHES, SOURCE, TASK

from lerobot_metaworld_baseline.runner import build_runtime_environment
from lerobot_metaworld_delay.estimator_data import (
    REVISION,
    WEIGHTS,
    K,
    checkpoint_path,
    digest,
    save_json,
)
from lerobot_metaworld_delay.protocol import seed_preflight

BASE = ROOT / "results/faucet_switch"
OUT = BASE if ENCODER == "resnet18" else BASE / ENCODER
MATCHER = checkpoint_path(SOURCE, "matcher", ENCODER)
VALID = range(12000, 12008)
TEST = range(12100, 12130)
GRID = (0, 8, 16, 20, 24, 28, 32, 34)
DELAYS = (16, 32)
ARMS = ("fixed", "matcher", "oracle")
RNG = random.Random(20261119)
SWITCHES = {str(s): RNG.randint(32, 55) for s in TEST}
SPEC = {
    "task": TASK,
    "revision": REVISION,
    "matcher_hash": HASHES["matcher"],
    **({} if ENCODER == "resnet18" else {"encoder": ENCODER, "paired_with": "results/faucet_switch"}),
    "cadence": K,
    "seeds": [*VALID, *TEST],
    "validation_seeds": list(VALID),
    "test_seeds": list(TEST),
    "candidates": list(GRID),
    "delays": list(DELAYS),
    "switch_at": SWITCHES,
    "selection": "Maximize pooled success at both fixed delays, then worst-delay success, then proximity to 24 steps, then smaller offset.",
    "scheduling": "One age change per episode in each direction. Uniform step 32..55; same switch time in both directions and all arms for each seed. Raw buffer may repeat or skip source frames.",
    "tracking": "From physical switch until first subsequent policy query within +/-4 steps of new age. Also report first-query accuracy, change from last pre-switch estimate, beforehand accuracy, early termination and never-hit counts.",
    "probe": "Common oracle prefix. Evaluate three raw 4D commands on identical received pixels, state/action history and diffusion noise. Only first executed action differs in probe arms; rest of that chunk and subsequent queries use oracle. Compare all 3 pairs. Near-identical threshold max absolute component difference <=0.05 after clipping commands to [-1,1].",
    "near_oracle": "Descriptive success counts and paired discordances; no equivalence margin assumed.",
}


def read(path):
    return json.loads(path.read_text())


def prepare():
    prior = seed_preflight(
        [
            ROOT / "results",
            ROOT / "artifacts",
            ROOT / ".worktrees/metaworld-single-camera/artifacts",
        ],
        [*VALID, *TEST],
        # BASE contains OUT; a non-ResNet run deliberately reuses BASE's seeds.
        exclude=BASE,
    )
    prior.pop("protocols_checked")
    if (OUT / "protocol.json").exists() and read(OUT / "protocol.json") != SPEC:
        raise ValueError("different protocol")
    save_json(OUT / "seed-audit.json", prior)
    save_json(OUT / "protocol.json", SPEC)


def validation(ctl, worker):
    for seed in list(VALID)[worker::3]:
        for d in DELAYS:
            for offset in GRID:
                path = OUT / "validation" / f"{seed}-{d}-{offset}.json"
                if path.exists():
                    continue

                def estimate(_img, states, actions, offset=offset):
                    return min(len(actions), offset), {}

                row, _ = ctl.episode(seed, d, "fixed", estimate)
                row.update(offset=offset, task=TASK)
                save_json(path, row)
                print("validation", seed, d, offset, row["success"], flush=True)


def select():
    counts = {}
    for off in GRID:
        counts[off] = [
            sum(
                read(OUT / "validation" / f"{s}-{d}-{off}.json")["success"]
                for s in VALID
            )
            for d in DELAYS
        ]
    winner = max(GRID, key=lambda o: (sum(counts[o]), min(counts[o]), -abs(o - 24), -o))
    result = {
        "offset": winner,
        "success_counts_200_400": counts,
        "validation_episodes": len(VALID) * len(GRID) * 2,
    }
    save_json(OUT / "selection.json", result)
    print(result)


def run(stage, worker):
    os.environ.update(
        build_runtime_environment(
            ROOT / ".worktrees/metaworld-single-camera", offline=True
        )
    )
    import torch

    torch.set_num_threads(2)
    assert read(OUT / "protocol.json") == SPEC
    assert digest(MATCHER) == HASHES["matcher"]
    checkpoint = (
        Path(os.environ["HF_HOME"])
        / "hub/models--lerobot--smolvla_metaworld/snapshots"
        / REVISION
    )
    ctl = Controller(checkpoint, TASK)
    try:
        if stage == "validate":
            validation(ctl, worker)
        else:
            from faucet_switch_rollout import test_worker

            test_worker(ctl, worker)
    finally:
        ctl.env.close()
        assert (
            digest(ctl.weights) == WEIGHTS
            and digest(MATCHER) == HASHES["matcher"]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "validate", "select", "test"))
    parser.add_argument("--worker", type=int, choices=range(3), default=0)
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "select":
        select()
    else:
        locks = ROOT / "artifacts/estimators/faucet-switch"
        locks.mkdir(exist_ok=True, parents=True)
        with (locks / f"{args.stage}-{args.worker}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.stage, args.worker)
