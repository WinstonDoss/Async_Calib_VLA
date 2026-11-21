"""Check constant-delay oracle success with the original faucet-transfer evaluator."""

import os
import sys
from pathlib import Path

from delay_estimators import ROOT, Controller
from faucet_switch import DELAYS, OUT, TASK, TEST

from lerobot_metaworld_baseline.runner import build_runtime_environment
from lerobot_metaworld_delay.estimator_data import REVISION, WEIGHTS, digest, save_json


def main(worker):
    os.environ.update(
        build_runtime_environment(
            ROOT / ".worktrees/metaworld-single-camera", offline=True
        )
    )
    import torch

    torch.set_num_threads(2)
    checkpoint = (
        Path(os.environ["HF_HOME"])
        / "hub/models--lerobot--smolvla_metaworld/snapshots"
        / REVISION
    )
    policy = Controller(checkpoint, TASK)
    try:
        for s in list(TEST)[worker::3]:
            for d in DELAYS:
                row, _ = policy.episode(s, d, "oracle")
                save_json(OUT / "original_oracle" / f"{s}-{d}.json", row)
    finally:
        policy.env.close()
        assert digest(policy.weights) == WEIGHTS


if __name__ == "__main__":
    main(int(sys.argv[1]))
