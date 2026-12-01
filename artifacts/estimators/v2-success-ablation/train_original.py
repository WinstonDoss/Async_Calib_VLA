"""Train and test the original causal-CNN matcher on the held-out-families arm.

Run from v2-success-ablation:
    PYTHONPATH=../../../src python train_original.py ../v2-multitask ../v2-matcher-ablation/scores <seed>...
The closed-loop study needs it so that every estimator on door and window tasks is unseen-task.
"""
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v2-matcher-ablation"))
import run_matchers as rm  # noqa: E402  (patches v2.allowed for the "heldout" arm)
from run_matchers import ObservedData, v2  # noqa: E402
from lerobot_metaworld_delay.estimator_models import DelayMatcher  # noqa: E402


class Original(DelayMatcher):
    """Archived v2 matcher; ignores the validity flags that ObservedData adds."""

    def forward(self, features, packed, mask):
        return super().forward(features, packed[0], mask)


def main():
    output = Path(sys.argv[2]).resolve() / "O-original"
    seeds = [int(s) for s in sys.argv[3:]]
    os.chdir(rm.protocol)
    torch.set_num_threads(3)
    items = json.loads(Path("manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    v2.OUT = output
    v2.DelayMatcher = Original
    train = ObservedData("train", items)
    dev = ObservedData("dev", items)
    for seed in seeds:
        if not (output / f"heldout-{seed}.json").exists():
            v2.train(train, dev, "heldout", seed)
        rm.check_heldout(train, dev, "heldout", seed)
    del train, dev
    test = ObservedData("test", items)
    for seed in seeds:
        v2.evaluate(test, "heldout", seed)


if __name__ == "__main__":
    main()
