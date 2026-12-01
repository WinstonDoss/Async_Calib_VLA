"""Parameter counts and batch-one matcher latency on seed 1729 checkpoints (all-task arm).

Run from v2-matcher-ablation:
    PYTHONPATH=../../../src python diagnostics.py ../v2-multitask scores
"""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

sys.argv.append("0")  # run_matchers reads a seed position it does not use here
from run_matchers import NAMES, ObservedData, build, protocol  # noqa: E402


@torch.inference_mode()
def main():
    output = Path(sys.argv[2]).resolve()
    os.chdir(protocol)
    torch.set_num_threads(3)
    data = ObservedData("test", json.loads(Path("manifest.json").read_text()))
    ep, t = data.query_ep[:1], data.query_t[:1]
    models = {}
    for name in NAMES:
        ck = torch.load(output / name / "all-1729.pt", weights_only=True)
        model = build(name).cuda().eval()
        model.load_state_dict(ck["model"])
        x, h, mask, *_ = data.batch(ep, t, ck["mean"], ck["std"])
        models[name] = (model, (x, h, mask))
    times = {name: [] for name in models}
    rng = np.random.default_rng(1729)
    for rep in range(220):
        for name in rng.permutation(list(models)):
            model, inputs = models[name]
            torch.cuda.synchronize()
            start = perf_counter()
            model(*inputs)
            torch.cuda.synchronize()
            if rep >= 20:
                times[name].append(1000 * (perf_counter() - start))
    results = {}
    for name, values in times.items():
        model = models[name][0]
        median, p95 = np.percentile(values, [50, 95])
        results[name] = {"median_ms": float(median), "p95_ms": float(p95),
                         "parameters": sum(p.numel() for p in model.parameters()),
                         # Everything except the shared trunk: state/conv history, visual projection, XYZ head.
                         "matcher_head_parameters": sum(
                             p.numel() for n, p in model.named_parameters()
                             if not n.startswith(("state.", "convs.", "visual.", "xyz.")))}
    text = json.dumps(results, indent=2)
    (Path(__file__).resolve().parent / "diagnostics.json").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
