"""Age-stratified post-startup query errors and batch-one matcher timings on seed 1729."""
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from run_ablation import DelayMatcher, ENCODERS, HistoryMatcher, MAX_DELAY, ObservedData, protocol, v2


@torch.inference_mode()
def main():
    output = Path(sys.argv[2]).resolve()
    os.chdir(protocol)
    torch.set_num_threads(3)
    data = ObservedData("test", json.loads(Path("manifest.json").read_text()))
    ep, t = data.query_ep, data.query_t
    bins = ((0, 8), (9, 16), (17, 24), (25, MAX_DELAY))
    # Perturb every later row in one episode for startup, mid-window and full-window queries.
    mean = torch.zeros(12, device="cuda")
    std = torch.ones_like(mean)
    episode = next(i for i, m in enumerate(data.meta) if m["length"] > 160)
    for query in (0, 34, 150):
        e, q = np.array([episode]), np.array([query])
        later = data.rows[data.offset[episode] + query + 1 :
                          data.offset[episode] + data.meta[episode]["length"]]
        saved = later.clone()
        before = data.batch(e, q, mean, std)
        later.fill_(12345)
        after = data.batch(e, q, mean, std)
        later.copy_(saved)
        for a, b in zip((before[0], *before[1], before[2]), (after[0], *after[1], after[2])):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        assert int(before[1][1].sum()) == min(query + 1, len(data.lags))
    results = {}
    models = {}
    for name in ("baseline", *ENCODERS):
        base = name == "baseline"
        ck = torch.load((protocol / "scores" if base else output / name) / "all-1729.pt",
                        weights_only=True)
        model = (DelayMatcher() if base else HistoryMatcher(name)).cuda().eval()
        model.load_state_dict(ck["model"])
        pred, labels = [], []
        for i in range(0, len(t), 256):
            x, h, mask, age, _ = data.batch(ep[i:i+256], t[i:i+256], ck["mean"], ck["std"])
            inputs = (x, h[0] if base else h, mask)
            pred.extend(model(*inputs)[0].argmax(1).cpu().tolist())
            labels.extend(age.cpu().tolist())
        labels = np.array(labels)
        errors = abs(np.array(pred) - labels) * v2.MS
        results[name] = {"post_query_bins": [
            {"min_age_steps": lo, "max_age_steps": hi, "queries": int(keep.sum()),
             "pooled_mae_ms": float(errors[keep].mean())}
            for lo, hi in bins if (keep := ((labels >= lo) & (labels <= hi))).any()
        ]}
        x, h, mask, *_ = data.batch(ep[:1], t[:1], ck["mean"], ck["std"])
        models[name] = (model, (x, h[0] if base else h, mask))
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
    for name, values in times.items():
        results[name]["median_ms"], results[name]["p95_ms"] = np.percentile(values, [50, 95])
        results[name]["parameters"] = sum(p.numel() for p in models[name][0].parameters())
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
