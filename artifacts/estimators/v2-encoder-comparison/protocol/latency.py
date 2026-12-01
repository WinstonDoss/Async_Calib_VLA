"""Time batch-one encoder and matcher on identical resident v2 inputs on an idle GPU."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from cache import BUTTON, read_episode
from lerobot_metaworld_delay.estimator_models import DelayMatcher
from lerobot_metaworld_delay.estimator_training import visual_encoder
from v2_siglip import V2SigLIP

torch.set_num_threads(2)
old = Path("../../../Async_Calib_VLA/artifacts/estimators/v2-multitask")
items = json.loads(Path("manifest.json").read_text())
item = next(x for x in items if x["path"] == f"test/{BUTTON}/pos16_k16_b100.npz")
_, frames, data = read_episode(item)
encoder_names = ("resnet18", "siglip-mw")
models = {}
for name, width in zip(encoder_names, (8192, 12288)):
    folder = old if name == "resnet18" else Path(".")
    ck = torch.load(folder / "scores/all-1729.pt", map_location="cuda", weights_only=True)
    model = DelayMatcher(feature_size=width).eval().cuda()
    model.load_state_dict(ck["model"])
    encoder = (visual_encoder() if name == "resnet18" else V2SigLIP().cuda()).eval()
    models[name] = encoder, model, ck

times = {name: [] for name in encoder_names}
with torch.inference_mode():
    for i in range(140):
        t = i % len(data["age"])
        rgb = torch.from_numpy(frames[int(data["ix"][t])])[None]
        hist = torch.zeros(1, 128, 12, device="cuda")
        rows = torch.from_numpy(data["rows"][max(0, t-127):t+1]).cuda()
        mask = (torch.arange(35, device="cuda") <= t)[None]
        for name in encoder_names[::1 if i % 2 == 0 else -1]:
            encoder, model, ck = models[name]
            hist[0, -len(rows):] = (rows - ck["mean"]) / ck["std"]
            torch.cuda.synchronize()
            start = time.perf_counter()
            features = encoder(rgb.cuda() if name == "resnet18" else rgb).half().float()
            model(features, hist, mask)[0].argmax(1).item()
            elapsed = 1000 * (time.perf_counter() - start)
            if i >= 20:
                times[name].append(elapsed)
out = {name: {"count": len(ms), "median_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95))} for name, ms in times.items()}
Path("latency.json").write_text(json.dumps(out, indent=2))
