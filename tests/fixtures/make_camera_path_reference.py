"""Snapshot the camera path's outputs before it was refactored.

Run once at commit 960e151 (dev, before the camera-path refactor) to write
``camera_path_reference.npz``. ``tests/test_camera_path.py`` checks the
refactored code against it, so do not regenerate it with newer code unless the
camera path is meant to change.

    PYTHONPATH=src python tests/fixtures/make_camera_path_reference.py
"""

from pathlib import Path

import numpy as np
import torch

from lerobot_metaworld_delay.estimator_data import HISTORY, MAX_DELAY, resize
from lerobot_metaworld_delay.estimator_models import (
    DelayMatcher,
    PositionMatcher,
    VisualFeatures,
)


ROOT =Path(__file__).resolve().parents[2]
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
CHECKPOINTS = ROOT / "checkpoints/delay-estimators"
OUT = Path(__file__).with_name("camera_path_reference.npz")


def frames():
    """Two deterministic 480x480 camera-sized frames: noise and a smooth scene."""
    rng = np.random.default_rng(20261128)
    noise = rng.integers(0, 256, (480, 480, 3), dtype=np.uint8)
    y, x = np.mgrid[0:480, 0:480] / 479.0
    smooth = np.stack([x, y, 0.5 * (x + y)], -1)
    smooth[180:300, 200:280] = (0.8, 0.1, 0.1)  # a red block, like the handle
    return np.stack([noise, (255 * smooth).round().astype(np.uint8)])


def main():
    torch.manual_seed(0)
    raw = frames()
    resized = np.stack([resize(frame) for frame in raw])
    encoder = VisualFeatures(WEIGHTS)
    with torch.no_grad():
        features = encoder(torch.from_numpy(resized))
    # Match the dataset cache and OnlineEstimator, which round through fp16.
    cached = features.half().float()
    history = torch.from_numpy(
        np.random.default_rng(7).standard_normal((2, HISTORY, 12)).astype(np.float32)
    )
    mask = torch.ones(2, MAX_DELAY + 1, dtype=torch.bool)
    mask[1, 21:] = False  # second query is early in its episode
    outputs = {}
    for name, factory in (("matcher", DelayMatcher), ("position", PositionMatcher)):
        checkpoint = torch.load(
            CHECKPOINTS / f"{name}.pt", map_location="cpu", weights_only=True
        )
        model = factory().eval()
        model.load_state_dict(checkpoint["model"])
        with torch.no_grad():
            scores, xyz = model(cached, history, mask)
        outputs[f"{name}_scores"] = scores.numpy()
        outputs[f"{name}_xyz"] = xyz.numpy()
    np.savez_compressed(
        OUT,
        resized=resized,
        features=features.numpy(),
        history=history.numpy(),
        mask=mask.numpy(),
        **outputs,
    )
    print(OUT, {k: v.shape for k, v in np.load(OUT).items()})


if __name__ == "__main__":
    main()
