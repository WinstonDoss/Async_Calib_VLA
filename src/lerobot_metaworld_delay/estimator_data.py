"""Causal records for the 16-action Meta-World delay estimator."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

TASK = "button-press-topdown-v3"
REVISION = "cd6778d2cfa724c1bf5fc637490548e54d81dc4c"
WEIGHTS = "6d3ce9f40627a247fa1c289517ec67da495810a58305c9bb1ec8588dfda0a736"
K, MAX_DELAY, HISTORY = 16, 34, 128
SPLITS = {
    "train": range(10000, 10120),
    "validation": range(10120, 10140),
    "test": range(10140, 10160),
}
PROTOCOL = {
    "task": TASK,
    "revision": REVISION,
    "weights": WEIGHTS,
    "cadence": K,
    "camera": "corner2",
    "resize": "PIL bilinear 128x128 RGB uint8",
    "schema": 1,
}


def resize(image):
    return np.array(
        Image.fromarray(image).resize((128, 128), Image.Resampling.BILINEAR)
    )


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_atomic(path, emit):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        try:
            emit(f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def save_json(path, obj):
    save_atomic(
        path, lambda f: f.write(json.dumps(obj, indent=2, allow_nan=False).encode())
    )


def records(states, actions):
    """At s, append the delta into s and the action applied at s-1."""
    if len(states) != len(actions) + 1:
        raise ValueError("expected N actions and N+1 observations")
    previous = np.vstack([np.zeros((1, 4), np.float32), actions])
    delta = np.diff(states, axis=0, prepend=states[:1])
    return np.concatenate([states, delta, previous], axis=1).astype(np.float32)


def window(rows, t):
    start = max(0, t + 1 - HISTORY)
    history = np.zeros((HISTORY, 12), np.float32)
    history[-(t + 1 - start) :] = rows[start : t + 1]
    return history, np.arange(MAX_DELAY + 1) <= t
