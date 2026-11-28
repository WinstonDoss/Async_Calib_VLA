# Camera path of the delay matcher

The camera path turns one received camera frame into a 128-number description of the scene, the picture vector `v`. The matcher compares `v` with the robot's recent motion to estimate how old the frame is. The frame's capture time is never an input: the estimator sees only pixels.

All of it lives in [`src/lerobot_metaworld_delay/estimator_models.py`](../src/lerobot_metaworld_delay/estimator_models.py). The trained weights are the projection and XYZ head in [`checkpoints/delay-estimators/matcher.pt`](../checkpoints/delay-estimators/).

## The path in five steps

1. **Receive.** `receive_frames` resizes the raw frame (480 × 480 from the live `corner2` camera) to 128 × 128 with the same PIL bilinear resize the dataset used.
2. **Normalise.** `VisualFeatures.preprocess` puts colour channels first, scales pixels to 0–1 and applies the ImageNet mean and standard deviation.
3. **Extract.** `VisualFeatures.spatial` runs a frozen ImageNet ResNet-18, without its average pool and classifier, and keeps the 4 × 4 grid of 512 features.
4. **Flatten and round.** The grid is flattened channel by channel to 8,192 numbers, then rounded to half precision. That is exactly what the dataset cache stores, so training and live control see the same values.
5. **Project.** `CameraProjection`, the matcher's only trained camera layer, maps the 8,192 numbers to `v` with a linear layer, LayerNorm and ReLU. The same `v` is compared with all 35 candidate ages. During training a small head also predicts the gripper's XYZ from `v`.

## How the pieces connect

Rounded boxes are tensors; square boxes are code. Training enters at the 128 × 128 frames and reads the cached, rounded features. Live control and `CameraPath` start from the raw frame and run the same steps.

```mermaid
flowchart TD
    online["OnlineEstimator · CHANGED<br/>live control, every 16 steps"]
    dataset["Dataset<br/>frames stored at 128 × 128"]
    frame(["Raw camera frame(s)<br/>H × W × 3 uint8"])

    subgraph frozen["No learned weights · ResNet-18 frozen"]
        rf["receive_frames(frames) · NEW<br/>PIL bilinear resize to 128 × 128"]
        img(["N × 128 × 128 × 3 uint8"])
        pre["VisualFeatures.preprocess(rgb) · NEW<br/>channels first · ÷ 255 · ImageNet mean and std"]
        norm(["N × 3 × 128 × 128 float32"])
        sp["VisualFeatures.spatial(rgb) · NEW<br/>ResNet-18 without avgpool and fc"]
        grid(["N × 512 × 4 × 4"])
        fw["VisualFeatures.forward(rgb) · CHANGED<br/>spatial(rgb).flatten(1)"]
        flat(["N × 8,192 float32"])
        half[".half().float()<br/>round to fp16, as the cache stores it"]
        feats(["N × 8,192 · fp16 values"])
    end

    subgraph trained["Trained"]
        proj["CameraProjection = DelayMatcher.visual · NEW<br/>Linear 8,192 → 128 · LayerNorm · ReLU"]
        v(["Picture vector v<br/>N × 128 · every value ≥ 0"])
        xyzh["DelayMatcher.xyz<br/>Linear 128 → 3"]
        xyz(["Predicted gripper XYZ<br/>N × 3 · standardised"])
    end

    cache[("Feature cache on disk<br/>res18-v1-SHA.npy")]
    fusion["Pairwise fusion · unchanged<br/>v, h, v ⊙ h, abs(v − h) per age"]
    loss["Training loss only<br/>0.1 × Smooth L1 vs gripper XYZ at capture"]
    metres["CameraPath only<br/>xyz_m = xyz · std + mean, in metres"]

    online -- "live frame" --> frame
    frame --> rf --> img --> pre --> norm --> sp --> grid --> fw --> flat --> half --> feats --> proj --> v --> xyzh --> xyz
    dataset -- "stored frames" --> img
    feats -- "saved once per episode" --> cache
    cache -- "every training batch" --> proj
    v -- "copied to 35 ages" --> fusion
    xyz --> loss
    xyz --> metres

    classDef trainOnly stroke-dasharray: 5 5
    class loss trainOnly
```

`CameraPath.forward(frames)` runs every step above in one call and returns a `CameraOutput` with each intermediate:

| Field | Shape | Taken from |
|---|---|---|
| `frames` | N × 128 × 128 × 3 uint8 | output of `receive_frames` |
| `spatial` | N × 512 × 4 × 4 | output of `VisualFeatures.spatial` |
| `features` | N × 8,192 | after flattening and fp16 rounding |
| `v` | N × 128 | output of `CameraProjection` |
| `xyz` | N × 3 | output of `DelayMatcher.xyz`, standardised |
| `xyz_m` | N × 3 | `xyz` in metres (only when built from a checkpoint) |

## Every module, with its input and output

| Module | Status | Input → output | What it does | Checked by |
|---|---|---|---|---|
| `receive_frames(frames)` | new | H×W×3 uint8 → N×128×128×3 uint8 | Resizes with the dataset's PIL bilinear resize. Accepts one frame or a batch. Rejects float, RGBA and greyscale input. | Matches the dataset's resize exactly; rejects bad input |
| `VisualFeatures.preprocess(rgb)` | new | N×128×128×3 uint8 → N×3×128×128 float | Channels first, ÷ 255, ImageNet mean and std. Split out of `forward` with the same maths. Refuses frames that were not resized. | Undoing it recovers the pixels; channel 0 is red |
| `VisualFeatures.spatial(rgb)` | new | N×128×128×3 uint8 → N×512×4×4 | Frozen ImageNet ResNet-18 without its average pool and classifier. | Changing the image's top-left changes the grid's top-left about 5× more than its bottom-right |
| `VisualFeatures.train()` | new | — | Keeps the ResNet in eval mode even when a parent module calls `.train()`, so BatchNorm never updates. | Stays in eval inside a training parent; outputs unchanged after a training step |
| `VisualFeatures.forward(rgb)` | changed | N×128×128×3 uint8 → N×8,192 | Now `spatial(rgb).flatten(1)`. Feature (c, i, j) sits at c·16 + i·4 + j. | Bit-identical to the code before the change |
| `CameraProjection` | new | N×8,192 → N×128 (`v`) | Linear, LayerNorm, ReLU. Was an unnamed layer stack inside `DelayMatcher`. Its parameters keep the names `0.*` and `1.*`. | Layer order; `v` ≥ 0 with about half its values active; same `v` for all 35 ages |
| `DelayMatcher.visual`, `DelayMatcher.xyz` | changed | `v` → N×3 | `visual` is now a `CameraProjection`; `xyz` is the same 128 → 3 head. Checkpoint parameter names are unchanged. | Committed `matcher.pt` loads and gives bit-identical scores; the XYZ loss trains only the projection and head |
| `CameraPath`, `CameraOutput` | new | raw frame(s) → `CameraOutput` | Runs every step in one call and returns each intermediate. Built from `matcher.pt` or from a matcher in memory, sharing its modules. | Every stage matches the snapshot; GPU features equal the online estimator's |
| `OnlineEstimator.__call__` ([`estimator_training.py`](../src/lerobot_metaworld_delay/estimator_training.py)) | changed | live frame → estimated age | Calls `receive_frames(image)` instead of resizing by hand. | Faucet replay matched the saved runs |
| Constants | new | — | `IMAGE_SIZE` 128, `FEATURE_SHAPE` (512, 4, 4), `FEATURE_SIZE` 8,192, `PICTURE_SIZE` 128, `IMAGENET_MEAN`, `IMAGENET_STD` | Used by the module and the tests |
| [`tests/test_camera_path.py`](../tests/test_camera_path.py), [`tests/fixtures/`](../tests/fixtures/) | new | — | 23 tests and a 112 KB snapshot of the camera path's outputs, taken before the change. | — |

## Three things the code depends on

- **Round the features to fp16 before the projection.** The dataset caches features in half precision, so the matcher was trained on rounded values. Live control and `CameraPath` round the same way. Skipping it gives a slightly different `v`.
- **Keep the parameter names.** `matcher.pt` stores the projection as `visual.0` and `visual.1` and the head as `xyz`. Renaming or reordering those layers stops the trained checkpoint from loading.
- **The ResNet never trains.** Its features are computed once per episode and cached. If its BatchNorm ever updated, new features would stop matching the cache. The `train()` override prevents that.

## Running it on a frame

```python
from lerobot_metaworld_delay.estimator_models import CameraPath

path = CameraPath.from_checkpoint("checkpoints/delay-estimators/matcher.pt", device="cuda")
out = path(frame)   # frame: H x W x 3 uint8 numpy array, or a batch
out.spatial.shape   # (1, 512, 4, 4)
out.v.shape         # (1, 128)
out.xyz_m           # predicted gripper position in metres
```

It needs the ImageNet ResNet-18 weights at `~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`; the main README shows how to download them. On a real button-press episode (seed 10000, from the training split, so a sanity check rather than a held-out score), the XYZ predicted from the image alone was off by a median of 15 mm while the gripper travelled up to 470 mm.

## How it was checked

```bash
export PYTHONPATH="$PWD/src"
~/miniconda3/envs/idl-vla-metaworld/bin/python -m pytest -q tests/test_camera_path.py tests/test_delay_estimators.py tests/test_delay_shift.py
```

- Before any change, the old code's outputs were saved on two fixed frames ([`tests/fixtures/make_camera_path_reference.py`](../tests/fixtures/make_camera_path_reference.py), run at commit `960e151`). The new code reproduces the features and both committed checkpoints' scores and XYZ bit for bit. Regenerate the snapshot only when the camera path is meant to change.
- 36 of 36 estimator tests pass (13 existing, 23 new). Tests that need the ResNet weights or a GPU are skipped when those are missing.
- Faucet replay, seed 11018 at 400 ms delay: the naive, position, matcher and oracle controllers matched their saved outcomes and step counts exactly. The no-delay run, which does not use the camera path, varied between 65 and 66 steps across repeats of the same code.
