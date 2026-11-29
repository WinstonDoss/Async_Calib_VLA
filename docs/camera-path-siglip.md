# SigLIP camera path of the delay matcher

This is a second camera path for the delay estimators. It produces the same 128-number picture vector `v` as the [ResNet-18 camera path](camera-path.md), but extracts features with SmolVLA's own frozen vision encoder in place of an ImageNet ResNet-18. The idea is that features computed with the encoder the policy uses on Meta-World may say more about the scene than an ImageNet classifier's. Training and evaluation choose an encoder with `--encoder`. The ResNet path, its checkpoints and its feature caches are unchanged.

Most of it lives in [`src/lerobot_metaworld_delay/siglip_camera.py`](../src/lerobot_metaworld_delay/siglip_camera.py). The matcher, the projection and the 35-age scoring are the same modules as before, built with `feature_size=12,288`.

No SigLIP estimator has been trained yet. Whether it beats ResNet-18 is still an open question.

## The path in five steps

1. **Receive.** `receive_frames_siglip` checks the raw frame (480 × 480 from the live `corner2` camera) and keeps it at full resolution. SigLIP needs the full frame, so this path reads datasets that store raw frames (schema 2).
2. **Preprocess.** `SigLIPFeatures.preprocess` does exactly what SmolVLA does before its vision model: divide by 255 on the CPU, resize bilinearly to 512 × 512 with left and top zero padding (a square 480 × 480 frame is only scaled up), and scale to −1…1.
3. **Encode.** `SigLIPFeatures.spatial` runs the SigLIP vision transformer with the weights from the `lerobot/smolvla_metaworld` checkpoint, in bf16 as the policy runs it. It returns the post-LayerNorm patch tokens as a 768 × 32 × 32 grid, one 768-number token per 16 × 16 pixel patch. The connector, which reshapes the tokens for the language model, is not used.
4. **Pool, flatten and round.** `SigLIPFeatures.forward` averages each 8 × 8 block of patches, giving a 768 × 4 × 4 grid, and flattens it channel by channel to 12,288 numbers. These are rounded to half precision, which is what the dataset cache stores.
5. **Project.** `CameraProjection(12,288)`, the matcher's only trained camera layer, maps the features to `v` with a linear layer, LayerNorm and ReLU, as before.

## How the pieces connect

Rounded boxes are tensors; square boxes are code.

```mermaid
flowchart TD
    online["OnlineEstimator<br/>live control, every 16 steps"]
    dataset["Schema-2 dataset<br/>raw frames, 480 × 480"]
    frame(["Raw camera frame(s)<br/>N × 480 × 480 × 3 uint8"])

    subgraph frozen["No learned weights · SigLIP frozen"]
        rf["receive_frames_siglip(frames)<br/>check only, no resize"]
        pre["SigLIPFeatures.preprocess(rgb)<br/>÷ 255 on CPU · resize_with_pad 512 · × 2 − 1"]
        norm(["N × 3 × 512 × 512 float32 in −1…1"])
        tok["SigLIPFeatures.tokens(rgb)<br/>SmolVLA's fine-tuned SigLIP, bf16"]
        toks(["N × 1,024 × 768 patch tokens"])
        sp["SigLIPFeatures.spatial(rgb)<br/>tokens → row-major grid"]
        grid(["N × 768 × 32 × 32"])
        pool["SigLIPFeatures.pool<br/>8 × 8 average pool"]
        pooled(["N × 768 × 4 × 4"])
        half["flatten · .half().float()"]
        feats(["N × 12,288 · fp16 values"])
    end

    subgraph trained["Trained"]
        proj["CameraProjection(12,288) = DelayMatcher.visual<br/>Linear 12,288 → 128 · LayerNorm · ReLU"]
        v(["Picture vector v<br/>N × 128"])
    end

    cache[("Feature cache<br/>siglip-mw-v1-6d3ce9f40627-SHA.npy")]
    fusion["Pairwise fusion · unchanged<br/>v against 35 candidate ages"]

    online -- "live frame" --> frame
    dataset -- "stored frames" --> frame
    frame --> rf --> pre --> norm --> tok --> toks --> sp --> grid --> pool --> pooled --> half --> feats --> proj --> v --> fusion
    feats -- "saved once per episode" --> cache
    cache -- "every training batch" --> proj
```

`SigLIPCameraPath.forward(frames)` runs every step in one call and returns a `SigLIPCameraOutput`:

| Field | Shape | Taken from |
|---|---|---|
| `frames` | N × H × W × 3 uint8 | output of `receive_frames_siglip` |
| `spatial` | N × 768 × 32 × 32 | output of `SigLIPFeatures.spatial` |
| `pooled` | N × 768 × 4 × 4 | output of `SigLIPFeatures.pool` |
| `features` | N × 12,288 | after flattening and fp16 rounding |
| `v` | N × 128 | output of `CameraProjection` |
| `xyz`, `xyz_m` | N × 3 | the matcher's XYZ head; in metres when built from a checkpoint |

## Compared with the ResNet-18 path

| | ResNet-18 path | SigLIP path |
|---|---|---|
| Encoder | ImageNet ResNet-18, 11M parameters | SmolVLA's SigLIP vision transformer, about 93M parameters, fine-tuned with the policy on Meta-World |
| Input the encoder sees | 128 × 128, ImageNet mean and std | 512 × 512, scaled to −1…1, the same pixels SmolVLA sees |
| Grid before pooling | 512 × 4 × 4 | 768 × 32 × 32, pooled to 768 × 4 × 4 |
| Features cached | 8,192 | 12,288 |
| Dataset | schema 1 (128 × 128) or schema 2 (raw) | schema 2 only |
| Checkpoint names | `matcher.pt`, `position.pt` | `matcher-siglip-mw.pt`, `position-siglip-mw.pt` |
| Feature cache | `res18-v1-SHA.npy` | `siglip-mw-v1-6d3ce9f40627-SHA.npy` |
| Online estimator time (A10G) | a few ms | about 11 ms, measured on synthetic frames |

## Every module, with its input and output

| Module | Input → output | What it does | Checked by |
|---|---|---|---|
| `receive_frames_siglip(frames)` | H×W×3 uint8 → N×H×W×3 uint8 | Checks the frame without resizing. Accepts one frame or a batch. Rejects float, RGBA and greyscale input. | Keeps raw pixels; rejects bad input |
| `resize_with_pad` | N×3×H×W → N×3×512×512 | SmolVLA's resize, keeping aspect ratio and padding left and top. | Equal to lerobot's `resize_with_pad` for square, non-square, smaller and same-size input |
| `SigLIPFeatures.preprocess(rgb)` | N×H×W×3 uint8 → N×3×512×512 float | ÷ 255 on the CPU, resize, × 2 − 1. Refuses frames under 256 pixels on a side, such as the 128 × 128 dataset frames. | Bit-identical to lerobot's `preprocess_observation` followed by `SmolVLAPolicy.prepare_images` |
| `load_vision_model` | checkpoint → `SmolVLMVisionTransformer` | Builds the architecture from SmolVLM2's `vision_config` and loads only the keys that start with `model.vlm_with_expert.vlm.model.vision_model.`. Checks the checkpoint's SHA-256 and loads strictly. | Weights equal the checkpoint's and differ from base SmolVLM2's |
| `SigLIPFeatures.tokens(rgb)` | → N×1,024×768 | Post-LayerNorm patch tokens in bf16. | Bit-identical to the loaded SmolVLA policy's `vision_model(...).last_hidden_state` |
| `SigLIPFeatures.spatial(rgb)` | → N×768×32×32 | Tokens as a row-major patch grid. | Changing the image's top-left changes grid cell (0, 0) more than 3× as much as cell (31, 31) |
| `SigLIPFeatures.forward(rgb)` | → N×12,288 | 8 × 8 average pool, then channel-major flatten. Feature (c, i, j) sits at c·16 + i·4 + j. | Equals block means of the grid; values fit in fp16 |
| `SigLIPFeatures.train()` | — | Stays in eval mode even when a parent module calls `.train()`. | Stays in eval inside a training parent; no parameter requires a gradient |
| `CameraProjection`, `DelayMatcher`, `PositionMatcher` | `feature_size` argument | Default 8,192, so ResNet behaviour and checkpoint parameter names are unchanged. | Same parameter names at either size; the ResNet snapshot tests still match bit for bit |
| `SigLIPCameraPath`, `SigLIPCameraOutput` | raw frame(s) → output above | Runs every step in one call. Refuses checkpoints that were not trained with SigLIP. `CameraPath` refuses SigLIP checkpoints in the same way. | Features equal the online estimator's expression; `v` equals the matcher's own projection |

## Three things the code depends on

- **Run SigLIP in bf16.** SmolVLA builds its vision model in bf16. In fp32, the same weights give tokens that differ by up to 1.16, where tokens average about 0.6 in size. That is not rounding noise, so the encoder defaults to bf16 and a test requires an exact match with the policy.
- **Divide by 255 on the CPU.** On CUDA, PyTorch divides by a scalar by multiplying with its reciprocal, which changes the last bit of 126 of the 256 possible pixel values. lerobot divides on the CPU, so this path does too.
- **Use the fine-tuned weights.** The Meta-World checkpoint was trained with `freeze_vision_encoder=False`, so its SigLIP differs from base SmolVLM2: about 10% relative difference in the layers checked. The loader reads the policy checkpoint and checks its SHA-256.

## Train and evaluate

These steps are not run yet. From the repository root, with the environment from the main README:

```bash
export PYTHONPATH="$PWD/src"
python scripts/delay_estimators.py collect  --frames raw          # schema-2 dataset in artifacts/estimators/v2-raw
python scripts/delay_estimators.py train    --encoder siglip-mw
python scripts/delay_estimators.py evaluate --encoder siglip-mw   # offline-siglip-mw.json
python scripts/delay_estimators.py pilot    --encoder siglip-mw   # pilot-siglip-mw/, report-siglip-mw.md
DELAY_ENCODER=siglip-mw python scripts/faucet_transfer.py --worker 0   # also 1 and 2
DELAY_ENCODER=siglip-mw python scripts/faucet_switch.py prepare        # then validate, select, test
```

- **Compare on the same dataset.** Also run `train` and `evaluate` with `--encoder resnet18 --out artifacts/estimators/v2-raw`, so both encoders are scored on the same files. ResNet-18 reads raw frames through the same 128 × 128 resize the schema-1 dataset used.
- **Paired switching-delay run.** `faucet_switch.py` writes SigLIP results to `results/faucet_switch/siglip-mw` and reuses the ResNet run's seeds and switch times, so the two matchers are compared on the same episodes. The fixed-offset and oracle arms do not use the encoder. Copying `validation/` and `selection.json` from `results/faucet_switch` skips the validation stage.
- **Storage.** Raw frames make shards much larger than 128 × 128 ones. `collect` estimates the worst case (160 episodes of 500 steps) from the first shard and refuses to continue unless that estimate plus 5 GB is free.
- **Weights.** The loader needs the SmolVLA Meta-World checkpoint and the SmolVLM2 config, which `download_metaworld_inputs.py` already fetches. No other download is needed.

## Running it on a frame

```python
from lerobot_metaworld_delay.siglip_camera import SigLIPCameraPath

path = SigLIPCameraPath.from_checkpoint(
    "artifacts/estimators/v2-raw/matcher-siglip-mw.pt", device="cuda"
)
out = path(frame)   # frame: 480 x 480 x 3 uint8 numpy array, or a batch
out.spatial.shape   # (1, 768, 32, 32)
out.v.shape         # (1, 128)
```

## How it was checked

```bash
export PYTHONPATH="$PWD/src"
~/miniconda3/envs/idl-vla-metaworld/bin/python -m pytest -q tests/test_siglip_camera.py tests/test_camera_path.py tests/test_delay_estimators.py tests/test_delay_shift.py
```

- 60 of 60 estimator tests pass (24 new in [`tests/test_siglip_camera.py`](../tests/test_siglip_camera.py), 36 existing). The full suite passes: 161 tests, with 2 live-environment tests skipped. Tests that need the SmolVLA checkpoint or a GPU are skipped when those are missing.
- The ResNet-18 snapshot tests from the [ResNet camera path](camera-path.md) still reproduce the old features and both committed checkpoints' scores bit for bit.
- A run on a synthetic schema-2 dataset (160 episodes of 50 random frames) checked the plumbing: building both feature caches, training and evaluating the SigLIP estimators, reloading the checkpoint and making one online estimate. Its scores mean nothing, because the data is random.
