"""SigLIP camera path: SmolVLA's frozen vision encoder as the matcher's image encoder.

These tests check that the new path sees each frame exactly as SmolVLA does, that
it uses the policy's fine-tuned weights, and that adding it left the ResNet-18
path and its checkpoints unchanged. Tests that need the SmolVLA checkpoint or a
GPU are skipped when those are missing.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lerobot_metaworld_delay import siglip_camera
from lerobot_metaworld_delay.estimator_data import (
    ENCODERS,
    PROTOCOL,
    RAW_PROTOCOL,
    SPLITS,
    checkpoint_path,
    resize,
)
from lerobot_metaworld_delay.estimator_models import (
    FEATURE_SIZE,
    PICTURE_SIZE,
    CameraPath,
    DelayMatcher,
    PositionMatcher,
)
from lerobot_metaworld_delay.siglip_camera import (
    SIGLIP_FEATURE_SHAPE,
    SIGLIP_FEATURE_SIZE,
    SIGLIP_GRID,
    SIGLIP_INPUT_SIZE,
    SIGLIP_SPATIAL_SHAPE,
    SIGLIP_WIDTH,
    VISION_PREFIX,
    SigLIPCameraPath,
    SigLIPFeatures,
    receive_frames_siglip,
    resize_with_pad,
)

# SmolVLA reads its base-model config through huggingface_hub, which fixes its
# cache location on first import.
os.environ.setdefault("HF_HOME", str(siglip_camera.DEFAULT_HF_HOME))
os.environ.setdefault("HF_HUB_OFFLINE", "1")

CHECKPOINT = siglip_camera.default_checkpoint()
VLM_CONFIG = siglip_camera.default_vlm_config()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
needs_smolvla = pytest.mark.skipif(
    not (CHECKPOINT.exists() and VLM_CONFIG.exists()),
    reason="SmolVLA Meta-World checkpoint is not downloaded",
)
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def raw_frames(n=2, size=480, seed=0):
    """Smooth synthetic frames at the corner2 camera's 480 x 480."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size] / size
    frames = []
    for _ in range(n):
        a, b, c = rng.uniform(0, 2 * np.pi, 3)
        rgb = np.stack(
            [np.sin(6 * x + a), np.cos(5 * y + b), np.sin(4 * (x + y) + c)], -1
        )
        frames.append(((rgb + 1) * 127.5).astype(np.uint8))
    return np.stack(frames)


@pytest.fixture(scope="module")
def encoder():
    if not (CHECKPOINT.exists() and VLM_CONFIG.exists()):
        pytest.skip("SmolVLA Meta-World checkpoint is not downloaded")
    return SigLIPFeatures().to(DEVICE)


# Step 1: receive the raw frame.


def test_receive_keeps_raw_resolution():
    frames = raw_frames()
    rgb = receive_frames_siglip(frames)
    assert rgb.dtype == torch.uint8 and rgb.shape == (2, 480, 480, 3)
    assert torch.equal(rgb, torch.from_numpy(frames))
    assert receive_frames_siglip(frames[0]).shape == (1, 480, 480, 3)


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((480, 480, 3), np.float32),
        np.zeros((480, 480, 4), np.uint8),
        np.zeros((480, 480), np.uint8),
    ],
)
def test_receive_rejects_float_rgba_and_greyscale(bad):
    with pytest.raises(ValueError):
        receive_frames_siglip(bad)


# Step 2: SmolVLA's own preprocessing.


@pytest.mark.parametrize("shape", [(480, 480), (300, 400), (128, 128), (512, 512)])
def test_resize_with_pad_matches_lerobot(shape):
    from lerobot.policies.common.vla_utils import resize_with_pad as lerobot_resize

    img = torch.rand(2, 3, *shape)
    ours = resize_with_pad(img, 512, 512, pad_value=0)
    assert torch.equal(ours, lerobot_resize(img, 512, 512, pad_value=0))


@needs_smolvla
def test_preprocess_matches_smolvla_prepare_images(encoder):
    """Same pixels as the policy: env frame -> preprocess_observation -> prepare_images."""
    from lerobot.envs import preprocess_observation
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    frames = raw_frames()
    obs = preprocess_observation(
        {"pixels": frames, "agent_pos": np.zeros((2, 4), np.float32)}
    )
    policy = SimpleNamespace(
        config=SimpleNamespace(
            image_features={"observation.image": None},
            resize_imgs_with_padding=(SIGLIP_INPUT_SIZE, SIGLIP_INPUT_SIZE),
            empty_cameras=0,
        )
    )
    batch = {"observation.image": obs["observation.image"].to(DEVICE)}
    (expected,), _ = SmolVLAPolicy.prepare_images(policy, batch)
    ours = encoder.preprocess(receive_frames_siglip(frames))
    assert ours.shape == (2, 3, SIGLIP_INPUT_SIZE, SIGLIP_INPUT_SIZE)
    assert torch.equal(ours, expected)
    assert ours.min() >= -1 and ours.max() <= 1


@needs_smolvla
def test_preprocess_refuses_dataset_thumbnails(encoder):
    with pytest.raises(ValueError, match="--frames raw"):
        encoder.preprocess(torch.zeros(1, 128, 128, 3, dtype=torch.uint8))
    with pytest.raises(ValueError):
        encoder.preprocess(torch.zeros(1, 480, 480, 3))


# Step 3: the fine-tuned SigLIP encoder.


@needs_smolvla
def test_weights_are_smolvlas_fine_tuned_ones(encoder):
    from safetensors import safe_open

    key = "encoder.layers.5.mlp.fc1.weight"
    with safe_open(CHECKPOINT, "pt") as f:
        tuned = f.get_tensor(VISION_PREFIX + key).float()
    ours = encoder.vision.state_dict()[key].cpu()
    assert ours.dtype == torch.bfloat16  # the policy runs its encoder in bf16
    assert torch.equal(ours.float(), tuned)
    base_dir = VLM_CONFIG.parent
    base_files = sorted(base_dir.glob("*.safetensors"))
    if base_files:
        with safe_open(base_files[0], "pt") as f:
            base = f.get_tensor("model.vision_model." + key).float()
        # The policy fine-tuned its encoder (freeze_vision_encoder=False).
        assert (tuned - base).norm() / base.norm() > 0.01


@needs_smolvla
def test_encoder_is_frozen_and_stays_in_eval(encoder):
    assert not any(p.requires_grad for p in encoder.parameters())
    parent = torch.nn.Sequential(encoder)
    parent.train()
    assert not encoder.training and not encoder.vision.training


@needs_smolvla
def test_spatial_grid_is_row_major_over_patches(encoder):
    frames = raw_frames(1)
    with torch.no_grad():
        base = encoder.spatial(receive_frames_siglip(frames))
        changed = frames.copy()
        changed[:, :60, :60] = 255 - changed[:, :60, :60]  # top-left corner only
        moved = encoder.spatial(receive_frames_siglip(changed))
    assert base.shape == (1, *SIGLIP_SPATIAL_SHAPE)
    diff = (moved - base).norm(dim=1)[0]
    assert diff[0, 0] > 3 * diff[SIGLIP_GRID - 1, SIGLIP_GRID - 1]
    # The connector is not used: features stay SigLIP-wide.
    assert base.shape[1] == SIGLIP_WIDTH


# Step 4: pool and flatten.


@needs_smolvla
def test_forward_pools_the_grid_to_4x4(encoder):
    rgb = receive_frames_siglip(raw_frames())
    with torch.no_grad():
        grid = encoder.spatial(rgb)
        flat = encoder(rgb)
    pooled = grid.reshape(2, SIGLIP_WIDTH, 4, 8, 4, 8).mean((3, 5))
    assert flat.shape == (2, SIGLIP_FEATURE_SIZE)
    torch.testing.assert_close(flat, pooled.flatten(1), rtol=1e-5, atol=1e-5)
    # Values stay inside fp16, which the dataset cache stores.
    assert flat.abs().max() < 6e4 and torch.isfinite(flat.half()).all()


@needs_smolvla
@needs_gpu
def test_tokens_match_the_policys_own_vision_model(encoder):
    """The tokens equal what SmolVLA's loaded policy computes for the same frame.

    The policy runs its vision model in bf16; a float32 encoder differs by up to
    ~1.2 on tokens of mean magnitude ~0.6, so the match must be exact.
    """
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(CHECKPOINT.parent, local_files_only=True)
    vision = policy.model.vlm_with_expert.get_vlm_model().vision_model.to("cuda").eval()
    vision_dtype = vision.dtype
    x = encoder.preprocess(receive_frames_siglip(raw_frames()))
    with torch.no_grad():
        expected = vision(pixel_values=x.to(vision.dtype)).last_hidden_state.float()
        ours = encoder.tokens(receive_frames_siglip(raw_frames())).float()
    del policy, vision
    assert vision_dtype == torch.bfloat16
    assert torch.equal(ours, expected)


# Step 5: the projection and matchers take the new size; ResNet-18 is unchanged.


def test_models_take_the_siglip_feature_size():
    matcher = DelayMatcher(feature_size=SIGLIP_FEATURE_SIZE)
    assert matcher.visual[0].in_features == SIGLIP_FEATURE_SIZE
    assert PositionMatcher(SIGLIP_FEATURE_SIZE).position[0].in_features == (
        SIGLIP_FEATURE_SIZE
    )
    features = torch.randn(3, SIGLIP_FEATURE_SIZE)
    history = torch.randn(3, 128, 12)
    mask = torch.ones(3, 35, dtype=torch.bool)
    scores, xyz = matcher(features, history, mask)
    assert scores.shape == (3, 35) and xyz.shape == (3, 3)
    assert SIGLIP_FEATURE_SHAPE == (768, 4, 4)


def test_resnet_defaults_and_parameter_names_are_unchanged():
    resnet = DelayMatcher()
    siglip = DelayMatcher(feature_size=SIGLIP_FEATURE_SIZE)
    assert resnet.visual[0].in_features == FEATURE_SIZE
    assert resnet.state_dict().keys() == siglip.state_dict().keys()
    assert PositionMatcher().position[0].in_features == FEATURE_SIZE


def test_encoder_outputs_are_named_apart_from_resnet(tmp_path):
    assert checkpoint_path(tmp_path, "matcher") == tmp_path / "matcher.pt"
    assert checkpoint_path(tmp_path, "matcher", "siglip-mw") == (
        tmp_path / "matcher-siglip-mw.pt"
    )
    assert ENCODERS["resnet18"]["cache"] == "res18-v1"  # existing caches stay valid
    assert ENCODERS["siglip-mw"]["cache"] != ENCODERS["resnet18"]["cache"]
    assert RAW_PROTOCOL["schema"] == 2 and PROTOCOL["schema"] == 1
    assert {k: v for k, v in RAW_PROTOCOL.items() if k not in ("schema", "resize")} == {
        k: v for k, v in PROTOCOL.items() if k not in ("schema", "resize")
    }


def write_manifest(out, protocol):
    episodes = {
        str(seed): {"split": split, "sha256": "0"}
        for split, seeds in SPLITS.items()
        for seed in seeds
    }
    (out / "dataset.json").write_text(
        json.dumps({"protocol": protocol, "episodes": episodes})
    )


def test_siglip_refuses_a_128_pixel_dataset(tmp_path):
    from lerobot_metaworld_delay.estimator_training import Dataset

    write_manifest(tmp_path, PROTOCOL)
    with pytest.raises(ValueError, match="raw frames"):
        Dataset(tmp_path, "siglip-mw")


@needs_gpu
def test_resnet_reads_raw_frames_with_the_dataset_resize():
    from lerobot_metaworld_delay.estimator_training import receive

    frames = raw_frames()
    from_raw = receive("resnet18", frames).cpu()
    from_thumbnails = receive("resnet18", np.stack([resize(f) for f in frames])).cpu()
    assert torch.equal(from_raw, from_thumbnails)
    assert from_raw.shape == (2, 128, 128, 3)
    assert receive("siglip-mw", frames).shape == (2, 480, 480, 3)


@needs_gpu
def test_load_model_refuses_the_wrong_encoder(tmp_path):
    from lerobot_metaworld_delay.estimator_data import digest
    from lerobot_metaworld_delay.estimator_training import load_model

    write_manifest(tmp_path, RAW_PROTOCOL)
    ck = {
        "name": "matcher",
        "model": DelayMatcher().state_dict(),
        "manifest_hash": digest(tmp_path / "dataset.json"),
    }  # no "encoder" key: a checkpoint from before this option
    torch.save(ck, checkpoint_path(tmp_path, "matcher", "siglip-mw"))
    with pytest.raises(ValueError, match="resnet18"):
        load_model(tmp_path, "matcher", "siglip-mw")
    torch.save(ck, checkpoint_path(tmp_path, "matcher"))
    model, loaded = load_model(tmp_path, "matcher")
    assert loaded["encoder"] == "resnet18"


# The whole path from a checkpoint.


def save_siglip_matcher(path):
    torch.manual_seed(0)
    matcher = DelayMatcher(feature_size=SIGLIP_FEATURE_SIZE)
    torch.save(
        {
            "name": "matcher",
            "encoder": "siglip-mw",
            "model": matcher.state_dict(),
            "mean": torch.zeros(12),
            "std": torch.ones(12) * 2,
        },
        path,
    )
    return matcher


def test_resnet_camera_path_refuses_a_siglip_checkpoint(tmp_path):
    save_siglip_matcher(tmp_path / "m.pt")
    with pytest.raises(ValueError, match="SigLIPCameraPath"):
        CameraPath.from_checkpoint(tmp_path / "m.pt", weights="unused")


def test_siglip_camera_path_refuses_a_resnet_checkpoint(tmp_path):
    torch.save(
        {"name": "matcher", "model": DelayMatcher().state_dict()}, tmp_path / "m.pt"
    )
    with pytest.raises(ValueError, match="siglip-mw"):
        SigLIPCameraPath.from_checkpoint(tmp_path / "m.pt")


@needs_smolvla
def test_siglip_camera_path_end_to_end(tmp_path, encoder):
    matcher = save_siglip_matcher(tmp_path / "m.pt").to(DEVICE).eval()
    path = SigLIPCameraPath.from_matcher(
        encoder, matcher, torch.zeros(3, device=DEVICE), torch.ones(3, device=DEVICE) * 2
    )
    frames = raw_frames()
    with torch.no_grad():
        out = path(frames)
        # The same expression OnlineEstimator and the dataset cache use.
        features = encoder(receive_frames_siglip(frames)).half().float()
        v = matcher.visual(features)
    assert out.frames.shape == (2, 480, 480, 3)
    assert out.spatial.shape == (2, *SIGLIP_SPATIAL_SHAPE)
    assert out.pooled.shape == (2, *SIGLIP_FEATURE_SHAPE)
    assert torch.equal(out.features, features)
    assert torch.equal(out.v, v) and out.v.shape == (2, PICTURE_SIZE)
    assert (out.v >= 0).all()
    torch.testing.assert_close(out.xyz_m, out.xyz * 2)
