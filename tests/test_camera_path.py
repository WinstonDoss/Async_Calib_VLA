"""Camera path of the delay estimators: frame -> spatial features -> picture vector.

``fixtures/camera_path_reference.npz`` holds the outputs of the camera path before
it was refactored (commit 960e151). These tests require the refactored code to
reproduce them, so the committed checkpoints keep their meaning.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot_metaworld_delay.estimator_data import MAX_DELAY
from lerobot_metaworld_delay.estimator_models import (
    FEATURE_SHAPE,
    FEATURE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PICTURE_SIZE,
    CameraPath,
    CameraProjection,
    DelayMatcher,
    PositionMatcher,
    VisualFeatures,
    receive_frames,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).with_name("fixtures")
REFERENCE = np.load(FIXTURES / "camera_path_reference.npz")
WEIGHTS = Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
CHECKPOINTS = ROOT / "checkpoints/delay-estimators"
needs_weights = pytest.mark.skipif(
    not WEIGHTS.exists(), reason="ImageNet ResNet-18 weights are not downloaded"
)


def reference_frames():
    spec = importlib.util.spec_from_file_location(
        "make_camera_path_reference", FIXTURES / "make_camera_path_reference.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.frames()


@pytest.fixture(scope="module")
def encoder():
    if not WEIGHTS.exists():
        pytest.skip("ImageNet ResNet-18 weights are not downloaded")
    return VisualFeatures(WEIGHTS)


# Step 1: receive the RGB frame.


def test_receive_frames_resizes_like_the_dataset():
    frames = reference_frames()
    batch = receive_frames(frames)
    assert batch.dtype == torch.uint8 and batch.shape == (2, 128, 128, 3)
    np.testing.assert_array_equal(batch.numpy(), REFERENCE["resized"])
    # A single frame becomes a batch of one.
    np.testing.assert_array_equal(
        receive_frames(frames[1]).numpy(), REFERENCE["resized"][1:]
    )
    # Frames already at 128 x 128 pass through unchanged.
    np.testing.assert_array_equal(
        receive_frames(REFERENCE["resized"]).numpy(), REFERENCE["resized"]
    )


@pytest.mark.parametrize(
    "bad",
    [
        np.zeros((480, 480, 3), np.float32),  # not uint8
        np.zeros((480, 480, 4), np.uint8),  # RGBA
        np.zeros((480, 480), np.uint8),  # grayscale
    ],
)
def test_receive_frames_rejects_non_rgb(bad):
    with pytest.raises(ValueError):
        receive_frames(bad)


@needs_weights
def test_preprocess_is_channels_first_and_imagenet_normalized(encoder):
    rgb = torch.from_numpy(REFERENCE["resized"])
    x = encoder.preprocess(rgb)
    assert x.shape == (2, 3, 128, 128) and x.dtype == torch.float32
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    # Undoing the normalization recovers the 0-1 pixels, channel by channel.
    pixels = rgb.permute(0, 3, 1, 2).float() / 255
    torch.testing.assert_close(x * std + mean, pixels)
    # Channel 0 is red: the red block in the smooth frame is bright in channel 0.
    block = (slice(None), slice(48, 80), slice(53, 75))
    assert x[1, 0][block[1:]].mean() > x[1, 1][block[1:]].mean()


@needs_weights
def test_preprocess_rejects_unresized_frames(encoder):
    with pytest.raises(ValueError):
        encoder.preprocess(torch.zeros(1, 480, 480, 3, dtype=torch.uint8))


# Step 2: extract spatial features with the frozen ResNet-18.


@needs_weights
def test_spatial_map_flattens_channel_major_to_cached_features(encoder):
    rgb = torch.from_numpy(REFERENCE["resized"])
    with torch.no_grad():
        grid = encoder.spatial(rgb)
        flat = encoder(rgb)
    assert grid.shape == (2, *FEATURE_SHAPE) and flat.shape == (2, FEATURE_SIZE)
    torch.testing.assert_close(flat, grid.flatten(1), rtol=0, atol=0)
    # Fixed order: feature (channel c, row i, column j) sits at c*16 + i*4 + j.
    for c, i, j in [(0, 0, 0), (0, 3, 3), (1, 0, 0), (511, 2, 1)]:
        assert flat[1, c * 16 + i * 4 + j] == grid[1, c, i, j]


@needs_weights
def test_spatial_grid_keeps_image_layout(encoder):
    """Changing the image's top-left corner moves the top-left of the grid most.

    Grid cells see overlapping receptive fields, so compare 2 x 2 blocks rather
    than single cells.
    """
    rgb = torch.from_numpy(REFERENCE["resized"][1:]).clone()
    with torch.no_grad():
        before = encoder.spatial(rgb)
        rgb[:, :32, :32] = 255 - rgb[:, :32, :32]  # invert one grid cell's pixels
        change = (encoder.spatial(rgb) - before).abs().mean(1)[0]
    assert change[:2, :2].mean() > 3 * change[2:, 2:].mean()
    assert change[:2, :2].mean() > 2 * change[:2, 2:].mean()  # left beats right
    assert change[:2, :2].mean() > 2 * change[2:, :2].mean()  # top beats bottom


@needs_weights
def test_trunk_stays_frozen_and_in_eval_mode(encoder):
    assert not any(p.requires_grad for p in encoder.parameters())
    # A parent switching to training mode must not switch the trunk's BatchNorm.
    parent = torch.nn.ModuleDict({"trunk": encoder, "head": torch.nn.Linear(8, 1)})
    parent.train()
    assert parent["head"].training
    assert not any(module.training for module in encoder.modules())
    batchnorm = [m for m in encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    stats = [m.running_mean.clone() for m in batchnorm]
    rgb = torch.from_numpy(REFERENCE["resized"])
    before = encoder(rgb).detach()
    # A training step on a downstream layer leaves the trunk and its outputs alone.
    head = torch.nn.Linear(FEATURE_SIZE, 1)
    optimizer = torch.optim.SGD(head.parameters(), lr=1.0)
    head(encoder(rgb)).sum().backward()
    optimizer.step()
    for module, mean in zip(batchnorm, stats):
        torch.testing.assert_close(module.running_mean, mean, rtol=0, atol=0)
    torch.testing.assert_close(encoder(rgb), before, rtol=0, atol=0)


# Step 3: build one picture vector v.


def matcher_from_checkpoint():
    checkpoint = torch.load(
        CHECKPOINTS / "matcher.pt", map_location="cpu", weights_only=True
    )
    model = DelayMatcher().eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint


def reference_features():
    return torch.from_numpy(REFERENCE["features"]).half().float()


def test_projection_keeps_checkpoint_parameter_names():
    assert set(CameraProjection().state_dict()) == {
        "0.weight", "0.bias", "1.weight", "1.bias"
    }
    model, checkpoint = matcher_from_checkpoint()
    assert isinstance(model.visual, CameraProjection)
    assert set(model.state_dict()) == set(checkpoint["model"])


def test_projection_is_linear_layernorm_relu():
    torch.manual_seed(0)
    projection = CameraProjection()
    features = reference_features()
    with torch.no_grad():
        normalized = projection[1](projection[0](features))
        v = projection(features)
    assert v.shape == (2, PICTURE_SIZE)
    # LayerNorm (freshly initialized: unit scale, zero shift) gives each row
    # zero mean and unit variance; ReLU then keeps the positive part.
    torch.testing.assert_close(normalized.mean(1), torch.zeros(2), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        normalized.var(1, unbiased=False), torch.ones(2), atol=1e-3, rtol=0
    )
    torch.testing.assert_close(v, normalized.relu(), rtol=0, atol=0)


def test_trained_picture_vector_is_nonnegative_and_alive():
    model, _ = matcher_from_checkpoint()
    with torch.no_grad():
        v = model.visual(reference_features())
    assert v.shape == (2, PICTURE_SIZE) and (v >= 0).all()
    active = (v > 0).float().mean().item()
    assert 0.1 < active < 0.9  # ReLU neither silences nor passes everything


def test_one_picture_vector_is_shared_by_all_ages():
    model, _ = matcher_from_checkpoint()
    pairs = []
    model.score.register_forward_hook(lambda module, args, out: pairs.append(args[0]))
    features = reference_features()
    with torch.no_grad():
        model(
            features,
            torch.from_numpy(REFERENCE["history"]),
            torch.from_numpy(REFERENCE["mask"]),
        )
        v = model.visual(features)
    pair = pairs[0]  # N x 35 ages x [v, h, v * h, |v - h|]
    assert pair.shape == (2, MAX_DELAY + 1, 4 * PICTURE_SIZE)
    for age in range(MAX_DELAY + 1):
        torch.testing.assert_close(pair[:, age, :PICTURE_SIZE], v, rtol=0, atol=0)


def test_xyz_head_reads_v_and_trains_only_the_camera_path():
    model, _ = matcher_from_checkpoint()
    model.train()
    features = reference_features()
    scores, xyz = model(
        features,
        torch.from_numpy(REFERENCE["history"]),
        torch.from_numpy(REFERENCE["mask"]),
    )
    with torch.no_grad():
        torch.testing.assert_close(xyz, model.xyz(model.visual(features)))
    # The auxiliary XYZ loss trains the head and the projection, nothing else.
    torch.nn.functional.smooth_l1_loss(xyz, torch.zeros_like(xyz)).backward()
    for name, parameter in model.named_parameters():
        trained = parameter.grad is not None and parameter.grad.abs().sum() > 0
        assert trained == name.startswith(("visual.0.", "visual.1.", "xyz.")), name


# Step 4: the whole camera path in one call.


@pytest.fixture(scope="module")
def camera_path():
    if not WEIGHTS.exists():
        pytest.skip("ImageNet ResNet-18 weights are not downloaded")
    return CameraPath.from_checkpoint(CHECKPOINTS / "matcher.pt", WEIGHTS)


def test_camera_path_reproduces_every_stage(camera_path):
    model, _ = matcher_from_checkpoint()
    with torch.no_grad():
        out = camera_path(reference_frames())
        v = model.visual(reference_features())
    assert out.frames.shape == (2, 128, 128, 3)
    assert out.spatial.shape == (2, *FEATURE_SHAPE)
    np.testing.assert_array_equal(out.frames.numpy(), REFERENCE["resized"])
    torch.testing.assert_close(out.features, reference_features())
    torch.testing.assert_close(out.v, v)
    # The XYZ head does not use the history, so it matches the full matcher's.
    torch.testing.assert_close(out.xyz, torch.from_numpy(REFERENCE["matcher_xyz"]))


def test_camera_path_handles_one_frame_and_unrounded_features(camera_path):
    frames = reference_frames()
    with torch.no_grad():
        one = camera_path(frames[0])
        exact = camera_path(frames, round_features=False)
    assert one.v.shape == (1, PICTURE_SIZE) and one.xyz.shape == (1, 3)
    torch.testing.assert_close(exact.features, torch.from_numpy(REFERENCE["features"]))
    # fp16 rounding is small but real, which is why it is on by default.
    assert not torch.equal(exact.features, reference_features())


def test_camera_path_shares_the_matchers_modules():
    if not WEIGHTS.exists():
        pytest.skip("ImageNet ResNet-18 weights are not downloaded")
    encoder, model = VisualFeatures(WEIGHTS), DelayMatcher()
    path = CameraPath.from_matcher(encoder, model)
    assert path.features is encoder
    assert path.projection is model.visual and path.xyz is model.xyz
    with torch.no_grad():
        model.visual[0].bias += 1.0  # training the matcher changes the path too
        torch.testing.assert_close(
            path(reference_frames()).v, model.visual(reference_features())
        )


def test_camera_path_reports_xyz_in_metres(camera_path):
    _, checkpoint = matcher_from_checkpoint()
    with torch.no_grad():
        out = camera_path(reference_frames())
    expected = out.xyz * checkpoint["std"][:3] + checkpoint["mean"][:3]
    torch.testing.assert_close(out.xyz_m, expected)
    # Without the dataset statistics there is no metric XYZ.
    encoder = camera_path.features
    plain = CameraPath.from_matcher(encoder, DelayMatcher().eval())
    with torch.no_grad():
        assert plain(reference_frames()).xyz_m is None
    with pytest.raises(ValueError):
        CameraPath(encoder, CameraProjection(), xyz_mean=torch.zeros(3))


def test_camera_path_rejects_the_position_checkpoint():
    with pytest.raises(ValueError):
        CameraPath.from_checkpoint(CHECKPOINTS / "position.pt", WEIGHTS)


@needs_weights
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_camera_path_on_gpu_matches_online_estimator_features():
    path = CameraPath.from_checkpoint(CHECKPOINTS / "matcher.pt", WEIGHTS, "cuda")
    frames = reference_frames()
    with torch.no_grad():
        out = path(frames)
        # The exact expression OnlineEstimator uses for its features.
        online = path.features(receive_frames(frames).cuda()).half().float()
    assert out.v.is_cuda and out.xyz_m.is_cuda
    torch.testing.assert_close(out.features, online, rtol=0, atol=0)
    # GPU and CPU convolutions differ slightly; fp16 rounding hides most of it.
    torch.testing.assert_close(
        out.features.cpu(), reference_features(), rtol=1e-2, atol=1e-2
    )


# End to end: the refactored path reproduces the pre-refactor outputs.


@needs_weights
def test_features_match_pre_refactor_reference(encoder):
    with torch.no_grad():
        features = encoder(receive_frames(reference_frames()))
    torch.testing.assert_close(features, torch.from_numpy(REFERENCE["features"]))


@pytest.mark.parametrize("name,factory", [("matcher", DelayMatcher), ("position", PositionMatcher)])
def test_committed_checkpoints_reproduce_reference(name, factory):
    checkpoint = torch.load(
        CHECKPOINTS / f"{name}.pt", map_location="cpu", weights_only=True
    )
    model = factory().eval()
    model.load_state_dict(checkpoint["model"])
    features = torch.from_numpy(REFERENCE["features"]).half().float()
    with torch.no_grad():
        scores, xyz = model(
            features,
            torch.from_numpy(REFERENCE["history"]),
            torch.from_numpy(REFERENCE["mask"]),
        )
    torch.testing.assert_close(scores, torch.from_numpy(REFERENCE[f"{name}_scores"]))
    torch.testing.assert_close(xyz, torch.from_numpy(REFERENCE[f"{name}_xyz"]))
