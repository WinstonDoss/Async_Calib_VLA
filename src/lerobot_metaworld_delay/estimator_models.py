"""Frozen visual backbone and two separately trainable delay estimators.

Camera path, as used by both estimators:

1. ``receive_frames``: raw H x W x 3 uint8 camera frame(s) -> N x 128 x 128 x 3
   uint8, resized exactly as the dataset was (PIL bilinear).
2. ``VisualFeatures.preprocess``: -> N x 3 x 128 x 128 float, scaled to 0-1 and
   normalized with the ImageNet channel statistics.
3. ``VisualFeatures.spatial``: frozen ImageNet ResNet-18 up to its last feature
   map -> N x 512 x 4 x 4. ``VisualFeatures.forward`` flattens it channel-major
   to N x 8,192, the features the dataset caches in fp16.
4. ``CameraProjection`` (``DelayMatcher.visual``): trainable 8,192 -> 128 picture
   vector v, reused for all 35 candidate ages. During training a separate
   128 -> 3 head (``DelayMatcher.xyz``) predicts the gripper's XYZ from v.

Steps 1-3 are frozen, so training reads their output from the dataset's feature
cache; only step 4 and later layers learn. ``CameraPath`` runs all four in one
call and returns every intermediate, for live use and debugging.
"""

from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .estimator_data import MAX_DELAY, resize

IMAGE_SIZE = 128
FEATURE_SHAPE = (512, 4, 4)  # ResNet-18's last feature map for a 128 x 128 input
FEATURE_SIZE = 512 * 4 * 4
PICTURE_SIZE = 128  # length of the picture vector v
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def receive_frames(frames):
    """Resize one camera frame (H x W x 3) or a batch (N x H x W x 3) to 128 x 128.

    Returns an N x 128 x 128 x 3 uint8 tensor on the CPU. The capture step is not
    an input: the estimator only ever sees the pixels.
    """
    frames = np.asarray(frames)
    if frames.dtype != np.uint8:
        raise ValueError(f"camera frames must be uint8 RGB, got {frames.dtype}")
    if frames.ndim == 3:
        frames = frames[None]
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(
            f"expected H x W x 3 or N x H x W x 3 RGB, got shape {frames.shape}"
        )
    return torch.from_numpy(np.stack([resize(frame) for frame in frames]))


class VisualFeatures(nn.Module):
    """Frozen ImageNet ResNet-18 trunk: camera frames -> spatial features."""

    def __init__(self, weights):
        super().__init__()
        net = resnet18()
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        # Drop the global average pool and the classifier; keep the 4 x 4 grid.
        self.layers = nn.Sequential(*list(net.children())[:-2])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        """Stay in eval mode, so BatchNorm statistics never update.

        The weights are frozen, and the dataset caches these features once; a
        trunk that switched to training mode would no longer match that cache.
        """
        del mode  # same signature as nn.Module.train; the requested mode is ignored
        return super().train(False)

    def preprocess(self, rgb):
        """N x 128 x 128 x 3 uint8 -> N x 3 x 128 x 128 ImageNet-normalized float."""
        if rgb.dtype != torch.uint8 or rgb.shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(
                "expected N x 128 x 128 x 3 uint8 frames from receive_frames, got "
                f"{tuple(rgb.shape)} {rgb.dtype}"
            )
        x = rgb.permute(0, 3, 1, 2).float().div(255)
        return (x - self.mean) / self.std

    def spatial(self, rgb):
        """N x 128 x 128 x 3 uint8 -> N x 512 x 4 x 4 feature map."""
        return self.layers(self.preprocess(rgb))

    def forward(self, rgb):
        """N x 128 x 128 x 3 uint8 -> N x 8,192, flattened channel-major."""
        return self.spatial(rgb).flatten(1)


class PositionMatcher(nn.Module):
    def __init__(self, feature_size=FEATURE_SIZE):
        super().__init__()
        self.position = nn.Sequential(
            nn.Linear(feature_size, 128), nn.ReLU(), nn.Linear(128, 3)
        )

    def forward(self, features, history, mask):
        xyz = self.position(features)
        candidates = history[:, -(MAX_DELAY + 1) :, :3].flip([1])
        scores = -(candidates - xyz[:, None]).square().sum(-1)
        return scores.masked_fill(~mask, -torch.inf), xyz


class CameraProjection(nn.Sequential):
    """Trainable picture vector: N x 8,192 frozen features -> N x 128 ``v``.

    Linear, then LayerNorm, then ReLU. As an ``nn.Sequential`` its parameters are
    named ``0.*`` (linear) and ``1.*`` (LayerNorm), the names the committed
    checkpoints use under ``visual.``. ``feature_size`` is 8,192 for ResNet-18
    and ``siglip_camera.SIGLIP_FEATURE_SIZE`` for the SigLIP path.
    """

    def __init__(self, feature_size=FEATURE_SIZE):
        super().__init__(
            nn.Linear(feature_size, PICTURE_SIZE), nn.LayerNorm(PICTURE_SIZE), nn.ReLU()
        )


class DelayMatcher(nn.Module):
    def __init__(self, feature_size=FEATURE_SIZE):
        super().__init__()
        # Camera path: one picture vector per query, shared by all 35 ages.
        self.visual = CameraProjection(feature_size)
        # Training-only branch: predict the gripper's XYZ at capture time from v.
        self.xyz = nn.Linear(PICTURE_SIZE, 3)
        self.state = nn.Linear(12, 128)
        self.convs = nn.ModuleList(nn.Conv1d(128, 128, 3) for _ in range(2))
        self.score = nn.Sequential(nn.Linear(512, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, features, history, mask):
        visual = self.visual(features)
        state = self.state(history).relu().transpose(1, 2)
        for conv in self.convs:
            state = state + conv(F.pad(state, (2, 0))).relu()
        state = state.transpose(1, 2)[:, -(MAX_DELAY + 1) :].flip([1])
        v = visual[:, None].expand_as(state)
        pair = torch.cat([v, state, v * state, (v - state).abs()], -1)
        logits = self.score(pair).squeeze(-1)
        return logits.masked_fill(~mask, -torch.inf), self.xyz(visual)


class CameraOutput(NamedTuple):
    """Every stage of the camera path for a batch of N frames."""

    frames: torch.Tensor  # N x 128 x 128 x 3 uint8, what the estimator sees
    spatial: torch.Tensor  # N x 512 x 4 x 4 frozen ResNet-18 feature map
    features: torch.Tensor  # N x 8,192, flattened (and fp16-rounded by default)
    v: torch.Tensor  # N x 128 picture vector
    xyz: Optional[torch.Tensor]  # N x 3 gripper XYZ, standardized as in training
    xyz_m: Optional[torch.Tensor]  # N x 3 the same in metres, from a checkpoint


class CameraPath(nn.Module):
    """Camera frame(s) -> picture vector v in one call.

    Wraps the frozen ``VisualFeatures`` and a trained matcher's own projection and
    XYZ head (the same modules, not copies). Training and ``OnlineEstimator`` read
    cached features and do not need this; use it to run or inspect the camera path
    on live or recorded frames.

    By default the 8,192 features are rounded through fp16, as the dataset cache
    and ``OnlineEstimator`` do, so ``v`` is exactly what the matcher scored with.
    """

    def __init__(self, features, projection, xyz=None, xyz_mean=None, xyz_std=None):
        super().__init__()
        self.features = features
        self.projection = projection
        self.xyz = xyz
        if (xyz_mean is None) != (xyz_std is None):
            raise ValueError("give both xyz_mean and xyz_std, or neither")
        self.register_buffer("xyz_mean", xyz_mean)
        self.register_buffer("xyz_std", xyz_std)

    @classmethod
    def from_matcher(cls, features, matcher, xyz_mean=None, xyz_std=None):
        return cls(features, matcher.visual, matcher.xyz, xyz_mean, xyz_std)

    @classmethod
    def from_checkpoint(cls, checkpoint, weights=None, device="cpu"):
        """Build from a saved ``matcher.pt`` (its trained projection and XYZ head)."""
        weights = weights or (
            Path.home() / ".cache/torch/hub/checkpoints/resnet18-f37072fd.pth"
        )
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck.get("name") != "matcher":
            raise ValueError(f"expected a matcher checkpoint, got {ck.get('name')!r}")
        if ck.get("encoder", "resnet18") != "resnet18":
            raise ValueError(
                f"{ck['encoder']!r} checkpoint: use siglip_camera.SigLIPCameraPath"
            )
        matcher = DelayMatcher()
        matcher.load_state_dict(ck["model"])
        # The XYZ target is the standardized state; columns 0-2 are the gripper.
        path = cls.from_matcher(
            VisualFeatures(weights), matcher, ck["mean"][:3], ck["std"][:3]
        )
        return path.to(device).eval()

    def forward(self, frames, round_features=True):
        """Raw H x W x 3 uint8 frame(s), numpy, any size -> ``CameraOutput``."""
        device = self.features.mean.device
        rgb = receive_frames(frames)
        spatial = self.features.spatial(rgb.to(device))
        flat = spatial.flatten(1)
        if round_features:
            flat = flat.half().float()
        v = self.projection(flat)
        xyz = None if self.xyz is None else self.xyz(v)
        xyz_m = None
        if xyz is not None and self.xyz_mean is not None:
            xyz_m = xyz * self.xyz_std + self.xyz_mean
        return CameraOutput(rgb, spatial, flat, v, xyz, xyz_m)
