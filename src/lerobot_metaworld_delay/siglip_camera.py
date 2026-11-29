"""SigLIP camera path: SmolVLA's own frozen vision encoder in place of ResNet-18.

An alternative to the ResNet-18 path in ``estimator_models``, which is unchanged.
It reuses the matcher and projection unchanged, with ``feature_size`` set to
``SIGLIP_FEATURE_SIZE``.

1. ``receive_frames_siglip``: raw H x W x 3 uint8 camera frame(s) -> N x H x W x 3
   uint8, checked but not resized. SigLIP needs the full-resolution frame, so
   datasets for this path store raw frames (schema 2).
2. ``SigLIPFeatures.preprocess``: exactly SmolVLA's ``prepare_images`` -> N x 3 x
   512 x 512 float: ÷ 255, bilinear resize with left/top zero padding to 512 x
   512 (a square 480 x 480 frame is only upsampled), then scaled to [-1, 1].
3. ``SigLIPFeatures.spatial``: the SigLIP vision transformer with the weights in
   the ``lerobot/smolvla_metaworld`` checkpoint (fine-tuned with the policy, so
   not the base SmolVLM2 weights), run in bf16 as the policy runs it, up to its
   post-LayerNorm -> N x 768 x 32 x 32,
   one 768-vector per 16 x 16 pixel patch. The connector (pixel shuffle and
   projection into the language model) is not used.
4. ``SigLIPFeatures.forward``: 8 x 8 average pool -> N x 768 x 4 x 4, flattened
   channel-major to N x 12,288, the features the dataset caches in fp16.

The trainable ``CameraProjection(SIGLIP_FEATURE_SIZE)`` then maps them to the
128-number picture vector v as before.
"""

import json
import os
from pathlib import Path
from typing import NamedTuple, Optional

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .estimator_data import REVISION, WEIGHTS, digest

SIGLIP_INPUT_SIZE = 512  # SmolVLA's resize_imgs_with_padding
SIGLIP_PATCH = 16
SIGLIP_GRID = SIGLIP_INPUT_SIZE // SIGLIP_PATCH  # 32 x 32 patch tokens
SIGLIP_WIDTH = 768
SIGLIP_POOLED = 4  # pooled grid side, matching ResNet-18's 4 x 4
SIGLIP_SPATIAL_SHAPE = (SIGLIP_WIDTH, SIGLIP_GRID, SIGLIP_GRID)
SIGLIP_FEATURE_SHAPE = (SIGLIP_WIDTH, SIGLIP_POOLED, SIGLIP_POOLED)
SIGLIP_FEATURE_SIZE = SIGLIP_WIDTH * SIGLIP_POOLED * SIGLIP_POOLED  # 12,288
VLM_REPO = "models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
VLM_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"
VISION_PREFIX = "model.vlm_with_expert.vlm.model.vision_model."
DEFAULT_HF_HOME = (
    Path(__file__).resolve().parents[2]
    / ".worktrees/metaworld-single-camera/.cache/huggingface"
)


def hf_home():
    return Path(os.environ.get("HF_HOME", DEFAULT_HF_HOME))


def default_checkpoint():
    """SmolVLA Meta-World ``model.safetensors``, the policy the estimators serve."""
    return (
        hf_home()
        / "hub/models--lerobot--smolvla_metaworld/snapshots"
        / REVISION
        / "model.safetensors"
    )


def default_vlm_config():
    """SmolVLM2 ``config.json``; its ``vision_config`` defines the architecture."""
    return hf_home() / "hub" / VLM_REPO / "snapshots" / VLM_REVISION / "config.json"


def receive_frames_siglip(frames):
    """Check one raw camera frame (H x W x 3) or a batch, without resizing.

    Returns an N x H x W x 3 uint8 tensor on the CPU. Resizing happens in
    ``SigLIPFeatures.preprocess``, in float, as SmolVLA does it.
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
    return torch.from_numpy(np.ascontiguousarray(frames))


def resize_with_pad(img, height, width, pad_value=0.0):
    """SmolVLA's resize: keep aspect ratio, pad on the left and top.

    Same maths as ``lerobot.policies.common.vla_utils.resize_with_pad``; the
    tests check that the two agree exactly.
    """
    current_height, current_width = img.shape[2:]
    if current_height == height and current_width == width:
        return img
    ratio = max(current_width / width, current_height / height)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    resized = F.interpolate(
        img, size=(resized_height, resized_width), mode="bilinear", align_corners=False
    )
    pad_height = max(0, height - resized_height)
    pad_width = max(0, width - resized_width)
    return F.pad(resized, (pad_width, 0, pad_height, 0), value=pad_value)


def load_vision_model(
    checkpoint=None, vlm_config=None, check_digest=True, dtype=torch.bfloat16
):
    """Build SmolVLM2's vision transformer and load SmolVLA's fine-tuned weights."""
    from safetensors import safe_open
    from transformers.models.smolvlm.configuration_smolvlm import SmolVLMVisionConfig
    from transformers.models.smolvlm.modeling_smolvlm import SmolVLMVisionTransformer

    checkpoint = Path(checkpoint or default_checkpoint())
    vlm_config = Path(vlm_config or default_vlm_config())
    if check_digest and digest(checkpoint) != WEIGHTS:
        raise ValueError(f"unexpected SmolVLA checkpoint: {checkpoint}")
    config = SmolVLMVisionConfig(**json.loads(vlm_config.read_text())["vision_config"])
    model = SmolVLMVisionTransformer(config)
    state = {}
    with safe_open(checkpoint, "pt") as f:
        for key in f.keys():
            if key.startswith(VISION_PREFIX):
                state[key[len(VISION_PREFIX) :]] = f.get_tensor(key)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(
            f"vision weights do not match: missing {missing}, unexpected {unexpected}"
        )
    # SmolVLA builds its VLM in bf16, so its vision tokens are bf16 computations;
    # float32 here would differ by up to ~1 on tokens of mean magnitude ~0.6.
    return model.to(dtype)


class SigLIPFeatures(nn.Module):
    """Frozen SmolVLA SigLIP encoder: raw camera frames -> spatial features."""

    def __init__(
        self, checkpoint=None, vlm_config=None, check_digest=True, dtype=torch.bfloat16
    ):
        super().__init__()
        self.vision = load_vision_model(checkpoint, vlm_config, check_digest, dtype)
        # Device anchor for callers, like VisualFeatures.mean.
        self.register_buffer("anchor", torch.zeros(()))
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        """Stay in eval mode, so the cached features stay valid."""
        del mode
        return super().train(False)

    @property
    def device(self):
        return self.anchor.device

    def preprocess(self, rgb):
        """N x H x W x 3 uint8 -> N x 3 x 512 x 512 float in [-1, 1], as SmolVLA."""
        if rgb.dtype != torch.uint8 or rgb.ndim != 4 or rgb.shape[-1] != 3:
            raise ValueError(
                "expected N x H x W x 3 uint8 frames from receive_frames_siglip, got "
                f"{tuple(rgb.shape)} {rgb.dtype}"
            )
        if min(rgb.shape[1:3]) < SIGLIP_INPUT_SIZE // 2:
            raise ValueError(
                f"frames of {tuple(rgb.shape[1:3])} are too small for SigLIP; the "
                "dataset must store raw frames (collect with --frames raw)"
            )
        # Scale on the CPU, as lerobot's preprocess_observation does: CUDA divides
        # by a scalar through its reciprocal, which differs in the last bit.
        x = rgb.cpu().permute(0, 3, 1, 2).contiguous().float() / 255
        x = x.to(self.device)
        x = resize_with_pad(x, SIGLIP_INPUT_SIZE, SIGLIP_INPUT_SIZE, pad_value=0)
        return x * 2.0 - 1.0

    def tokens(self, rgb):
        """N x H x W x 3 uint8 -> N x 1,024 x 768 patch tokens (post-LayerNorm).

        In the encoder's dtype (bf16 by default), bit-identical to SmolVLA's
        ``vision_model(...).last_hidden_state`` for the same frame.
        """
        x = self.preprocess(rgb)
        return self.vision(pixel_values=x.to(self.vision.dtype)).last_hidden_state

    def spatial(self, rgb):
        """N x H x W x 3 uint8 -> N x 768 x 32 x 32, row-major patch grid."""
        t = self.tokens(rgb).float()
        return t.transpose(1, 2).reshape(len(t), *SIGLIP_SPATIAL_SHAPE)

    def pool(self, spatial):
        """N x 768 x 32 x 32 -> N x 768 x 4 x 4 by 8 x 8 average pooling."""
        return F.avg_pool2d(spatial, SIGLIP_GRID // SIGLIP_POOLED)

    def forward(self, rgb):
        """N x H x W x 3 uint8 -> N x 12,288, flattened channel-major."""
        return self.pool(self.spatial(rgb)).flatten(1)


class SigLIPCameraOutput(NamedTuple):
    frames: torch.Tensor  # N x H x W x 3 uint8, what the estimator sees
    spatial: torch.Tensor  # N x 768 x 32 x 32 SigLIP patch grid
    pooled: torch.Tensor  # N x 768 x 4 x 4
    features: torch.Tensor  # N x 12,288 (fp16-rounded by default)
    v: torch.Tensor  # N x 128 picture vector
    xyz: Optional[torch.Tensor]
    xyz_m: Optional[torch.Tensor]


class SigLIPCameraPath(nn.Module):
    """Camera frame(s) -> picture vector v through SigLIP, in one call.

    The counterpart of ``estimator_models.CameraPath`` for matchers trained with
    ``--encoder siglip-mw``.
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
    def from_checkpoint(cls, checkpoint, smolvla=None, vlm_config=None, device="cpu"):
        from .estimator_models import DelayMatcher

        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if ck.get("name") != "matcher" or ck.get("encoder") != "siglip-mw":
            raise ValueError(
                "expected a siglip-mw matcher checkpoint, got "
                f"{ck.get('name')!r} / {ck.get('encoder', 'resnet18')!r}"
            )
        matcher = DelayMatcher(feature_size=SIGLIP_FEATURE_SIZE)
        matcher.load_state_dict(ck["model"])
        path = cls.from_matcher(
            SigLIPFeatures(smolvla, vlm_config), matcher, ck["mean"][:3], ck["std"][:3]
        )
        return path.to(device).eval()

    def forward(self, frames, round_features=True):
        rgb = receive_frames_siglip(frames)
        spatial = self.features.spatial(rgb)
        pooled = self.features.pool(spatial)
        flat = pooled.flatten(1)
        if round_features:
            flat = flat.half().float()
        v = self.projection(flat)
        xyz = None if self.xyz is None else self.xyz(v)
        xyz_m = None
        if xyz is not None and self.xyz_mean is not None:
            xyz_m = xyz * self.xyz_std + self.xyz_mean
        return SigLIPCameraOutput(rgb, spatial, pooled, flat, v, xyz, xyz_m)
