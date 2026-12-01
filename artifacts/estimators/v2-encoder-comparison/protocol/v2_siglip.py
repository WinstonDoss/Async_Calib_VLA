import torch
from lerobot_metaworld_delay.siglip_camera import SigLIPFeatures, SIGLIP_INPUT_SIZE, resize_with_pad


class V2SigLIP(SigLIPFeatures):
    """Accept the pinned v2 corpus's stored 128-square RGB frame."""
    def preprocess(self, rgb):
        if rgb.dtype != torch.uint8 or rgb.ndim != 4 or tuple(rgb.shape[1:]) != (128, 128, 3):
            raise ValueError("expected a batch of 128x128 uint8 RGB v2 frames")
        x = rgb.cpu().permute(0, 3, 1, 2).contiguous().float() / 255
        x = resize_with_pad(x.to(self.device), SIGLIP_INPUT_SIZE, SIGLIP_INPUT_SIZE)
        return x * 2.0 - 1.0
