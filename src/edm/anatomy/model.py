"""Anatomy head: predicted occupancy masks from frozen 3D encoder features, in the form the EDM heads consume.

Input  stage-3 features (B, 256, 24, 24, 12) and stage-4 features (B, 512, 12, 12, 6) of the 3D encoder.
Output fine   (B, 210, 24, 24, 12)  occupancy of the 210 inventory anatomies  (FINE_MASKS layout)
       coarse (B, 10, 12, 12, 6)    occupancy of the 10 top-level regions    (COARSE_MASKS layout)
`postprocess` turns probabilities into mask caches: small values are zeroed and channels whose predicted
mass is too small are marked unavailable, as an absent anatomy is in the ground-truth caches.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as functional

FINE_CHANNELS, COARSE_CHANNELS = 210, 10
STAGE3_CHANNELS, STAGE4_CHANNELS = 256, 512
PRIOR = 0.01  # initial occupancy of the sigmoid outputs


def block(inputs: int, outputs: int, kernel: int = 3, dilation: int = 1) -> nn.Sequential:
    padding = dilation * (kernel // 2)
    return nn.Sequential(nn.Conv3d(inputs, outputs, kernel, padding=padding, dilation=dilation, bias=False),
                         nn.GroupNorm(8, outputs), nn.SiLU())


class AnatomyHead(nn.Module):
    """Fine branch on stage 3 (with upsampled stage-4 context); coarse branch on stage 4 and the pooled trunk."""

    def __init__(self, width: int = 128, context: int = 64, coarse_width: int = 96) -> None:
        super().__init__()
        self.context = block(STAGE4_CHANNELS, context, kernel=1)
        self.trunk = nn.Sequential(block(STAGE3_CHANNELS + context, width), block(width, width, dilation=2),
                                   block(width, width))
        self.fine = nn.Conv3d(width, FINE_CHANNELS, 1)
        self.coarse_trunk = block(width + context, coarse_width)
        self.coarse = nn.Conv3d(coarse_width, COARSE_CHANNELS, 1)
        bias = torch.logit(torch.tensor(PRIOR))
        nn.init.constant_(self.fine.bias, bias.item())
        nn.init.constant_(self.coarse.bias, bias.item())

    def forward(self, stage3: torch.Tensor, stage4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits: fine (B, 210, 24, 24, 12) and coarse (B, 10, 12, 12, 6)."""
        context = self.context(stage4)
        trunk = self.trunk(torch.cat([stage3, functional.interpolate(context, size=stage3.shape[2:],
                                                                      mode="trilinear", align_corners=False)], 1))
        coarse = self.coarse_trunk(torch.cat([functional.avg_pool3d(trunk, 2), context], 1))
        return self.fine(trunk), self.coarse(coarse)


@dataclass
class Postprocess:
    """Value floor and availability thresholds (chosen on dev, stored with the checkpoint)."""
    floor: float = 0.0           # probabilities below this become 0
    fine_mass: float = 0.5       # a fine channel is available when its summed occupancy reaches this
    coarse_mass: float = 0.5

    def as_dict(self) -> dict:
        return {"floor": self.floor, "fine_mass": self.fine_mass, "coarse_mass": self.coarse_mass}


def apply_postprocess(probability: torch.Tensor, floor: float, mass: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(masks with small values and unavailable channels zeroed, available bool of shape (B, channels))."""
    kept = torch.where(probability >= floor, probability, torch.zeros_like(probability))
    available = kept.flatten(2).sum(-1) >= mass
    return kept * available[:, :, None, None, None], available


def predict_masks(model: AnatomyHead, stage3: torch.Tensor, stage4: torch.Tensor,
                  post: Postprocess) -> dict[str, torch.Tensor]:
    """Mask caches of a batch: fine/coarse occupancy (float32) and their availability flags."""
    with torch.no_grad(), torch.autocast(stage3.device.type, dtype=torch.bfloat16):
        fine, coarse = model(stage3, stage4)
    fine, available = apply_postprocess(fine.float().sigmoid(), post.floor, post.fine_mass)
    coarse, coarse_available = apply_postprocess(coarse.float().sigmoid(), post.floor, post.coarse_mass)
    return {"fine": fine, "fine_available": available, "coarse": coarse, "coarse_available": coarse_available}


def load_head(path, device: torch.device) -> tuple[AnatomyHead, Postprocess, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model = AnatomyHead(**state["config"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), Postprocess(**state["postprocess"]), state
