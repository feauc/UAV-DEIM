import math
import torch
from torch import nn


class ScaleAwareLocalizationLoss(nn.Module):
    """Per-match loss multiplier computed from normalized GT xywh boxes."""

    def __init__(self, strength=0.5, tau=0.02):
        super().__init__()
        if not math.isfinite(strength) or strength < 0 or not math.isfinite(tau) or tau <= 0:
            raise ValueError("scale weighting requires finite strength >= 0 and tau > 0")
        self.strength, self.tau = strength, tau

    @torch.no_grad()
    def forward(self, target_boxes):
        area = target_boxes[..., 2:].float().clamp_min(0).prod(dim=-1)
        return 1.0 + self.strength * torch.exp(-area / self.tau)
