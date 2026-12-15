import math
import torch
from torch import nn


class TAQS(nn.Module):
    """Detached ranking logits. Classification supervision uses the original logits."""

    def __init__(self, strength=0.25, tau=0.02):
        super().__init__()
        if not math.isfinite(strength) or strength < 0 or not math.isfinite(tau) or tau <= 0:
            raise ValueError("TAQS requires finite strength >= 0 and tau > 0")
        self.strength, self.tau = strength, tau

    @torch.no_grad()
    def forward(self, logits, proposal_logits, valid_mask):
        wh = proposal_logits[..., 2:].float().sigmoid()
        area = wh.prod(dim=-1, keepdim=True)
        bonus = self.strength * torch.exp(-area / self.tau)
        return (logits.float() + bonus).masked_fill(~valid_mask, -torch.inf)
