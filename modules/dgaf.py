"""Detail-Guided Alignment and Fusion (experimental, not an AP claim).

Related work: FaPN (ICCV 2021), https://arxiv.org/abs/2108.07058.
This is a local residual grid-warp implementation, not the official FaPN FAM.
Offsets are measured in pixels of the destination feature map. The original
nearest-neighbour path is preserved at zero initialization. No custom CUDA op.
"""

import math
import torch
from torch import nn
from torch.nn import functional as F


class DGAF(nn.Module):
    def __init__(self, channels=128, hidden_dim=64, max_offset=1.0):
        super().__init__()
        if type(hidden_dim) is not int or hidden_dim <= 0:
            raise ValueError("hidden_dim must be a positive integer")
        if not math.isfinite(max_offset) or max_offset < 0:
            raise ValueError("max_offset must be finite and nonnegative")
        self.channels = channels
        self.hidden_dim = hidden_dim
        self.max_offset = float(max_offset)
        self.enabled = True
        groups = math.gcd(8, hidden_dim)

        def block(cin, cout, kernel):
            return nn.Sequential(
                nn.Conv2d(cin, cout, kernel, padding=kernel // 2, bias=False),
                nn.GroupNorm(groups, cout),
                nn.SiLU(),
            )

        self.guide = nn.Sequential(
            block(channels * 2, hidden_dim, 1), block(hidden_dim, hidden_dim, 3)
        )
        self.offset = nn.Conv2d(hidden_dim, 2, 3, padding=1)
        self.gate = nn.Conv2d(hidden_dim, 1, 1)
        self.refine = nn.Sequential(
            block(channels * 2, hidden_dim, 1),
            block(hidden_dim, hidden_dim, 3),
            nn.Conv2d(hidden_dim, channels, 3, padding=1),
        )
        # Both heads learn immediately; no outer zero gate blocks their gradients.
        for layer in (self.offset, self.gate, self.refine[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, high, low):
        if high.ndim != 4 or low.ndim != 4 or high.shape[:2] != low.shape[:2]:
            raise ValueError("DGAF requires equal batch/channel dimensions")
        if low.shape[1] != self.channels:
            raise ValueError("Unexpected DGAF channel count")
        up = F.interpolate(high, size=low.shape[-2:], mode="nearest")
        if not self.enabled:
            return up
        guide = self.guide(torch.cat((up, low), dim=1))
        offset = self.max_offset * torch.tanh(self.offset(guide))
        h, w = low.shape[-2:]
        y = (torch.arange(h, device=up.device, dtype=up.dtype) + 0.5) * (2.0 / h) - 1.0
        x = (torch.arange(w, device=up.device, dtype=up.dtype) + 0.5) * (2.0 / w) - 1.0
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
        scale = offset.new_tensor((2.0 / w, 2.0 / h)).view(1, 1, 1, 2)
        grid = grid + offset.permute(0, 2, 3, 1) * scale
        aligned = F.grid_sample(
            up, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        correction = self.refine(torch.cat((aligned, low), dim=1))
        return up + torch.sigmoid(self.gate(guide)) * (aligned - up) + correction
