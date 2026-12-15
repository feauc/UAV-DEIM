"""Fuse stride-8 backbone features into the stride-16 encoder input."""

import torch
from torch import nn
from torch.nn import functional as F


class C3DetailFusion(nn.Module):
    def __init__(self, c3_channels, c4_channels):
        super().__init__()
        width = 16
        self.reduce = nn.Conv2d(c3_channels, width, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(4, width)
        self.expand = nn.Conv2d(4 * width, c4_channels, kernel_size=1, bias=False)
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, c3, c4):
        detail = F.silu(self.norm(self.reduce(c3)))
        # HGNet's stride-2 convolution rounds odd sizes up. Keep its last row/column.
        pad_h, pad_w = detail.shape[-2] % 2, detail.shape[-1] % 2
        if pad_h or pad_w:
            detail = F.pad(detail, (0, pad_w, 0, pad_h))
        phases = F.pixel_unshuffle(detail, downscale_factor=2)
        return c4 + self.alpha * self.expand(phases)
