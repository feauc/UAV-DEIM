import torch
from torch import nn


class TDE(nn.Module):
    """Gated local detail residual for the projected stride-16 feature."""

    def __init__(self, channels):
        super().__init__()

        def branch(kernel):
            return nn.Sequential(
                nn.Conv2d(
                    channels, channels, kernel, padding=kernel // 2, groups=channels, bias=False
                ),
                nn.BatchNorm2d(channels),
                nn.SiLU(),
            )

        self.local = branch(3)
        self.context = branch(5)
        self.fuse = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, channels, 1), nn.Sigmoid()
        )
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        detail = self.fuse(torch.cat((self.local(x), self.context(x)), dim=1))
        return x + self.alpha * self.gate(detail) * detail
