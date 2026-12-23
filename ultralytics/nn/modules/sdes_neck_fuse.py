# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""SDES-style, semantic-guided fusion at the P3-to-P2 junction."""

import math

import torch
from torch import nn

from .conv import Conv


class SDESNeckFuse(nn.Module):
    """Enhance backbone P2 before concatenating it with upsampled neck P3.

    Inputs must already share their spatial grid. The output has the same
    channels and resolution as a plain two-input Concat.
    """

    def __init__(self, c_sem, c_lat, hr_channels=8, scale=2, alpha_init=0.10):
        super().__init__()
        if hr_channels < 1 or scale < 2 or not 0.0 < alpha_init < 1.0:
            raise ValueError('Require hr_channels >= 1, scale >= 2, and 0 < alpha_init < 1')
        folded = hr_channels * scale**2
        c_gate = max(8, c_lat // 16)
        self.detail = nn.Sequential(
            Conv(c_lat, folded, 1),
            nn.PixelShuffle(scale),
            Conv(hr_channels, hr_channels, 3, g=hr_channels),
            Conv(hr_channels, hr_channels, 1),
            nn.PixelUnshuffle(scale),
            nn.Conv2d(folded, c_lat, 1),
        )
        self.gate = nn.Sequential(
            Conv(c_sem + c_lat, c_gate, 1),
            Conv(c_gate, c_gate, 3, g=c_gate),
            nn.Conv2d(c_gate, 1, 1),
        )
        self.alpha_logit = nn.Parameter(torch.tensor(math.log(alpha_init / (1.0 - alpha_init))))
        nn.init.normal_(self.detail[-1].weight, std=0.001)
        nn.init.zeros_(self.detail[-1].bias)
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        semantic, lateral = x
        detail = self.detail(lateral)
        gate = self.gate(torch.cat((semantic, detail.abs()), dim=1)).sigmoid()
        alpha = self.alpha_logit.sigmoid().to(dtype=detail.dtype)
        return torch.cat((semantic, lateral + alpha * gate * detail), dim=1)
