# Ultralytics YOLO 🚀
# P2RepAdapter: lightweight local re-parameterized adapter for P2 tiny-object feature

import torch
import torch.nn as nn


class ConvBN(nn.Module):
    """Conv + BN, no activation."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x):
        return self.bn(self.conv(x))


class CBR(nn.Module):
    """Conv + BN + SiLU."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class P2RepAdapter(nn.Module):
    """
    P2RepAdapter: P2 Local Re-parameterized Adapter.

    Purpose:
        Replace P2TinyRefine with a more stable local adapter.

    Structure:
        input P2 feature
            ↓
        3x3 ConvBN branch
        1x1 ConvBN branch
        3x3 DWConvBN branch
            ↓
        sum + SiLU
            ↓
        residual output: x + alpha * local_adapter(x)

    Args:
        c1: input channels, inserted by parse_model
        c2: output channels
        alpha: residual strength, default 0.25
    """

    def __init__(self, c1, c2, alpha=0.25):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)

        # Align channels if needed.
        self.proj = CBR(c1, c2, k=1, s=1) if c1 != c2 else nn.Identity()

        # Re-parameterized-style local branches.
        self.branch_3x3 = ConvBN(c2, c2, k=3, s=1)
        self.branch_1x1 = ConvBN(c2, c2, k=1, s=1)
        self.branch_dw = ConvBN(c2, c2, k=3, s=1, g=c2)

        # Lightweight channel mixing after branch summation.
        self.mix = ConvBN(c2, c2, k=1, s=1)

        self.act = nn.SiLU(inplace=True)

        # Learnable residual strength.
        self.alpha = nn.Parameter(torch.tensor(float(alpha)))

    def forward(self, x):
        x = self.proj(x)

        local = self.branch_3x3(x) + self.branch_1x1(x) + self.branch_dw(x)
        local = self.mix(self.act(local))

        alpha = torch.clamp(self.alpha, 0.0, 1.0)

        return x + alpha * self.act(local)