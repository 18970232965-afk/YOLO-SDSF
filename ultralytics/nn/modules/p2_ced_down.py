# Ultralytics YOLO 🚀
# P2-CEDDownLite: P2 information-preserving downsampling
#
# Replace the early backbone P2 -> P3 stride-2 Conv.
#
# Motivation:
#   Ordinary stride-2 Conv may lose weak tiny-object responses.
#   This module uses three lightweight downsampling branches:
#     1. Conv branch: learnable local downsampling
#     2. AvgPool branch: low-frequency/context preservation
#     3. MaxPool branch: salient response preservation
#   Then fuses them into the target output channels.

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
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


class P2CEDDownLite(nn.Module):
    """
    P2-CEDDownLite: information-preserving downsampling for P2 -> P3.

    Args:
        c1: input channels, inserted by parse_model.
        c2: output channels.
        ratio: branch hidden channel ratio.
               0.5 means each branch outputs c2 * 0.5 channels.
        use_max: whether to use max-pooling salient branch.
    """

    def __init__(self, c1, c2, ratio=0.5, use_max=True):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.use_max = bool(use_max)

        c_mid = max(32, int(self.c2 * float(ratio)))

        # Branch 1: learnable stride-2 convolution.
        # It captures local pattern changes during downsampling.
        self.conv_branch = ConvBNAct(
            self.c1,
            c_mid,
            k=3,
            s=2,
        )

        # Branch 2: average-pooling low-frequency branch.
        # It preserves smoother contextual information and reduces aliasing.
        self.avg_branch = nn.Sequential(
            nn.AvgPool2d(kernel_size=2, stride=2),
            ConvBNAct(self.c1, c_mid, k=1, s=1),
        )

        # Branch 3: max-pooling salient-response branch.
        # It helps preserve weak but locally high small-object responses.
        if self.use_max:
            self.max_branch = nn.Sequential(
                nn.MaxPool2d(kernel_size=2, stride=2),
                ConvBNAct(self.c1, c_mid, k=1, s=1),
            )
            fuse_in = c_mid * 3
        else:
            self.max_branch = None
            fuse_in = c_mid * 2

        # Fusion: mix three downsampled views and compress to c2.
        self.fuse = nn.Sequential(
            ConvBNAct(fuse_in, self.c2, k=1, s=1),
            ConvBNAct(self.c2, self.c2, k=3, s=1, g=self.c2),
            ConvBN(self.c2, self.c2, k=1, s=1),
        )

        # Stable residual downsampling path.
        # It prevents the new downsampling module from deviating too far initially.
        self.short = ConvBN(self.c1, self.c2, k=1, s=2)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y1 = self.conv_branch(x)
        y2 = self.avg_branch(x)

        if self.use_max:
            y3 = self.max_branch(x)
            y = torch.cat([y1, y2, y3], dim=1)
        else:
            y = torch.cat([y1, y2], dim=1)

        y = self.fuse(y)

        # Residual-style stabilization.
        out = self.act(y + self.short(x))

        return out