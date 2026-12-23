# Ultralytics YOLO 🚀
# AGSD: Adaptive Gated Space-to-Depth Downsampling
# Designed as a stronger alternative to plain SPDConv for small-object-friendly downsampling.

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm2d + SiLU, self-contained for Ultralytics custom modules."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class AGSD(nn.Module):
    """
    Adaptive Gated Space-to-Depth Downsampling.

    YAML usage:
        - [-1, 1, AGSD, [128]]
        - [-1, 1, AGSD, [256]]
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, act=True, reduction=16, shortcut=True):
        super().__init__()
        if p is None:
            p = k // 2

        self.c1 = c1
        self.c2 = c2
        self.shortcut_enabled = shortcut

        hidden = max(8, c1 // reduction)

        # Phase gate: produces 4 weights for four sub-pixel branches.
        self.phase_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c1 * 4, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 4, 1, 1, 0, bias=True),
        )

        # Detail extraction after phase-aware reweighting.
        self.dw = ConvBNAct(c1 * 4, c1 * 4, k, 1, p, g=c1 * 4, act=act)
        self.pw = ConvBNAct(c1 * 4, c2, 1, 1, 0, g=1, act=act)

        # Low-frequency residual path for stable training.
        if shortcut:
            self.short = nn.Sequential(
                nn.AvgPool2d(kernel_size=2, stride=2),
                nn.Conv2d(c1, c2, 1, 1, 0, bias=False),
                nn.BatchNorm2d(c2),
            )
            self.beta = nn.Parameter(torch.zeros(1))
        else:
            self.short = None
            self.beta = None

    @staticmethod
    def _crop_even(x):
        if x.shape[-2] % 2 != 0:
            x = x[..., :-1, :]
        if x.shape[-1] % 2 != 0:
            x = x[..., :, :-1]
        return x

    @staticmethod
    def _split_phases(x):
        x00 = x[..., 0::2, 0::2]
        x10 = x[..., 1::2, 0::2]
        x01 = x[..., 0::2, 1::2]
        x11 = x[..., 1::2, 1::2]
        return x00, x10, x01, x11

    def forward(self, x):
        x = self._crop_even(x)

        x00, x10, x01, x11 = self._split_phases(x)
        spd = torch.cat((x00, x10, x01, x11), dim=1)

        weights = torch.softmax(self.phase_gate(spd), dim=1).to(dtype=spd.dtype)

        gated = torch.cat(
            (
                x00 * weights[:, 0:1],
                x10 * weights[:, 1:2],
                x01 * weights[:, 2:3],
                x11 * weights[:, 3:4],
            ),
            dim=1,
        )

        y = self.pw(self.dw(gated))

        if self.short is not None:
            y = y + torch.sigmoid(self.beta).to(dtype=y.dtype) * self.short(x)

        return y