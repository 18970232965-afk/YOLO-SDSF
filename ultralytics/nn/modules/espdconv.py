# Ultralytics YOLO 🚀
# ESPDConv: Edge-enhanced Space-to-Depth Convolution
# APs-oriented downsampling for UAV small-object detection.
# Difference from SPDConv:
#   1) keeps the original Space-to-Depth path completely;
#   2) adds a learnable local-detail path: x - AvgPool3x3(x);
#   3) uses neutral ECA after convolution, initialized as identity.

import torch
import torch.nn as nn


class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm2d + SiLU."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class NeutralECA(nn.Module):
    """
    Efficient Channel Attention initialized as identity.

    Standard ECA uses sigmoid(attn), whose initial scale is near 0.5.
    Here we use 2 * sigmoid(attn), and initialize Conv1d weights to zero,
    so the initial scale is exactly 1.0. This avoids damaging SPD features
    at the beginning of training.
    """

    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, x):
        # x: [B, C, H, W]
        y = self.avg_pool(x)                       # [B, C, 1, 1]
        y = y.squeeze(-1).transpose(-1, -2)        # [B, 1, C]
        y = self.conv(y)                           # [B, 1, C]
        y = y.transpose(-1, -2).unsqueeze(-1)      # [B, C, 1, 1]
        y = 2.0 * torch.sigmoid(y).to(dtype=x.dtype)
        return x * y


class ESPDConv(nn.Module):
    """
    Edge-enhanced Space-to-Depth Convolution.

    YAML usage:
        - [-1, 1, ESPDConv, [128]]
        - [-1, 1, ESPDConv, [256]]

    Input:
        x: [B, c1, H, W]

    Space-to-depth:
        x_spd:      [B, 4*c1, H/2, W/2]
        detail_spd: [B, 4*c1, H/2, W/2]

    Fusion:
        x_spd + gamma * detail_spd -> Conv -> NeutralECA

    This module is designed to improve APs by strengthening local contrast
    and edge-like tiny-object details during early downsampling, without
    using wavelet/frequency decomposition.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, act=True, gamma_init=0.10, use_eca=True):
        super().__init__()
        if p is None:
            p = k // 2

        self.blur = nn.AvgPool2d(kernel_size=3, stride=1, padding=1, count_include_pad=False)
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

        # Keep the same parameter scale as SPDConv: Conv(4*c1 -> c2).
        self.conv = ConvBNAct(c1 * 4, c2, k, 1, p, g=1, act=act)
        self.eca = NeutralECA(c2) if use_eca else nn.Identity()

    @staticmethod
    def _crop_even(x):
        # Keep the behavior compatible with SPDConv.
        if x.shape[-2] % 2 != 0:
            x = x[..., :-1, :]
        if x.shape[-1] % 2 != 0:
            x = x[..., :, :-1]
        return x

    @staticmethod
    def _space_to_depth(x):
        return torch.cat(
            (
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ),
            dim=1,
        )

    def forward(self, x):
        x = self._crop_even(x)

        # Original SPD path: preserves all four sub-pixel phases.
        x_spd = self._space_to_depth(x)

        # Local-detail path: highlights tiny-object contrast and edges.
        # This is not wavelet/frequency decomposition; it is spatial-domain local contrast.
        detail = x - self.blur(x)
        detail_spd = self._space_to_depth(detail)

        # No softmax competition, no phase suppression.
        z = x_spd + self.gamma.to(dtype=x_spd.dtype) * detail_spd

        y = self.conv(z)
        y = self.eca(y)
        return y
