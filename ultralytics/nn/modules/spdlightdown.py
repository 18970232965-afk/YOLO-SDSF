# Ultralytics YOLO 🚀
# SPDLightDown: Lightweight Space-to-Depth Downsampling for Small Object Detection

import torch
import torch.nn as nn
import torch.nn.functional as F


class SPDLightDown(nn.Module):
    """
    SPDLightDown = Space-to-Depth + lightweight decoupled convolution.

    Designed for YOLO11 P2 small-object branch.

    Compared with standard stride-2 Conv:
        - preserves 2x2 local spatial information by space-to-depth
        - avoids direct information loss caused by stride convolution

    Compared with full SPDConv:
        - uses 1x1 reduction + depthwise 3x3 + 1x1 projection
        - much lighter than applying a full 3x3 Conv after space-to-depth

    Input:
        x: [B, c1, H, W]

    Output:
        y: [B, c2, H/2, W/2]
    """

    def __init__(self, c1, c2, e=1.0, k=3, use_attn=True):
        super().__init__()

        c_mid = max(16, int(c2 * e))
        p = k // 2

        # After space-to-depth: c1 -> 4 * c1
        self.reduce = nn.Sequential(
            nn.Conv2d(c1 * 4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Depthwise local modeling
        self.dwconv = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, k, 1, p, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.project = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

        self.use_attn = use_attn

        if use_attn:
            hidden = max(16, c2 // 4)
            self.attn = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(c2, hidden, 1, 1, 0, bias=True),
                nn.SiLU(inplace=True),
                nn.Conv2d(hidden, c2, 1, 1, 0, bias=True),
                nn.Sigmoid(),
            )

    def space_to_depth(self, x):
        # Pad to even H/W if needed
        h, w = x.shape[-2], x.shape[-1]
        pad_h = h % 2
        pad_w = w % 2

        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        # [B, C, H, W] -> [B, 4C, H/2, W/2]
        x = torch.cat(
            [
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=1,
        )

        return x

    def forward(self, x):
        x = self.space_to_depth(x)

        x = self.reduce(x)
        x = self.dwconv(x)
        x = self.project(x)

        if self.use_attn:
            x = x * (0.5 + self.attn(x))

        return x