# Ultralytics YOLO 🚀
# SPDConv: Space-to-Depth Convolution for small-object friendly downsampling

import torch
import torch.nn as nn


class SPDConv(nn.Module):
    """
    SPDConv = Space-to-Depth + Convolution.

    Input:
        x: [B, c1, H, W]

    Space-to-depth:
        [B, c1, H, W] -> [B, 4*c1, H/2, W/2]

    Output:
        y: [B, c2, H/2, W/2]

    This replaces stride-2 Conv for detail-preserving downsampling.
    """

    def __init__(self, c1, c2, k=3, s=1, p=None, g=1, act=True):
        super().__init__()

        if p is None:
            p = k // 2

        self.conv = nn.Sequential(
            nn.Conv2d(c1 * 4, c2, k, s, p, groups=g, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True) if act else nn.Identity(),
        )

    def forward(self, x):
        # If input size is odd, crop one pixel to make H and W even.
        # For imgsz=640 this normally will not happen, but this keeps it safe.
        if x.shape[-2] % 2 != 0:
            x = x[..., :-1, :]
        if x.shape[-1] % 2 != 0:
            x = x[..., :, :-1]

        # Space-to-depth
        x = torch.cat(
            [
                x[..., 0::2, 0::2],
                x[..., 1::2, 0::2],
                x[..., 0::2, 1::2],
                x[..., 1::2, 1::2],
            ],
            dim=1,
        )

        return self.conv(x)