# Ultralytics YOLO 🚀
# Detail-Preserving Downsampling Module

import torch
import torch.nn as nn
import torch.nn.functional as F


class DPDDown(nn.Module):
    """
    Detail-Preserving Downsampling.

    用于替换 YOLO11l-p2 早期下采样层，目标是保留小目标边缘、高频细节和低频轮廓。

    Structure:
        main branch: stable stride-2 depthwise downsampling
        low-frequency branch: avg-pooling for contour/global structure
        high-frequency branch: x - avgpool(x) for edge/tiny details
        fusion: concat + 1x1 conv
        channel recalibration: lightweight SE-style attention

    Input:
        x: [B, c1, H, W]

    Output:
        y: [B, c2, H/2, W/2]
    """

    def __init__(self, c1, c2, e=0.5):
        super().__init__()

        c_mid = max(16, int(c2 * e))
        attn_hidden = max(16, c2 // 4)

        # Main branch: stable downsampling
        self.main_pw = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.main_dw = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 2, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Low-frequency branch: preserve coarse object contour
        self.low_pool = nn.AvgPool2d(kernel_size=2, stride=2)

        self.low_conv = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # High-frequency branch: preserve edge and tiny-object detail
        self.high_pre = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.high_down = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 2, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Fuse three branches
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(inplace=True),
        )

        # Lightweight channel recalibration
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, attn_hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(attn_hidden, c2, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # Main branch
        main = self.main_dw(self.main_pw(x))

        # Low-frequency branch
        low = self.low_conv(self.low_pool(x))

        # High-frequency branch
        blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - blur
        high = self.high_down(self.high_pre(high))

        # Align feature size in case of odd input size
        if low.shape[-2:] != main.shape[-2:]:
            low = F.interpolate(low, size=main.shape[-2:], mode="nearest")

        if high.shape[-2:] != main.shape[-2:]:
            high = F.interpolate(high, size=main.shape[-2:], mode="nearest")

        out = self.fuse(torch.cat([main, low, high], dim=1))

        # Soft recalibration, approximately [0.5, 1.5]
        out = out * (0.5 + self.attn(out))

        return out