# Ultralytics YOLO 🚀
# P2HFPTinyRefine: HFP-lite high-frequency perception refinement for P2 tiny-object detection

import torch
import torch.nn as nn
import torch.nn.functional as F


class P2HFPTinyRefine(nn.Module):
    """
    P2HFPTinyRefine.

    Inspired by HS-FPN's High Frequency Perception Module, but adapted to YOLO11l-p2.

    Input:
        x: enhanced P2 feature, [B, c1, H, W]

    Output:
        refined P2 feature for Detect, [B, c2, H, W]

    Core idea:
        1. Use multi-scale smoothing to estimate low-frequency background.
        2. Obtain high-frequency responses by feature - smoothed background.
        3. Generate spatial and channel masks from high-frequency responses.
        4. Enhance useful tiny-object details while avoiding strong disturbance to P2.
    """

    def __init__(self, c1, c2, e=0.5, beta=0.25, mask_gain=0.30):
        super().__init__()

        c_mid = max(32, int(c2 * e))
        hidden = max(16, c_mid // 4)

        self.beta = nn.Parameter(torch.tensor(float(beta)))
        self.mask_gain = nn.Parameter(torch.tensor(float(mask_gain)))

        # Input projection
        self.in_proj = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Local detail branch
        self.local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Multi-scale high-frequency fusion
        self.high_fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Spatial high-frequency mask
        self.spatial_mask = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Channel high-frequency mask
        self.channel_mask = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Background/noise-aware gate
        # It learns which high-frequency responses are useful instead of enhancing all high-frequency noise.
        self.noise_gate = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Fuse local feature + useful high-frequency feature
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
        )

        self.shortcut = (
            nn.Identity()
            if c1 == c2
            else nn.Conv2d(c1, c2, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        feat = self.in_proj(x)
        local = self.local(feat)

        # Multi-scale low-frequency background estimation
        bg3 = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
        bg5 = F.avg_pool2d(feat, kernel_size=5, stride=1, padding=2)
        bg7 = F.avg_pool2d(feat, kernel_size=7, stride=1, padding=3)

        # High-frequency responses
        high3 = feat - bg3
        high5 = feat - bg5
        high7 = feat - bg7

        high = self.high_fuse(torch.cat([high3, high5, high7], dim=1))

        # Use absolute high-frequency response to estimate mask weights
        high_abs = torch.abs(high)

        s_mask = self.spatial_mask(high_abs)
        c_mask = self.channel_mask(high_abs)

        # Noise-aware high-frequency selection
        noise_gate = self.noise_gate(torch.cat([local, high_abs], dim=1))

        gain = torch.clamp(self.mask_gain, 0.0, 1.0)

        # Spatial + channel high-frequency enhancement
        useful_high = high * (1.0 + gain * s_mask) * (1.0 + gain * c_mask)

        # Suppress unreliable high-frequency background noise
        useful_high = useful_high * noise_gate

        fused = self.fuse(torch.cat([local, useful_high], dim=1))

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = local + beta * fused
        out = self.out_proj(out)

        return self.act(out + self.shortcut(x))