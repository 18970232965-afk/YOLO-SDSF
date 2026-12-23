# Ultralytics YOLO 🚀
# P2TinyRefine: P2-specific tiny-object detail refinement branch

import torch
import torch.nn as nn
import torch.nn.functional as F


class P2TinyRefine(nn.Module):
    """
    P2-specific tiny-object detail refinement.

    This module is designed to refine the enhanced P2 feature only for the P2
    detection head. It should NOT be used as the feature for the following
    PAN downsampling path.

    Input:
        x: enhanced P2 feature, [B, c1, H, W]

    Output:
        refined P2 feature, [B, c2, H, W]

    Design:
        - Local branch keeps stable P2 representation.
        - Difference branch extracts tiny-object high-frequency details.
        - Saliency branch softly enhances tiny details.
        - Residual output avoids over-suppression.
    """

    def __init__(self, c1, c2, e=0.5, beta=0.3):
        super().__init__()

        c_mid = max(32, int(c2 * e))
        hidden = max(16, c_mid // 4)

        # Stable projection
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

        # Difference / high-frequency detail branch
        self.detail_mix = nn.Sequential(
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

        # Tiny-object saliency from high-frequency responses
        self.saliency = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Learnable residual detail strength
        self.beta = nn.Parameter(torch.tensor(float(beta)))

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

        # Difference maps: tiny objects often appear as local high-frequency changes
        avg3 = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
        avg5 = F.avg_pool2d(feat, kernel_size=5, stride=1, padding=2)

        diff3 = feat - avg3
        diff5 = feat - avg5

        detail = self.detail_mix(torch.cat([local, diff3, diff5], dim=1))

        # Soft tiny saliency. Do not hard-mask the feature.
        sal = self.saliency(torch.cat([diff3, diff5], dim=1))

        # Mildly enhance detail in tiny-object-sensitive regions
        detail = detail * (1.0 + 0.3 * sal)

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = local + beta * detail
        out = self.out_proj(out)

        return self.act(out + self.shortcut(x))