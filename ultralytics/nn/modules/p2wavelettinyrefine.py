# Ultralytics YOLO 🚀
# P2WaveletTinyRefine: wavelet-guided P2 tiny-object refinement

import torch
import torch.nn as nn
import torch.nn.functional as F


class P2WaveletTinyRefine(nn.Module):
    """
    P2WaveletTinyRefine.

    Designed for the P2 detection branch only.

    Input:
        x: OGCF / OverLoCK enhanced P2 feature, [B, c1, H, W]

    Output:
        refined P2 feature for P2 Detect, [B, c2, H, W]

    Main idea:
        - Use Haar wavelet decomposition to split P2 into low-frequency and high-frequency components.
        - Low-frequency branch preserves object contour and contextual structure.
        - High-frequency branch preserves tiny-object edges and details.
        - Noise-aware gate suppresses background high-frequency noise.
        - Residual refinement avoids over-suppression.
    """

    def __init__(self, c1, c2, e=0.5, beta=0.3):
        super().__init__()

        c_mid = max(32, int(c2 * e))
        hidden = max(16, c_mid // 4)

        # Input projection
        self.in_proj = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Local branch
        self.local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Low-frequency branch: shape/context enhancement
        self.low_branch = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 2, dilation=2, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # High-frequency branch: edge/tiny detail enhancement
        self.high_branch = nn.Sequential(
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

        # Noise-aware gate:
        # Use local + low + high to decide which high-frequency responses are useful.
        self.noise_gate = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Fuse local / low / high
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Learnable refinement strength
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

        # Fixed Haar wavelet filters
        haar = torch.tensor(
            [
                [[0.5, 0.5], [0.5, 0.5]],       # LL
                [[-0.5, -0.5], [0.5, 0.5]],     # LH
                [[-0.5, 0.5], [-0.5, 0.5]],     # HL
                [[0.5, -0.5], [-0.5, 0.5]],     # HH
            ],
            dtype=torch.float32,
        ).unsqueeze(1)  # [4, 1, 2, 2]

        self.register_buffer("haar_filter", haar, persistent=False)

    def haar_dwt(self, x):
        """
        Haar DWT by grouped convolution.

        Input:
            x: [B, C, H, W]

        Output:
            LL, LH, HL, HH: each [B, C, H/2, W/2]
        """
        b, c, h, w = x.shape

        # Pad to even size if needed
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        weight = self.haar_filter.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)
        y = F.conv2d(x, weight, stride=2, padding=0, groups=c)

        # y: [B, 4C, H/2, W/2] -> [B, C, 4, H/2, W/2]
        y = y.view(b, c, 4, y.shape[-2], y.shape[-1])
        ll, lh, hl, hh = y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]

        return ll, lh, hl, hh

    def forward(self, x):
        feat = self.in_proj(x)
        local = self.local(feat)

        # Wavelet decomposition
        ll, lh, hl, hh = self.haar_dwt(feat)

        # Low-frequency context
        low = self.low_branch(ll)

        # High-frequency tiny-object details
        high = self.high_branch(torch.cat([lh, hl, hh], dim=1))

        # Restore to P2 resolution
        target_size = feat.shape[-2:]

        low_up = F.interpolate(
            low,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        high_up = F.interpolate(
            high,
            size=target_size,
            mode="bilinear",
            align_corners=False,
        )

        # Noise-aware high-frequency enhancement
        gate = self.noise_gate(torch.cat([local, low_up, high_up], dim=1))
        high_refined = high_up * (1.0 + 0.3 * gate)

        # Fuse local, low-frequency context, and refined high-frequency details
        refined = self.fuse(torch.cat([local, low_up, high_refined], dim=1))

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = local + beta * refined
        out = self.out_proj(out)

        return self.act(out + self.shortcut(x))