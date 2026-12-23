# Ultralytics YOLO 🚀
# P2BackboneWTConvHFE: backbone-level WTConv-inspired high-frequency enhancement for P2

import torch
import torch.nn as nn
import torch.nn.functional as F


class P2BackboneWTConvHFE(nn.Module):
    """
    P2BackboneWTConvHFE.

    WTConv-HFE lite for YOLO11 backbone P2 feature.

    Recommended position:
        backbone layer 2 后面，P2 下采样到 P3 之前。

    Input:
        x: P2 backbone feature, [B, c1, H, W]

    Output:
        enhanced P2 feature, [B, c2, H, W]

    Core idea:
        1. Spatial high-pass branch:
           uses avg3 / avg5 smoothing to estimate low-frequency background,
           then extracts high-frequency tiny details.

        2. Wavelet high-frequency branch:
           uses fixed Haar DWT to extract LH / HL / HH high-frequency components.

        3. Background-suppressed high-frequency gating:
           uses spatial mask + channel mask + noise gate to avoid enhancing all background edges.

        4. Conservative residual:
           keeps the module stable in early backbone.
    """

    def __init__(
        self,
        c1,
        c2,
        e=0.5,
        beta=0.20,
        hf_gain=0.25,
        wt_gain=0.10,
    ):
        super().__init__()

        c_mid = max(32, int(c2 * e))
        hidden = max(16, c_mid // 4)

        self.beta = nn.Parameter(torch.tensor(float(beta)))
        self.hf_gain = nn.Parameter(torch.tensor(float(hf_gain)))
        self.wt_gain = nn.Parameter(torch.tensor(float(wt_gain)))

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

        # Spatial high-frequency branch: no resolution change
        self.spatial_high_fuse = nn.Sequential(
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

        # Wavelet high-frequency branch
        self.wavelet_high_fuse = nn.Sequential(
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

        # Spatial mask for useful high-frequency regions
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

        # Channel mask for useful high-frequency channels
        self.channel_mask = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Noise-aware gate
        self.noise_gate = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Fuse local feature and useful high-frequency feature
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
            else nn.Sequential(
                nn.Conv2d(c1, c2, 1, 1, 0, bias=False),
                nn.BatchNorm2d(c2),
            )
        )

        self.act = nn.SiLU(inplace=True)

        # Fixed Haar filters: LL, LH, HL, HH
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
            ll, lh, hl, hh: each [B, C, H/2, W/2]
        """
        b, c, h, w = x.shape

        pad_h = h % 2
        pad_w = w % 2

        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        weight = self.haar_filter.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)

        y = F.conv2d(x, weight, stride=2, padding=0, groups=c)
        y = y.view(b, c, 4, y.shape[-2], y.shape[-1])

        ll = y[:, :, 0]
        lh = y[:, :, 1]
        hl = y[:, :, 2]
        hh = y[:, :, 3]

        return ll, lh, hl, hh

    def forward(self, x):
        feat = self.in_proj(x)
        local = self.local(feat)

        # -------------------------
        # Spatial high-frequency branch
        # -------------------------
        bg3 = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
        bg5 = F.avg_pool2d(feat, kernel_size=5, stride=1, padding=2)

        high3 = feat - bg3
        high5 = feat - bg5
        high_diff = high3 - high5

        spatial_high = self.spatial_high_fuse(
            torch.cat([high3, high5, high_diff], dim=1)
        )

        # -------------------------
        # Wavelet high-frequency branch
        # -------------------------
        _, lh, hl, hh = self.haar_dwt(feat)

        wavelet_high = self.wavelet_high_fuse(torch.cat([lh, hl, hh], dim=1))

        if wavelet_high.shape[-2:] != feat.shape[-2:]:
            wavelet_high = F.interpolate(
                wavelet_high,
                size=feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        wt_gain = torch.clamp(self.wt_gain, 0.0, 0.5)

        high = spatial_high + wt_gain * wavelet_high

        # -------------------------
        # Background-suppressed high-frequency gating
        # -------------------------
        high_abs = torch.abs(high)

        s_mask = self.spatial_mask(high_abs)
        c_mask = self.channel_mask(high_abs)

        noise = self.noise_gate(torch.cat([local, high_abs], dim=1))

        hf_gain = torch.clamp(self.hf_gain, 0.0, 1.0)

        useful_high = high * (1.0 + hf_gain * s_mask) * (1.0 + hf_gain * c_mask)
        useful_high = useful_high * noise

        refined = self.fuse(torch.cat([local, useful_high], dim=1))

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = local + beta * refined
        out = self.out_proj(out)

        return self.act(out + self.shortcut(x))