# Ultralytics YOLO
# P2-SFRM+: stronger shallow-feature self-reconstruction module
# Recommended position: Neck P2 -> P2SFRMPlus -> OverLoCK-v2

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1):
        super().__init__()
        if p is None:
            p = ((k - 1) * d) // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ConvBN(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1):
        super().__init__()
        if p is None:
            p = ((k - 1) * d) // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, dilation=d, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x):
        return self.bn(self.conv(x))


class MultiScaleDWRefine(nn.Module):
    """Expanded multi-scale depthwise detail extractor."""
    def __init__(self, c, expand=2.0):
        super().__init__()
        hidden = max(c, int(round(c * float(expand))))
        self.expand = ConvBNAct(c, hidden, k=1)
        self.dw3 = ConvBNAct(hidden, hidden, k=3, g=hidden)
        self.dw5 = ConvBNAct(hidden, hidden, k=5, g=hidden)
        self.dwd2 = ConvBNAct(hidden, hidden, k=3, g=hidden, d=2)
        self.fuse = ConvBN(hidden * 3, c, k=1)

        # Near-identity initialization for the whole residual module.
        # Small BN scale is more reliable than only shrinking conv weights.
        nn.init.constant_(self.fuse.bn.weight, 1e-3)
        nn.init.constant_(self.fuse.bn.bias, 0.0)

    def forward(self, x):
        z = self.expand(x)
        return self.fuse(torch.cat([self.dw3(z), self.dw5(z), self.dwd2(z)], dim=1))


class P2SFRMPlus(nn.Module):
    """
    Stronger P2 shallow-feature reconstruction module.

    Args:
        c1: input/output channels (auto inserted by parse_model)
        scale: degradation/reconstruction scale, normally 2
        alpha_init: initial per-channel residual strength
        reduction: channel-gate reduction ratio
        expand: expansion ratio of multi-scale detail refinement

    Input/Output: [B, C, H, W] -> [B, C, H, W]
    """
    def __init__(self, c1, scale=2, alpha_init=0.10, reduction=8, expand=2.0):
        super().__init__()
        self.c1 = int(c1)
        self.scale = int(scale)
        if self.scale < 2:
            raise ValueError(f"scale must be >= 2, got {self.scale}")
        if reduction < 1:
            raise ValueError(f"reduction must be >= 1, got {reduction}")

        c = self.c1
        gate_hidden = max(16, c // int(reduction))

        # 1) Dual degradation: stable average pooling + learnable local downsampling.
        self.avg_down = nn.AvgPool2d(self.scale, self.scale)
        self.learned_down_dw = ConvBNAct(c, c, k=3, s=self.scale, g=c)
        self.learned_down_pw = ConvBNAct(c, c, k=1)
        self.down_fuse = ConvBNAct(c * 2, c, k=1)

        # Low-resolution context is cheap and enlarges effective receptive field.
        self.low_context = nn.Sequential(
            ConvBNAct(c, c, k=3, g=c),
            ConvBNAct(c, c, k=3, g=c, d=2),
            ConvBNAct(c, c, k=1),
        )

        # 2) Dual reconstruction.
        # PixelShuffle path preserves sub-pixel reconstruction capacity.
        self.ps_expand = ConvBNAct(c, c * self.scale * self.scale, k=1)
        self.pixel_shuffle = nn.PixelShuffle(self.scale)
        self.ps_refine = nn.Sequential(
            ConvBNAct(c, c, k=3, g=c),
            ConvBNAct(c, c, k=1),
        )

        # Interpolation path is smoother and reduces reliance on one upsampling mechanism.
        self.interp_refine = nn.Sequential(
            ConvBNAct(c, c, k=3, g=c),
            ConvBNAct(c, c, k=1),
        )

        self.recon_fuse = nn.Sequential(
            ConvBNAct(c * 2, c, k=1),
            ConvBNAct(c, c, k=3, g=c),
            ConvBN(c, c, k=1),
        )

        # 3) Reconstruction-detail cue.
        # signed residual: direction of correction
        # abs residual: reconstruction uncertainty
        # high-pass: explicit tiny/local detail cue
        self.cue_proj = nn.Sequential(
            ConvBNAct(c * 3, c, k=1),
            ConvBNAct(c, c, k=3, g=c),
        )

        # 4) Stronger multi-scale detail refinement.
        self.detail_refine = MultiScaleDWRefine(c, expand=expand)

        # 5a) Spatial gate.
        self.spatial_gate = nn.Sequential(
            ConvBNAct(c, gate_hidden, k=1),
            ConvBNAct(gate_hidden, gate_hidden, k=5, g=gate_hidden),
            nn.Conv2d(gate_hidden, 1, 1, 1, 0, bias=True),
        )
        nn.init.zeros_(self.spatial_gate[-1].weight)
        nn.init.zeros_(self.spatial_gate[-1].bias)

        # 5b) Channel gate from reconstruction uncertainty + high-frequency energy.
        self.channel_mlp = nn.Sequential(
            nn.Conv2d(c, gate_hidden, 1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_hidden, c, 1, bias=True),
        )
        nn.init.normal_(self.channel_mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.channel_mlp[-1].bias)

        # 6) Per-channel residual strength instead of one global scalar.
        alpha_init = min(max(float(alpha_init), 1e-4), 1.0 - 1e-4)
        alpha_logit = math.log(alpha_init / (1.0 - alpha_init))
        self.alpha_logit = nn.Parameter(torch.full((1, c, 1, 1), alpha_logit))

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f"P2SFRMPlus expects [B,C,H,W], got {tuple(x.shape)}")

        h, w = x.shape[-2:]

        # Dual degradation.
        x_avg = self.avg_down(x)
        x_learn = self.learned_down_pw(self.learned_down_dw(x))
        if x_learn.shape[-2:] != x_avg.shape[-2:]:
            x_learn = F.interpolate(x_learn, size=x_avg.shape[-2:], mode="bilinear", align_corners=False)
        x_low = self.down_fuse(torch.cat([x_avg, x_learn], dim=1))
        x_low = self.low_context(x_low)

        # PixelShuffle reconstruction.
        x_ps = self.pixel_shuffle(self.ps_expand(x_low))
        x_ps = self.ps_refine(x_ps)
        if x_ps.shape[-2:] != (h, w):
            x_ps = F.interpolate(x_ps, size=(h, w), mode="bilinear", align_corners=False)

        # Smooth interpolation reconstruction.
        x_interp = F.interpolate(x_low, size=(h, w), mode="bilinear", align_corners=False)
        x_interp = self.interp_refine(x_interp)

        x_rec = self.recon_fuse(torch.cat([x_ps, x_interp], dim=1))

        # Reconstruction discrepancy + explicit high-frequency cue.
        residual = x - x_rec
        abs_residual = residual.abs()
        highpass = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

        cue = self.cue_proj(torch.cat([residual, abs_residual, highpass], dim=1))
        detail = self.detail_refine(cue)

        # Spatial attention.
        g_spatial = torch.sigmoid(self.spatial_gate(cue))

        # Channel attention: combine average and max uncertainty descriptors.
        uncertainty = abs_residual + highpass.abs()
        avg_desc = F.adaptive_avg_pool2d(uncertainty, 1)
        max_desc = F.adaptive_max_pool2d(uncertainty, 1)
        g_channel = torch.sigmoid(self.channel_mlp(avg_desc) + self.channel_mlp(max_desc))

        alpha = torch.sigmoid(self.alpha_logit)
        out = x + alpha * g_spatial * g_channel * detail
        return out
