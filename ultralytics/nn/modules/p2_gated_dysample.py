# Ultralytics YOLO 🚀
# P2-Gated DySample
#
# Main idea:
#   Use DySample to generate dynamic upsampled P3 feature.
#   Use Backbone_P2 only as a spatial gate to control how much dynamic correction is used.
#
# Difference from P2-GDUA:
#   P2-GDUA:  P2 directly participates in offset prediction. Too noisy.
#   This one: P2 only controls dynamic correction strength. More stable.
#
# Recommended position:
#   Replace P3 -> P2 nearest upsampling.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv + BN + SiLU."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class P2GatedDySample(nn.Module):
    """
    P2-Gated Dynamic Upsampling Alignment.

    Args:
        c_high: channels of high-level feature, inserted by parse_model.
                In your model: neck P3, usually 256.
        c_low: channels of low-level guidance feature, inserted by parse_model.
               In your model: Backbone_P2, usually 256.
        scale: upsampling scale factor, usually 2.
        style: keep 'lp'. This implementation uses lp-style DySample.
        groups: sampling groups.
        alpha_init: initial residual dynamic correction strength.
        gate_ratio: hidden ratio for P2 gate branch.
    """

    def __init__(
        self,
        c_high,
        c_low,
        scale=2,
        style="lp",
        groups=4,
        alpha_init=0.5,
        gate_ratio=0.25,
    ):
        super().__init__()

        self.c_high = int(c_high)
        self.c_low = int(c_low)
        self.scale = int(scale)
        self.style = str(style)
        self.groups = int(groups)

        assert self.style == "lp", "P2GatedDySample currently supports style='lp' only."
        assert self.c_high % self.groups == 0, (
            f"c_high={self.c_high} must be divisible by groups={self.groups}."
        )

        # -------------------------------
        # 1. DySample offset branch
        # Offset is predicted only from P3.
        # This keeps dynamic sampling stable.
        # -------------------------------
        offset_channels = 2 * self.groups * (self.scale ** 2)

        self.offset = nn.Conv2d(
            self.c_high,
            offset_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)

        self.register_buffer("init_pos", self._init_pos(), persistent=False)

        # -------------------------------
        # 2. P2 spatial gate branch
        # P2 does not predict offset.
        # P2 only predicts where dynamic correction should be used.
        # -------------------------------
        gate_c = max(16, int(self.c_low * float(gate_ratio)))

        self.gate = nn.Sequential(
            ConvBNAct(self.c_low, gate_c, k=1, s=1),
            ConvBNAct(gate_c, gate_c, k=3, s=1, g=gate_c),
            nn.Conv2d(gate_c, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        # Start from a mild gate around 0.5.
        # You can change the bias to -0.5 or -1.0 if you want a more conservative start.
        nn.init.constant_(self.gate[-2].weight, 0.0)
        nn.init.constant_(self.gate[-2].bias, 0.0)

        # -------------------------------
        # 3. Learnable alpha
        # out = nearest + alpha * gate * (dynamic - nearest)
        # -------------------------------
        alpha_init = float(alpha_init)
        alpha_init = min(max(alpha_init, 1e-4), 1.0 - 1e-4)
        alpha_logit = math.log(alpha_init / (1.0 - alpha_init))
        self.alpha_logit = nn.Parameter(torch.tensor(alpha_logit, dtype=torch.float32))

    def _init_pos(self):
        """Initial relative positions for regular upsampling grid."""
        h = torch.arange(
            (-self.scale + 1) / 2,
            (self.scale - 1) / 2 + 1,
            dtype=torch.float32,
        ) / self.scale

        # [2, scale, scale]
        grid = torch.stack(torch.meshgrid(h, h, indexing="ij"))

        # [1, 2 * groups * scale^2, 1, 1]
        grid = grid.transpose(1, 2).repeat(1, self.groups, 1)
        return grid.reshape(1, -1, 1, 1)

    def _sample(self, x, offset):
        """
        Dynamic sampling.

        Args:
            x:      [B, C, H, W]
            offset: [B, 2 * groups * scale^2, H, W]

        Return:
            out:    [B, C, scale*H, scale*W]
        """
        b, _, h, w = offset.shape

        # [B, 2, groups * scale^2, H, W]
        offset = offset.view(b, 2, -1, h, w)

        coords_h = torch.arange(h, dtype=x.dtype, device=x.device) + 0.5
        coords_w = torch.arange(w, dtype=x.dtype, device=x.device) + 0.5

        # Keep same coordinate style as DySample implementation.
        coords = torch.stack(torch.meshgrid(coords_w, coords_h, indexing="ij")).transpose(1, 2)
        coords = coords.unsqueeze(1).unsqueeze(0)  # [1, 2, 1, H, W]

        normalizer = torch.tensor([w, h], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)

        # Normalize coordinates to [-1, 1]
        coords = 2.0 * (coords + offset) / normalizer - 1.0

        # Pixel shuffle to high-resolution sampling grid.
        # [B, 2 * groups, scale*H, scale*W]
        coords = F.pixel_shuffle(coords.view(b, -1, h, w), self.scale)

        # [B, groups, scale*H, scale*W, 2]
        coords = coords.view(b, 2, -1, self.scale * h, self.scale * w)
        coords = coords.permute(0, 2, 3, 4, 1).contiguous()

        # [B*groups, scale*H, scale*W, 2]
        coords = coords.flatten(0, 1)

        # Group-wise sampling
        x = x.reshape(b * self.groups, -1, h, w)

        out = F.grid_sample(
            x,
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )

        # [B, C, scale*H, scale*W]
        out = out.view(b, -1, self.scale * h, self.scale * w)

        return out

    def forward(self, inputs):
        """
        Args:
            inputs: [x_high, x_low]

            x_high: neck P3 semantic feature
                    [B, C_high, H, W]

            x_low:  Backbone_P2 shallow feature
                    [B, C_low, scale*H, scale*W]

        Return:
            out: P2-aligned upsampled P3 feature
                 [B, C_high, scale*H, scale*W]
        """
        x_high, x_low = inputs

        # Original DySample-style dynamic upsampling.
        offset = self.offset(x_high) * 0.25 + self.init_pos
        dynamic = self._sample(x_high, offset)

        # Stable nearest upsampling baseline.
        nearest = F.interpolate(x_high, scale_factor=self.scale, mode="nearest")

        # P2 gate at high resolution.
        gate = self.gate(x_low)

        # Safety: ensure gate matches output spatial size.
        if gate.shape[-2:] != dynamic.shape[-2:]:
            gate = F.interpolate(gate, size=dynamic.shape[-2:], mode="bilinear", align_corners=False)

        # Learnable correction strength.
        alpha = torch.sigmoid(self.alpha_logit)

        # P2-gated dynamic residual correction.
        out = nearest + alpha * gate * (dynamic - nearest)

        return out