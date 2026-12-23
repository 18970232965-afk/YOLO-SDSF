# Ultralytics YOLO 🚀
# ScopedDySample / TSDU: Tiny-object Scoped Dynamic Upsampling
#
# Independent dynamic upsampling module.
# It does NOT use P2 guidance.
# It does NOT depend on OverLoCK-v2.
#
# Difference from original DySample:
#   Original:
#       offset = Conv(P3) * 0.25 + init_pos
#
#   ScopedDySample:
#       scope = Sigmoid(ScopeBranch(P3))
#       offset_scale = min_offset + scope_range * scope
#       offset = Conv(P3) * offset_scale + init_pos
#
# Recommended position:
#   Replace P3 -> P2 nearest upsampling.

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


class ScopedDySample(nn.Module):
    """
    ScopedDySample / TSDU.

    Args:
        c1: input channels, inserted by parse_model.
        scale: upsampling scale factor, usually 2.
        style: only supports 'lp' now.
        groups: sampling groups.
        min_offset: minimum offset scale.
        scope_range: dynamic offset scale range.

    Default:
        min_offset = 0.15
        scope_range = 0.20

    Since scope is initialized around 0.5:
        initial offset scale = 0.15 + 0.20 * 0.5 = 0.25

    So the initial behavior is close to original DySample.
    During training, the model can adapt offset scale between:
        0.15 and 0.35
    """

    def __init__(
        self,
        c1,
        scale=2,
        style="lp",
        groups=4,
        min_offset=0.15,
        scope_range=0.20,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.scale = int(scale)
        self.style = str(style)
        self.groups = int(groups)
        self.min_offset = float(min_offset)
        self.scope_range = float(scope_range)

        assert self.style == "lp", "ScopedDySample currently supports style='lp' only."
        assert self.c1 % self.groups == 0, (
            f"c1={self.c1} must be divisible by groups={self.groups}."
        )

        # Offset branch.
        offset_channels = 2 * self.groups * (self.scale ** 2)

        self.offset = nn.Conv2d(
            self.c1,
            offset_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)

        # Scope branch.
        # It predicts a spatial scale map for offset magnitude.
        # Shape: [B, 1, H, W]
        hidden = max(16, self.c1 // 4)

        self.scope = nn.Sequential(
            ConvBNAct(self.c1, hidden, k=1, s=1),
            ConvBNAct(hidden, hidden, k=3, s=1, g=hidden),
            nn.Conv2d(hidden, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        # Initialize scope close to 0.5.
        # Then initial offset scale is close to original DySample scale 0.25.
        nn.init.constant_(self.scope[-2].weight, 0.0)
        nn.init.constant_(self.scope[-2].bias, 0.0)

        # Initial regular sampling grid.
        self.register_buffer("init_pos", self._init_pos(), persistent=False)

    def _init_pos(self):
        """Initial relative sampling positions."""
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

        coords = torch.stack(torch.meshgrid(coords_w, coords_h, indexing="ij")).transpose(1, 2)
        coords = coords.unsqueeze(1).unsqueeze(0)  # [1, 2, 1, H, W]

        normalizer = torch.tensor(
            [w, h],
            dtype=x.dtype,
            device=x.device,
        ).view(1, 2, 1, 1, 1)

        # Normalize to [-1, 1]
        coords = 2.0 * (coords + offset) / normalizer - 1.0

        # Pixel shuffle to high-resolution sampling grid.
        # [B, 2 * groups, scale*H, scale*W]
        coords = F.pixel_shuffle(coords.view(b, -1, h, w), self.scale)

        # [B, groups, scale*H, scale*W, 2]
        coords = coords.view(b, 2, -1, self.scale * h, self.scale * w)
        coords = coords.permute(0, 2, 3, 4, 1).contiguous()

        # [B * groups, scale*H, scale*W, 2]
        coords = coords.flatten(0, 1)

        # Group-wise sampling.
        x_grouped = x.reshape(b * self.groups, -1, h, w)

        out = F.grid_sample(
            x_grouped,
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )

        # [B, C, scale*H, scale*W]
        out = out.view(b, -1, self.scale * h, self.scale * w)

        return out

    def forward(self, x):
        """
        Args:
            x: P3 feature, [B, C, H, W]

        Return:
            upsampled feature, [B, C, scale*H, scale*W]
        """
        raw_offset = self.offset(x)

        # Spatial scope map: [B, 1, H, W]
        scope = self.scope(x)

        # Adaptive offset scale.
        # Initial value is close to 0.25.
        offset_scale = self.min_offset + self.scope_range * scope

        # Broadcast offset_scale to all offset channels.
        offset = raw_offset * offset_scale + self.init_pos

        out = self._sample(x, offset)

        return out