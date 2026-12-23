# Ultralytics YOLO 🚀
# P2-GDUA: P2-Guided Dynamic Upsampling Alignment
#
# Main idea:
#   Use shallow Backbone_P2 detail guidance to predict dynamic sampling offsets
#   for P3 -> P2 upsampling.
#
# Difference from original DySample:
#   Original DySample predicts offset only from high-level feature.
#   P2-GDUA predicts offset from:
#       P3 semantic feature
#       + downsampled Backbone_P2 detail feature
#       + P2 local difference detail
#
# Recommended position:
#   Replace P3 -> P2 nearest upsample.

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


class P2GuidedDySample(nn.Module):
    """
    P2-Guided Dynamic Upsampling Alignment.

    Args:
        c_high: channels of high-level input feature, inserted by parse_model.
                For your model, this is neck P3 channels, usually 256.
        c_low: channels of low-level guidance feature, inserted by parse_model.
               For your model, this is Backbone_P2 channels, usually 256.
        scale: upsampling scale factor, usually 2.
        style: keep 'lp' for compatibility with DySample naming.
               This implementation uses lp-style sampling.
        groups: sampling groups.
        alpha_init: initial dynamic residual strength.
                    output = nearest + alpha * (dynamic - nearest)
        guide_ratio: channel compression ratio for P2 guidance branch.
    """

    def __init__(
        self,
        c_high,
        c_low,
        scale=2,
        style="lp",
        groups=4,
        alpha_init=0.5,
        guide_ratio=0.5,
    ):
        super().__init__()

        self.c_high = int(c_high)
        self.c_low = int(c_low)
        self.scale = int(scale)
        self.style = str(style)
        self.groups = int(groups)

        assert self.style == "lp", "P2GuidedDySample currently supports style='lp' only."
        assert self.c_high % self.groups == 0, (
            f"c_high={self.c_high} must be divisible by groups={self.groups}."
        )

        guide_c = max(32, int(self.c_high * float(guide_ratio)))

        # Project Backbone_P2 to a compact guidance feature.
        self.p2_proj = ConvBNAct(self.c_low, guide_c, k=1, s=1)

        # Fuse P3 semantic feature + P2 low-level guidance + P2 detail guidance.
        # input channels = c_high + guide_c + guide_c
        self.guide_fuse = nn.Sequential(
            ConvBNAct(self.c_high + 2 * guide_c, self.c_high, k=1, s=1),
            ConvBNAct(self.c_high, self.c_high, k=3, s=1, g=self.c_high),
            ConvBNAct(self.c_high, self.c_high, k=1, s=1),
        )

        # Offset prediction.
        # Each group predicts scale^2 sampling points, each with x/y offset.
        offset_channels = 2 * self.groups * (self.scale ** 2)

        self.offset = nn.Conv2d(self.c_high, offset_channels, kernel_size=1, stride=1, padding=0)
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)

        # Initial regular sampling positions.
        self.register_buffer("init_pos", self._init_pos(), persistent=False)

        # Dynamic residual strength alpha in (0, 1).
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

        # coords: [2, H, W]
        coords = torch.stack(torch.meshgrid(coords_w, coords_h, indexing="ij")).transpose(1, 2)
        coords = coords.unsqueeze(1).unsqueeze(0)  # [1, 2, 1, H, W]

        normalizer = torch.tensor([w, h], dtype=x.dtype, device=x.device).view(1, 2, 1, 1, 1)

        # Normalize coordinates to [-1, 1]
        coords = 2.0 * (coords + offset) / normalizer - 1.0

        # Pixel shuffle offsets to high-resolution sampling grid.
        # [B, 2*groups, scale*H, scale*W]
        coords = F.pixel_shuffle(coords.view(b, -1, h, w), self.scale)

        # [B, groups, scale*H, scale*W, 2]
        coords = coords.view(b, 2, -1, self.scale * h, self.scale * w)
        coords = coords.permute(0, 2, 3, 4, 1).contiguous()

        # [B*groups, scale*H, scale*W, 2]
        coords = coords.flatten(0, 1)

        # Group-wise sampling.
        x = x.reshape(b * self.groups, -1, h, w)

        out = F.grid_sample(
            x,
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )

        out = out.view(b, -1, self.scale * h, self.scale * w)
        return out

    def forward(self, inputs):
        """
        Args:
            inputs: [x_high, x_low]
                x_high: neck P3 feature,       [B, C_high, H, W]
                x_low:  Backbone_P2 feature,   [B, C_low, 2H, 2W]

        Return:
            aligned upsampled P3 feature,      [B, C_high, 2H, 2W]
        """
        x_high, x_low = inputs

        b, c, h, w = x_high.shape

        # Downsample Backbone_P2 to P3 scale.
        # Use adaptive pooling to avoid size mismatch.
        x_low_down = F.adaptive_avg_pool2d(x_low, output_size=(h, w))

        # Project low-level guidance.
        p2_guide = self.p2_proj(x_low_down)

        # Local difference detail from P2 guidance.
        # This highlights local tiny-object edges / texture changes.
        p2_smooth = F.avg_pool2d(p2_guide, kernel_size=3, stride=1, padding=1)
        p2_detail = p2_guide - p2_smooth

        # Fuse P3 semantic feature and P2 detail guidance to predict offsets.
        guide = torch.cat([x_high, p2_guide, p2_detail], dim=1)
        guide_feat = self.guide_fuse(guide)

        # Offset prediction with initial regular positions.
        offset = self.offset(guide_feat) * 0.25 + self.init_pos

        # Dynamic upsampling.
        dynamic = self._sample(x_high, offset)

        # Stable nearest upsampling baseline.
        nearest = F.interpolate(x_high, scale_factor=self.scale, mode="nearest")

        # Learnable residual correction.
        alpha = torch.sigmoid(self.alpha_logit)
        out = nearest + alpha * (dynamic - nearest)

        return out