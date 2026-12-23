# Ultralytics YOLO 🚀
# FreqDySample-Lite: Frequency-aware Dynamic Upsampling
#
# Idea:
#   Original DySample:
#       offset = Conv(P3)
#       output = grid_sample(P3, offset)
#
#   FreqDySample-Lite:
#       P3_smooth = LowPass(P3)
#       offset = Conv(P3_smooth)
#       output = grid_sample(P3, offset)
#
# Difference:
#   The dynamic sampling still acts on original P3.
#   Only the offset prediction is stabilized by a low-pass P3 feature.
#
# Recommended position:
#   Replace P3 -> P2 nearest upsampling.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class FreqDySampleLite(nn.Module):
    """
    Frequency-aware DySample Lite.

    Args:
        c1: input channels, inserted by parse_model.
        scale: upsampling scale factor, usually 2.
        style: keep 'lp' for compatibility.
        groups: sampling groups.
        smooth_kernel: low-pass kernel size for offset prediction.
        smooth_init: initial strength of low-pass feature.
                     0.0 = original P3
                     1.0 = fully smoothed P3
                     0.5 = balanced
        offset_scale: offset magnitude scale.
    """

    def __init__(
        self,
        c1,
        scale=2,
        style="lp",
        groups=4,
        smooth_kernel=3,
        smooth_init=0.5,
        offset_scale=0.25,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.scale = int(scale)
        self.style = str(style)
        self.groups = int(groups)
        self.smooth_kernel = int(smooth_kernel)
        self.offset_scale = float(offset_scale)

        assert self.style == "lp", "FreqDySampleLite currently supports style='lp' only."
        assert self.c1 % self.groups == 0, (
            f"c1={self.c1} must be divisible by groups={self.groups}."
        )
        assert self.smooth_kernel % 2 == 1, "smooth_kernel should be odd, e.g. 3 or 5."

        # Offset branch.
        # Same output shape as DySample:
        # 2 coordinates * groups * scale^2
        offset_channels = 2 * self.groups * (self.scale ** 2)

        self.offset = nn.Conv2d(
            self.c1,
            offset_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # Small initialization, same idea as DySample.
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)

        # Regular initial sampling grid.
        self.register_buffer("init_pos", self._init_pos(), persistent=False)

        # Learnable low-pass strength.
        # smooth_init=0.5 means:
        # x_offset = 0.5 * x + 0.5 * lowpass(x)
        smooth_init = float(smooth_init)
        smooth_init = min(max(smooth_init, 1e-4), 1.0 - 1e-4)
        smooth_logit = math.log(smooth_init / (1.0 - smooth_init))
        self.smooth_logit = nn.Parameter(torch.tensor(smooth_logit, dtype=torch.float32))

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

    def _lowpass(self, x):
        """Simple low-pass smoothing for offset prediction."""
        if self.smooth_kernel <= 1:
            return x

        pad = self.smooth_kernel // 2
        return F.avg_pool2d(
            x,
            kernel_size=self.smooth_kernel,
            stride=1,
            padding=pad,
        )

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

        # Same coordinate style as DySample.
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

        # [B*groups, scale*H, scale*W, 2]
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
        # Low-pass stable feature for offset prediction.
        x_lp = self._lowpass(x)

        # Learnable smoothing strength.
        lam = torch.sigmoid(self.smooth_logit)

        # Offset input:
        # lam close to 0 -> original P3
        # lam close to 1 -> smoothed P3
        x_offset = x + lam * (x_lp - x)

        # Predict offset from frequency-stabilized P3.
        offset = self.offset(x_offset) * self.offset_scale + self.init_pos

        # Sample original P3, not smoothed P3.
        out = self._sample(x, offset)

        return out