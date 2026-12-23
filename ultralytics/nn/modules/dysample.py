# Ultralytics YOLO 🚀
# DySample: lightweight dynamic upsampling module
# Recommended usage in your model:
# replace P3->P2 nn.Upsample with DySample.

import torch
import torch.nn as nn
import torch.nn.functional as F


class DySample(nn.Module):
    """
    DySample dynamic upsampling.

    Args:
        c1: input channels, inserted by parse_model.
        scale: upsampling scale factor, usually 2.
        style: 'lp' or 'pl'.
               'lp' is recommended for YOLO neck replacement.
        groups: sampling groups.
        dyscope: whether to use dynamic scope.
    """

    def __init__(self, c1, scale=2, style="lp", groups=4, dyscope=False):
        super().__init__()

        self.scale = int(scale)
        self.style = str(style)
        self.groups = int(groups)
        self.dyscope = bool(dyscope)

        assert self.style in ["lp", "pl"], "DySample style must be 'lp' or 'pl'."
        assert c1 % self.groups == 0, f"c1={c1} must be divisible by groups={groups}."

        if self.style == "pl":
            assert c1 % (self.scale ** 2) == 0, (
                f"For style='pl', c1={c1} must be divisible by scale^2={self.scale ** 2}."
            )
            offset_channels = 2 * self.groups
            conv_channels = c1 // (self.scale ** 2)
        else:
            offset_channels = 2 * self.groups * (self.scale ** 2)
            conv_channels = c1

        self.offset = nn.Conv2d(conv_channels, offset_channels, kernel_size=1)
        nn.init.normal_(self.offset.weight, mean=0.0, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)

        if self.dyscope:
            self.scope = nn.Conv2d(conv_channels, offset_channels, kernel_size=1)
            nn.init.constant_(self.scope.weight, 0.0)
            nn.init.constant_(self.scope.bias, 0.0)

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

    def sample(self, x, offset):
        """
        Dynamic sampling by grid_sample.

        x:      [B, C, H, W]
        offset: [B, 2 * groups * scale^2, H, W]
        """
        B, _, H, W = offset.shape

        # [B, 2, groups * scale^2, H, W]
        offset = offset.view(B, 2, -1, H, W)

        coords_h = torch.arange(H, dtype=x.dtype, device=x.device) + 0.5
        coords_w = torch.arange(W, dtype=x.dtype, device=x.device) + 0.5

        # coords: [2, H, W], first channel is x, second channel is y
        coords = torch.stack(torch.meshgrid(coords_w, coords_h, indexing="ij")).transpose(1, 2)
        coords = coords.unsqueeze(1).unsqueeze(0)  # [1, 2, 1, H, W]

        normalizer = torch.tensor(
            [W, H],
            dtype=x.dtype,
            device=x.device,
        ).view(1, 2, 1, 1, 1)

        # normalize to [-1, 1]
        coords = 2.0 * (coords + offset) / normalizer - 1.0

        # [B, 2 * groups, scale*H, scale*W]
        coords = F.pixel_shuffle(coords.view(B, -1, H, W), self.scale)

        # [B, groups, scale*H, scale*W, 2]
        coords = coords.view(B, 2, -1, self.scale * H, self.scale * W)
        coords = coords.permute(0, 2, 3, 4, 1).contiguous()

        # [B*groups, scale*H, scale*W, 2]
        coords = coords.flatten(0, 1)

        # group-wise sampling
        x = x.reshape(B * self.groups, -1, H, W)

        out = F.grid_sample(
            x,
            coords,
            mode="bilinear",
            align_corners=False,
            padding_mode="border",
        )

        # [B, C, scale*H, scale*W]
        out = out.view(B, -1, self.scale * H, self.scale * W)
        return out

    def forward_lp(self, x):
        if self.dyscope:
            offset = self.offset(x) * self.scope(x).sigmoid() * 0.5 + self.init_pos
        else:
            offset = self.offset(x) * 0.25 + self.init_pos

        return self.sample(x, offset)

    def forward_pl(self, x):
        x_ = F.pixel_shuffle(x, self.scale)

        if self.dyscope:
            offset = self.offset(x_) * self.scope(x_).sigmoid() * 0.5
            offset = F.pixel_unshuffle(offset, self.scale) + self.init_pos
        else:
            offset = self.offset(x_) * 0.25
            offset = F.pixel_unshuffle(offset, self.scale) + self.init_pos

        return self.sample(x, offset)

    def forward(self, x):
        if self.style == "pl":
            return self.forward_pl(x)
        return self.forward_lp(x)