# Ultralytics YOLO 🚀
# P2-TFE: P2 Tile-aware Feature Enhancement
# P2 分块感知浅层特征增强模块
#
# Recommended use:
#   enhance Backbone_P2 before P2-MSF fusion.
#
# Idea:
#   1. Split shallow P2 feature into local tiles.
#   2. Enhance local tiny-object details inside each tile.
#   3. Suppress weak/background high-frequency responses.
#   4. Stitch tiles back to the original feature map.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBN(nn.Module):
    """Conv + BN, no activation."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x):
        return self.bn(self.conv(x))


class CBR(nn.Module):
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


class P2TileFeatureEnhance(nn.Module):
    """
    P2-TFE: P2 Tile-aware Feature Enhancement.

    This module is designed for shallow P2 feature enhancement.

    Args:
        c1: input channels, inserted by parse_model.
        c2: output channels.
        tiles: number of tiles along each spatial dimension.
               tiles=4 means split feature into 4x4 local regions.
        alpha_init: initial residual enhancement strength.
        bg_suppress: suppression strength for low-saliency high-frequency responses.
        e: hidden expansion ratio for saliency branch.
    """

    def __init__(self, c1, c2, tiles=4, alpha_init=0.25, bg_suppress=0.20, e=0.5):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.tiles = int(tiles)
        self.bg_suppress = float(bg_suppress)

        assert self.tiles >= 1, "tiles must be >= 1"

        # Align channels if needed.
        self.proj = CBR(c1, c2, k=1, s=1) if c1 != c2 else nn.Identity()

        # Local branch inside each tile.
        self.local = nn.Sequential(
            CBR(c2, c2, k=3, s=1, g=c2),
            CBR(c2, c2, k=1, s=1),
        )

        # Difference / high-frequency branch.
        self.detail_mix = nn.Sequential(
            CBR(c2 * 2, c2, k=1, s=1),
            CBR(c2, c2, k=3, s=1, g=c2),
            ConvBN(c2, c2, k=1, s=1),
        )

        hidden = max(16, int(c2 * e * 0.25))

        # Saliency branch: predict where tiny-object-like local responses exist.
        self.saliency = nn.Sequential(
            CBR(c2 * 2, hidden, k=1, s=1),
            nn.Conv2d(hidden, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        # Output projection for tile-level refinement.
        self.out_proj = ConvBN(c2, c2, k=1, s=1)

        # Learnable residual strength alpha in (0, 1).
        alpha_init = float(alpha_init)
        alpha_init = min(max(alpha_init, 1e-4), 1.0 - 1e-4)
        alpha_logit = math.log(alpha_init / (1.0 - alpha_init))
        self.alpha_logit = nn.Parameter(torch.tensor(alpha_logit, dtype=torch.float32))

        self.act = nn.SiLU(inplace=True)

    def _pad_to_tiles(self, x):
        """Pad H/W so they are divisible by tiles."""
        b, c, h, w = x.shape

        pad_h = (self.tiles - h % self.tiles) % self.tiles
        pad_w = (self.tiles - w % self.tiles) % self.tiles

        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        return x, h, w

    def _split_tiles(self, x):
        """
        Split feature into tiles.

        Input:
            x: [B, C, H, W]
        Output:
            tiles_x: [B * tiles * tiles, C, tile_h, tile_w]
        """
        b, c, h, w = x.shape
        t = self.tiles

        tile_h = h // t
        tile_w = w // t

        # [B, C, T, tile_h, T, tile_w]
        x = x.view(b, c, t, tile_h, t, tile_w)

        # [B, T, T, C, tile_h, tile_w]
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()

        # [B*T*T, C, tile_h, tile_w]
        x = x.view(b * t * t, c, tile_h, tile_w)

        return x, b, c, h, w, tile_h, tile_w

    def _merge_tiles(self, tiles_x, b, c, h, w, tile_h, tile_w):
        """
        Merge tiles back.

        Input:
            tiles_x: [B * tiles * tiles, C, tile_h, tile_w]
        Output:
            x: [B, C, H, W]
        """
        t = self.tiles

        # [B, T, T, C, tile_h, tile_w]
        x = tiles_x.view(b, t, t, c, tile_h, tile_w)

        # [B, C, T, tile_h, T, tile_w]
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()

        # [B, C, H, W]
        x = x.view(b, c, h, w)

        return x

    def forward(self, x):
        """
        x: shallow P2 feature, usually Backbone_P2.
           Shape: [B, C, H, W], e.g. [B, 256, 160, 160]
        """
        x = self.proj(x)
        shortcut = x

        # Pad if H/W cannot be divided by tiles.
        x_pad, ori_h, ori_w = self._pad_to_tiles(x)

        # Split into local tiles.
        xt, b, c, h, w, tile_h, tile_w = self._split_tiles(x_pad)

        # Local representation inside each tile.
        local = self.local(xt)

        # Local average = local smooth background.
        avg3 = F.avg_pool2d(xt, kernel_size=3, stride=1, padding=1)
        avg5 = F.avg_pool2d(xt, kernel_size=5, stride=1, padding=2)

        # Difference = local high-frequency response.
        diff3 = xt - avg3
        diff5 = xt - avg5

        diff = torch.cat([diff3, diff5], dim=1)

        # Tiny-object detail response.
        detail = self.detail_mix(diff)

        # Saliency map: where local tiny-object-like responses are stronger.
        sal = self.saliency(diff)

        # alpha controls the whole refinement strength.
        alpha = torch.sigmoid(self.alpha_logit)

        # Enhance high-saliency details, suppress low-saliency background details.
        # sal close to 1: enhance detail
        # sal close to 0: suppress weak/background high-frequency response
        detail_adj = sal * detail - self.bg_suppress * (1.0 - sal) * detail

        # Tile-level residual refinement.
        refine = self.out_proj(local + detail_adj)

        yt = self.act(xt + alpha * refine)

        # Merge tiles back.
        y_pad = self._merge_tiles(yt, b, c, h, w, tile_h, tile_w)

        # Crop padding.
        y = y_pad[:, :, :ori_h, :ori_w]

        # Extra safety residual with original full feature.
        # This keeps shallow P2 stable.
        out = self.act(shortcut + alpha * (y - shortcut))

        return out