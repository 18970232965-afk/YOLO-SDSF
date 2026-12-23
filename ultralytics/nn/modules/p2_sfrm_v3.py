# Ultralytics YOLO 🚀
# P2-SFRM-v3
#
# Shallow Feature Reconstruction Module v3
#
# Design:
#
#                    Neck P2
#                       |
#            -------------------------
#            |                       |
#      Identity branch          Detail branch
#        128 -> 64C          PixelUnshuffle
#            |                       |
#      learnable gamma          reconstruction
#            |                       |
#            |                  x - x_rec
#            |                       |
#            |                 spatial gate
#            |                       |
#            |              channel-wise alpha
#            |                       |
#            |                  128 -> 32C
#            |                       |
#            ----------- concat -----
#                       |
#                      96C
#
# Recommended YAML:
#
# - [-1, 1, P2SFRMv3, [96, 64, 32, 2, 0.05, 0.70, 8]]
#
# Actual constructor after parse_model:
#
# P2SFRMv3(
#     c1=128,
#     c2=96,
#     identity_channels=64,
#     detail_channels=32,
#     scale=2,
#     detail_alpha_init=0.05,
#     identity_gamma_init=0.70,
#     reduction=8,
# )

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
# Basic layers
# ================================================================

class ConvBNAct(nn.Module):
    """Conv2d + BatchNorm + SiLU."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
    ):
        super().__init__()

        if p is None:
            p = k // 2

        self.conv = nn.Conv2d(
            c1,
            c2,
            kernel_size=k,
            stride=s,
            padding=p,
            groups=g,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ConvBN(nn.Module):
    """Conv2d + BatchNorm, no activation."""

    def __init__(
        self,
        c1: int,
        c2: int,
        k: int = 1,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
    ):
        super().__init__()

        if p is None:
            p = k // 2

        self.conv = nn.Conv2d(
            c1,
            c2,
            kernel_size=k,
            stride=s,
            padding=p,
            groups=g,
            bias=False,
        )

        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x):
        return self.bn(self.conv(x))


# ================================================================
# P2-SFRM-v3
# ================================================================

class P2SFRMv3(nn.Module):
    """
    P2-SFRM-v3.

    Identity-detail decoupled shallow reconstruction module.

    Args:
        c1:
            Input channels.
            Automatically inserted by parse_model().
            Normally 128 for Neck P2.

        c2:
            Total output channels.
            Recommended: 96.

        identity_channels:
            Stable identity branch channels.
            Recommended: 64.

        detail_channels:
            Reconstruction detail branch channels.
            Recommended: 32.

        scale:
            PixelUnshuffle / PixelShuffle scale.
            Recommended: 2.

        detail_alpha_init:
            Initial strength of reconstruction detail.
            Recommended: 0.05.

        identity_gamma_init:
            Initial strength of stable identity branch.
            Recommended: 0.70.

        reduction:
            Spatial gate hidden-channel reduction.
            Recommended: 8.

    Input:
        [B, c1, H, W]

    Output:
        [B, c2, H, W]
    """

    def __init__(
        self,
        c1: int,
        c2: int = 96,
        identity_channels: int = 64,
        detail_channels: int = 32,
        scale: int = 2,
        detail_alpha_init: float = 0.05,
        identity_gamma_init: float = 0.70,
        reduction: int = 8,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)

        self.identity_channels = int(identity_channels)
        self.detail_channels = int(detail_channels)

        self.scale = int(scale)

        # --------------------------------------------------------
        # Sanity checks
        # --------------------------------------------------------

        if self.c1 <= 0:
            raise ValueError(
                f"c1 must be positive, got {self.c1}"
            )

        if self.c2 <= 0:
            raise ValueError(
                f"c2 must be positive, got {self.c2}"
            )

        if self.identity_channels <= 0:
            raise ValueError(
                "identity_channels must be positive."
            )

        if self.detail_channels <= 0:
            raise ValueError(
                "detail_channels must be positive."
            )

        if self.identity_channels + self.detail_channels != self.c2:
            raise ValueError(
                f"identity_channels + detail_channels must equal c2. "
                f"Got {self.identity_channels} + "
                f"{self.detail_channels} != {self.c2}"
            )

        if self.scale < 2:
            raise ValueError(
                f"scale must >= 2, got {self.scale}"
            )

        if reduction < 1:
            raise ValueError(
                f"reduction must >= 1, got {reduction}"
            )

        gate_channels = max(
            16,
            self.c1 // int(reduction),
        )

        # ========================================================
        # 1. Identity branch
        #
        # Keep stable Neck P2 information.
        #
        # 128C -> 64C
        #
        # No activation after projection, because this branch is
        # intended to preserve stable feature information.
        # ========================================================

        self.identity_proj = ConvBN(
            self.c1,
            self.identity_channels,
            k=1,
            s=1,
        )

        # --------------------------------------------------------
        # Learnable channel-wise identity strength gamma
        #
        # shape:
        # [1, identity_channels, 1, 1]
        #
        # initialized around 0.70
        # --------------------------------------------------------

        identity_gamma_init = float(identity_gamma_init)

        identity_gamma_init = min(
            max(identity_gamma_init, 1e-4),
            1.0 - 1e-4,
        )

        gamma_logit = math.log(
            identity_gamma_init /
            (1.0 - identity_gamma_init)
        )

        self.identity_gamma_logit = nn.Parameter(
            torch.full(
                (
                    1,
                    self.identity_channels,
                    1,
                    1,
                ),
                gamma_logit,
                dtype=torch.float32,
            )
        )

        # ========================================================
        # 2. Information-preserving degradation
        #
        # Previous versions:
        #
        # AvgPool:
        #     [B,128,H,W]
        #        ↓
        #     [B,128,H/2,W/2]
        #
        # Problem:
        # tiny-object local response can be averaged away.
        #
        # v3:
        #
        # PixelUnshuffle(2):
        #
        # [B,128,H,W]
        #       ↓
        # [B,512,H/2,W/2]
        #
        # Spatial samples are rearranged into channels instead of
        # being directly averaged.
        # ========================================================

        unshuffle_channels = (
            self.c1 *
            self.scale *
            self.scale
        )

        self.pixel_unshuffle = nn.PixelUnshuffle(
            self.scale
        )

        self.degrade_refine = nn.Sequential(

            # Compress expanded channels back to c1.
            ConvBNAct(
                unshuffle_channels,
                self.c1,
                k=1,
                s=1,
            ),

            # Local processing at low resolution.
            ConvBNAct(
                self.c1,
                self.c1,
                k=3,
                s=1,
                g=self.c1,
            ),

            # Lightweight channel mixing.
            ConvBNAct(
                self.c1,
                self.c1,
                k=1,
                s=1,
            ),
        )

        # ========================================================
        # 3. Reconstruction branch
        #
        # Low-resolution feature:
        #
        # c1
        #  ↓
        # c1 * scale^2
        #  ↓
        # PixelShuffle
        #  ↓
        # original P2 resolution
        # ========================================================

        shuffle_channels = (
            self.c1 *
            self.scale *
            self.scale
        )

        self.reconstruct = nn.Sequential(

            ConvBNAct(
                self.c1,
                shuffle_channels,
                k=1,
                s=1,
            ),

            nn.PixelShuffle(
                self.scale
            ),

            # Spatial local reconstruction
            ConvBNAct(
                self.c1,
                self.c1,
                k=3,
                s=1,
                g=self.c1,
            ),

            # Final reconstruction output
            ConvBN(
                self.c1,
                self.c1,
                k=1,
                s=1,
            ),
        )

        # ========================================================
        # 4. Reconstruction residual refinement
        #
        # residual:
        #
        #     x - x_rec
        #
        # This signed difference is used instead of abs difference,
        # because positive/negative responses can contain useful
        # structural information.
        # ========================================================

        self.detail_refine = nn.Sequential(

            ConvBNAct(
                self.c1,
                self.c1,
                k=3,
                s=1,
                g=self.c1,
            ),

            nn.Conv2d(
                self.c1,
                self.c1,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
        )

        # ========================================================
        # 5. Spatial detail gate
        #
        # Input:
        #
        # abs(x - x_rec)
        #
        # Output:
        #
        # [B,1,H,W]
        #
        # Determines WHERE reconstruction detail is useful.
        # ========================================================

        self.spatial_gate = nn.Sequential(

            ConvBNAct(
                self.c1,
                gate_channels,
                k=1,
                s=1,
            ),

            ConvBNAct(
                gate_channels,
                gate_channels,
                k=3,
                s=1,
                g=gate_channels,
            ),

            nn.Conv2d(
                gate_channels,
                1,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),

            nn.Sigmoid(),
        )

        # Initialize gate to 0.5.
        nn.init.constant_(
            self.spatial_gate[-2].weight,
            0.0,
        )

        nn.init.constant_(
            self.spatial_gate[-2].bias,
            0.0,
        )

        # ========================================================
        # 6. Channel-wise detail alpha
        #
        # Instead of one global alpha:
        #
        # alpha shape:
        #
        # [1, c1, 1, 1]
        #
        # Each channel independently decides how much
        # reconstruction detail should be used.
        # ========================================================

        detail_alpha_init = float(
            detail_alpha_init
        )

        detail_alpha_init = min(
            max(detail_alpha_init, 1e-4),
            1.0 - 1e-4,
        )

        alpha_logit = math.log(
            detail_alpha_init /
            (1.0 - detail_alpha_init)
        )

        self.detail_alpha_logit = nn.Parameter(
            torch.full(
                (
                    1,
                    self.c1,
                    1,
                    1,
                ),
                alpha_logit,
                dtype=torch.float32,
            )
        )

        # ========================================================
        # 7. Detail compression
        #
        # 128C -> 32C
        #
        # No BN / activation here.
        #
        # Keep detail as signed residual information.
        # ========================================================

        self.detail_proj = nn.Conv2d(
            self.c1,
            self.detail_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # Initialize reconstruction branch conservatively.
        self._initialize_weights()

    # ============================================================
    # Initialization
    # ============================================================

    def _initialize_weights(self):

        # Detail-refinement final conv starts very weak.
        final_detail_conv = self.detail_refine[-1]

        nn.init.normal_(
            final_detail_conv.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.constant_(
            final_detail_conv.bias,
            0.0,
        )

        # Detail projection also starts relatively small.
        nn.init.normal_(
            self.detail_proj.weight,
            mean=0.0,
            std=0.01,
        )

        nn.init.constant_(
            self.detail_proj.bias,
            0.0,
        )

    # ============================================================
    # Forward
    # ============================================================

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                "P2SFRMv3 expects input shape "
                "[B,C,H,W], "
                f"got {tuple(x.shape)}"
            )

        if x.shape[1] != self.c1:
            raise ValueError(
                f"P2SFRMv3 expected {self.c1} channels, "
                f"got {x.shape[1]}"
            )

        B, C, H, W = x.shape

        # ========================================================
        # Branch A: stable identity information
        # ========================================================

        identity = self.identity_proj(x)

        identity_gamma = torch.sigmoid(
            self.identity_gamma_logit
        )

        identity = (
            identity_gamma *
            identity
        )

        # ========================================================
        # Branch B: reconstruction detail
        # ========================================================

        # --------------------------------------------------------
        # PixelUnshuffle requires H/W divisible by scale.
        #
        # Normally YOLO P2 at imgsz=640 is 160x160, so this is
        # naturally satisfied.
        #
        # Padding here makes the module robust to arbitrary sizes.
        # --------------------------------------------------------

        pad_h = (
            self.scale -
            H % self.scale
        ) % self.scale

        pad_w = (
            self.scale -
            W % self.scale
        ) % self.scale

        if pad_h > 0 or pad_w > 0:

            x_pad = F.pad(
                x,
                (
                    0,
                    pad_w,
                    0,
                    pad_h,
                ),
                mode="replicate",
            )

        else:
            x_pad = x

        # --------------------------------------------------------
        # Information-preserving spatial rearrangement
        # --------------------------------------------------------

        x_low = self.pixel_unshuffle(
            x_pad
        )

        x_low = self.degrade_refine(
            x_low
        )

        # --------------------------------------------------------
        # Reconstruct original spatial resolution
        # --------------------------------------------------------

        x_rec = self.reconstruct(
            x_low
        )

        # Crop padding back.
        x_rec = x_rec[
            :,
            :,
            :H,
            :W,
        ]

        # --------------------------------------------------------
        # Signed reconstruction residual
        # --------------------------------------------------------

        residual = x - x_rec

        # --------------------------------------------------------
        # Refine reconstruction detail
        # --------------------------------------------------------

        detail = self.detail_refine(
            residual
        )

        # --------------------------------------------------------
        # WHERE should detail be enhanced?
        # --------------------------------------------------------

        spatial_gate = self.spatial_gate(
            residual.abs()
        )

        # --------------------------------------------------------
        # WHICH channels should use detail?
        # --------------------------------------------------------

        detail_alpha = torch.sigmoid(
            self.detail_alpha_logit
        )

        detail = (
            detail_alpha *
            spatial_gate *
            detail
        )

        # --------------------------------------------------------
        # Compress detail
        #
        # 128C -> 32C
        # --------------------------------------------------------

        detail = self.detail_proj(
            detail
        )

        # ========================================================
        # Identity-detail decoupled output
        #
        # 64C + 32C = 96C
        # ========================================================

        out = torch.cat(
            (
                identity,
                detail,
            ),
            dim=1,
        )

        return out