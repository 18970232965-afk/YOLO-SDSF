# Ultralytics YOLO
# P2-SFRM-v1.2
#
# Full-channel shallow feature reconstruction
# + bounded residual correction
#
# Main path:
#
#              x (128C)
#                 |
#        ----------------------
#        |                    |
#        |                AvgPool /2
#        |                    |
#        |               low refine
#        |                    |
#        |              reconstruction
#        |                    |
#        |                  x_rec
#        |                    |
#        |                x - x_rec
#        |                    |
#        |              detail refine
#        |                    |
#        |              spatial gate
#        |                    |
#        |          bounded alpha <= 0.20
#        |                    |
#        ---------> x + correction
#
#
# Recommended YAML:
#
# - [-1, 1, P2SFRMv12, [2, 0.05, 0.20, 8]]
#
# Actual constructor:
#
# P2SFRMv12(
#     c1=128,
#     scale=2,
#     alpha_init=0.05,
#     alpha_max=0.20,
#     reduction=8
# )

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ================================================================
# Basic layers
# ================================================================

class ConvBNAct(nn.Module):
    """Conv + BatchNorm + SiLU."""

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
    """Conv + BatchNorm without activation."""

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
# P2-SFRM-v1.2
# ================================================================

class P2SFRMv12(nn.Module):
    """
    P2-SFRM-v1.2

    Full-channel shallow feature reconstruction with bounded
    residual correction.

    Difference from original P2-SFRM-v1:

        v1:
            alpha = sigmoid(alpha_logit)
            alpha ∈ (0, 1)

        v1.2:
            alpha = alpha_max * sigmoid(alpha_logit)
            alpha ∈ (0, alpha_max)

    Recommended:
        alpha_init = 0.05
        alpha_max  = 0.20

    Args:
        c1:
            Input channels.
            Automatically inserted by parse_model().
            Normally 128.

        scale:
            Reconstruction scale.
            Recommended: 2.

        alpha_init:
            Initial residual correction strength.
            Recommended: 0.05.

        alpha_max:
            Maximum residual correction strength.
            Recommended: 0.20.

        reduction:
            Spatial gate channel reduction ratio.
            Recommended: 8.

    Input:
        [B, c1, H, W]

    Output:
        [B, c1, H, W]
    """

    def __init__(
        self,
        c1: int,
        scale: int = 2,
        alpha_init: float = 0.05,
        alpha_max: float = 0.20,
        reduction: int = 8,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.scale = int(scale)
        self.alpha_max = float(alpha_max)

        # --------------------------------------------------------
        # Checks
        # --------------------------------------------------------

        if self.c1 <= 0:
            raise ValueError(
                f"c1 must be positive, got {self.c1}"
            )

        if self.scale < 2:
            raise ValueError(
                f"scale must be >= 2, got {self.scale}"
            )

        if reduction < 1:
            raise ValueError(
                f"reduction must be >= 1, got {reduction}"
            )

        if self.alpha_max <= 0:
            raise ValueError(
                f"alpha_max must be > 0, got {self.alpha_max}"
            )

        if not 0.0 < alpha_init < self.alpha_max:
            raise ValueError(
                "alpha_init must satisfy "
                "0 < alpha_init < alpha_max, "
                f"got alpha_init={alpha_init}, "
                f"alpha_max={alpha_max}"
            )

        gate_channels = max(
            16,
            self.c1 // reduction,
        )

        # ========================================================
        # 1. Degradation branch
        #
        # IMPORTANT:
        #
        # Keep full 128C.
        #
        # Do NOT:
        #   128 -> 64
        #
        # because v1.1 showed that latent compression harms APs.
        #
        # x:
        # [B,128,H,W]
        #
        # ->
        #
        # [B,128,H/2,W/2]
        # ========================================================

        self.pool = nn.AvgPool2d(
            kernel_size=self.scale,
            stride=self.scale,
        )

        self.degrade_refine = nn.Sequential(

            # Local spatial refinement
            ConvBNAct(
                self.c1,
                self.c1,
                k=3,
                s=1,
                g=self.c1,
            ),

            # Channel interaction
            ConvBNAct(
                self.c1,
                self.c1,
                k=1,
                s=1,
            ),
        )

        # ========================================================
        # 2. Reconstruction branch
        #
        # 128C low resolution
        #      ↓
        # 128 * scale²
        #      ↓
        # PixelShuffle
        #      ↓
        # 128C original resolution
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

            # Local spatial reconstruction
            ConvBNAct(
                self.c1,
                self.c1,
                k=3,
                s=1,
                g=self.c1,
            ),

            # Keep reconstruction output linear
            ConvBN(
                self.c1,
                self.c1,
                k=1,
                s=1,
            ),
        )

        # ========================================================
        # 3. Reconstruction residual refinement
        #
        # residual:
        #
        #     x - x_rec
        #
        # signed residual is preserved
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
        # 4. Spatial gate
        #
        # Input:
        #     |x - x_rec|
        #
        # Output:
        #     [B,1,H,W]
        #
        # Determines WHERE reconstruction correction is useful.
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

        # --------------------------------------------------------
        # Initialize spatial gate at approximately 0.5
        # --------------------------------------------------------

        nn.init.constant_(
            self.spatial_gate[-2].weight,
            0.0,
        )

        nn.init.constant_(
            self.spatial_gate[-2].bias,
            0.0,
        )

        # ========================================================
        # 5. Bounded residual alpha
        #
        # alpha = alpha_max * sigmoid(alpha_logit)
        #
        # alpha_init = 0.05
        # alpha_max  = 0.20
        #
        # therefore initial sigmoid value:
        #
        #     0.05 / 0.20 = 0.25
        #
        # logit(0.25) ≈ -1.0986
        #
        # So actual initial alpha remains 0.05.
        # ========================================================

        ratio = float(alpha_init) / self.alpha_max

        ratio = min(
            max(ratio, 1e-4),
            1.0 - 1e-4,
        )

        alpha_logit_value = math.log(
            ratio / (1.0 - ratio)
        )

        self.alpha_logit = nn.Parameter(
            torch.tensor(
                alpha_logit_value,
                dtype=torch.float32,
            )
        )

        # Conservative initialization
        self._initialize_weights()

    # ============================================================
    # Initialization
    # ============================================================

    def _initialize_weights(self):

        # --------------------------------------------------------
        # Make reconstruction correction weak at initialization.
        #
        # Do NOT initialize exactly zero because then early
        # gradients to upstream detail layers can become too weak.
        # --------------------------------------------------------

        final_detail_conv = self.detail_refine[-1]

        nn.init.normal_(
            final_detail_conv.weight,
            mean=0.0,
            std=0.001,
        )

        nn.init.constant_(
            final_detail_conv.bias,
            0.0,
        )

    # ============================================================
    # Forward
    # ============================================================

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                "P2SFRMv12 expects [B,C,H,W], "
                f"got {tuple(x.shape)}"
            )

        if x.shape[1] != self.c1:
            raise ValueError(
                f"P2SFRMv12 expects {self.c1} input channels, "
                f"got {x.shape[1]}"
            )

        H, W = x.shape[-2:]

        # ========================================================
        # Step 1:
        # degrade original full-channel P2
        # ========================================================

        x_low = self.pool(x)

        x_low = self.degrade_refine(
            x_low
        )

        # ========================================================
        # Step 2:
        # reconstruct original P2 resolution
        # ========================================================

        x_rec = self.reconstruct(
            x_low
        )

        # --------------------------------------------------------
        # Normally YOLO input sizes are divisible by scale.
        # This is only safety handling for arbitrary dimensions.
        # --------------------------------------------------------

        if x_rec.shape[-2:] != (H, W):

            x_rec = F.interpolate(
                x_rec,
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            )

        # ========================================================
        # Step 3:
        # full-channel signed reconstruction residual
        # ========================================================

        residual = x - x_rec

        # ========================================================
        # Step 4:
        # refine residual detail
        # ========================================================

        detail = self.detail_refine(
            residual
        )

        # ========================================================
        # Step 5:
        # spatial gate
        # ========================================================

        gate = self.spatial_gate(
            residual.abs()
        )

        # ========================================================
        # Step 6:
        # bounded adaptive residual strength
        #
        # 0 < alpha < 0.20
        # ========================================================

        alpha = (
            self.alpha_max *
            torch.sigmoid(
                self.alpha_logit
            )
        )

        # ========================================================
        # Step 7:
        # identity-preserving residual correction
        #
        # Original x is completely unchanged.
        # ========================================================

        out = (
            x +
            alpha *
            gate *
            detail
        )

        # VERY IMPORTANT:
        #
        # Do NOT:
        #
        # return F.silu(out)
        #
        # Do NOT add BN after this.
        #
        # Otherwise the identity property is destroyed.
        return out