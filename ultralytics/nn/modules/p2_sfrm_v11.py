# Ultralytics YOLO 🚀
# P2-SFRM-v1.1
#
# Shallow Feature Reconstruction Module v1.1
#
# Main idea:
#
#   Original Neck P2 is NEVER replaced or compressed.
#
#                         x (128C)
#                           |
#              ---------------------------
#              |                         |
#              |                    1x1 reduce
#              |                     128 -> 64
#              |                         |
#              |                         z
#              |                         |
#              |                    AvgPool x2
#              |                         |
#              |                 low-res refine
#              |                         |
#              |                 PixelShuffle
#              |                         |
#              |                       z_rec
#              |                         |
#              |                    z - z_rec
#              |                         |
#              |             detail refine + gate
#              |                         |
#              |                     64 -> 128
#              |                         |
#              |                bounded alpha
#              |                  alpha <= 0.15
#              |                         |
#              -------- x + correction --
#
#
# Recommended YAML:
#
# - [-1, 1, P2SFRMv11, [64, 2, 0.05, 0.15, 8]]
#
# Actual constructor:
#
# P2SFRMv11(
#     c1=128,
#     latent_channels=64,
#     scale=2,
#     alpha_init=0.05,
#     alpha_max=0.15,
#     reduction=8,
# )

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Conv + BN + SiLU."""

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
    """Conv + BN, without activation."""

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


class P2SFRMv11(nn.Module):
    """
    P2-SFRM-v1.1

    Partial latent shallow feature reconstruction with bounded
    residual enhancement.

    Important design rule:
        The original input x is kept untouched as the main path.

    Args:
        c1:
            Input channels.
            Automatically inserted by parse_model().
            Normally 128.

        latent_channels:
            Channels used only inside the reconstruction branch.
            Recommended: 64.

        scale:
            Reconstruction scale.
            Recommended: 2.

        alpha_init:
            Initial actual residual strength.
            Recommended: 0.05.

        alpha_max:
            Maximum allowed residual strength.
            Recommended: 0.15.

        reduction:
            Spatial gate reduction ratio.
            Recommended: 8.

    Input:
        x: [B, c1, H, W]

    Output:
        out: [B, c1, H, W]
    """

    def __init__(
        self,
        c1: int,
        latent_channels: int = 64,
        scale: int = 2,
        alpha_init: float = 0.05,
        alpha_max: float = 0.15,
        reduction: int = 8,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.latent_channels = int(latent_channels)
        self.scale = int(scale)

        self.alpha_max = float(alpha_max)

        if self.c1 <= 0:
            raise ValueError(
                f"c1 must be positive, got {self.c1}"
            )

        if self.latent_channels <= 0:
            raise ValueError(
                f"latent_channels must be positive, "
                f"got {self.latent_channels}"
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

        if not 0 < alpha_init < self.alpha_max:
            raise ValueError(
                f"alpha_init must satisfy 0 < alpha_init < alpha_max, "
                f"got alpha_init={alpha_init}, "
                f"alpha_max={self.alpha_max}"
            )

        gate_channels = max(
            8,
            self.latent_channels // int(reduction),
        )

        # ==========================================================
        # 1. Latent projection
        #
        # Original P2:
        #   128C
        #
        # Reconstruction latent:
        #   64C
        #
        # IMPORTANT:
        # this projection belongs ONLY to the side branch.
        # Original x itself remains unchanged.
        # ==========================================================

        self.reduce = ConvBNAct(
            self.c1,
            self.latent_channels,
            k=1,
            s=1,
        )

        # ==========================================================
        # 2. Stable degradation
        #
        # z:
        # [B,64,H,W]
        #
        # ->
        #
        # [B,64,H/2,W/2]
        #
        # Keep AvgPool because v1 was already experimentally stable.
        # We deliberately do not use PixelUnshuffle here.
        # ==========================================================

        self.pool = nn.AvgPool2d(
            kernel_size=self.scale,
            stride=self.scale,
        )

        self.low_refine = nn.Sequential(

            # spatial refinement
            ConvBNAct(
                self.latent_channels,
                self.latent_channels,
                k=3,
                s=1,
                g=self.latent_channels,
            ),

            # channel mixing
            ConvBNAct(
                self.latent_channels,
                self.latent_channels,
                k=1,
                s=1,
            ),
        )

        # ==========================================================
        # 3. Latent reconstruction
        #
        # Low-resolution latent:
        #
        # 64C
        #  ↓
        # 64 * scale^2
        #  ↓
        # PixelShuffle
        #  ↓
        # 64C at original P2 resolution
        # ==========================================================

        shuffle_channels = (
            self.latent_channels
            * self.scale
            * self.scale
        )

        self.reconstruct = nn.Sequential(

            ConvBNAct(
                self.latent_channels,
                shuffle_channels,
                k=1,
                s=1,
            ),

            nn.PixelShuffle(
                self.scale
            ),

            # local reconstruction
            ConvBNAct(
                self.latent_channels,
                self.latent_channels,
                k=3,
                s=1,
                g=self.latent_channels,
            ),

            # reconstruction output
            ConvBN(
                self.latent_channels,
                self.latent_channels,
                k=1,
                s=1,
            ),
        )

        # ==========================================================
        # 4. Latent reconstruction residual refinement
        #
        # residual:
        #
        #   z - z_rec
        #
        # We learn detail only in the 64C latent feature space.
        # ==========================================================

        self.detail_refine = nn.Sequential(

            ConvBNAct(
                self.latent_channels,
                self.latent_channels,
                k=3,
                s=1,
                g=self.latent_channels,
            ),

            nn.Conv2d(
                self.latent_channels,
                self.latent_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=True,
            ),
        )

        # ==========================================================
        # 5. Spatial reconstruction gate
        #
        # Input:
        #   |z - z_rec|
        #
        # Output:
        #   [B,1,H,W]
        #
        # Answers:
        #   WHERE should reconstructed detail be used?
        # ==========================================================

        self.spatial_gate = nn.Sequential(

            ConvBNAct(
                self.latent_channels,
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

        # Initial gate ≈ 0.5
        nn.init.constant_(
            self.spatial_gate[-2].weight,
            0.0,
        )

        nn.init.constant_(
            self.spatial_gate[-2].bias,
            0.0,
        )

        # ==========================================================
        # 6. Expand latent detail back to original P2 channels
        #
        # 64C -> 128C
        #
        # No BN / activation after this layer.
        #
        # We want signed correction information.
        # ==========================================================

        self.expand = nn.Conv2d(
            self.latent_channels,
            self.c1,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # ==========================================================
        # 7. Bounded learnable alpha
        #
        # IMPORTANT:
        #
        # We do NOT use:
        #
        #   alpha = sigmoid(logit)
        #
        # because it could grow towards 1.0.
        #
        # Instead:
        #
        #   alpha = alpha_max * sigmoid(logit)
        #
        # Therefore:
        #
        #   0 < alpha < alpha_max
        #
        # Recommended:
        #
        #   alpha_init = 0.05
        #   alpha_max  = 0.15
        #
        # Initial sigmoid value:
        #
        #   0.05 / 0.15 = 1/3
        # ==========================================================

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

        self._initialize_weights()

    # ==============================================================
    # Conservative initialization
    # ==============================================================

    def _initialize_weights(self):

        # Final latent detail conv starts very small.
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

        # Expansion also starts small.
        #
        # This makes the entire SFRM approximately identity at
        # initialization:
        #
        #       output ≈ x
        #
        nn.init.normal_(
            self.expand.weight,
            mean=0.0,
            std=0.001,
        )

        nn.init.constant_(
            self.expand.bias,
            0.0,
        )

    # ==============================================================
    # Forward
    # ==============================================================

    def forward(self, x):

        if x.ndim != 4:
            raise ValueError(
                "P2SFRMv11 expects [B,C,H,W], "
                f"got {tuple(x.shape)}"
            )

        if x.shape[1] != self.c1:
            raise ValueError(
                f"P2SFRMv11 expects {self.c1} channels, "
                f"got {x.shape[1]}"
            )

        original_size = x.shape[-2:]

        # ==========================================================
        # Step 1:
        # original P2 -> compact latent feature
        #
        # IMPORTANT:
        # x itself is NOT modified.
        # ==========================================================

        z = self.reduce(x)

        # ==========================================================
        # Step 2:
        # create degraded latent feature
        # ==========================================================

        z_low = self.pool(z)

        z_low = self.low_refine(
            z_low
        )

        # ==========================================================
        # Step 3:
        # reconstruct latent feature
        # ==========================================================

        z_rec = self.reconstruct(
            z_low
        )

        # Safety handling for arbitrary input resolution.
        if z_rec.shape[-2:] != original_size:

            z_rec = F.interpolate(
                z_rec,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

        # ==========================================================
        # Step 4:
        # signed latent reconstruction residual
        #
        # Keep sign information.
        # ==========================================================

        residual = z - z_rec

        # ==========================================================
        # Step 5:
        # refine latent reconstruction detail
        # ==========================================================

        detail = self.detail_refine(
            residual
        )

        # ==========================================================
        # Step 6:
        # spatial difference gate
        #
        # Determine WHERE the correction is useful.
        # ==========================================================

        gate = self.spatial_gate(
            residual.abs()
        )

        detail = (
            gate *
            detail
        )

        # ==========================================================
        # Step 7:
        # latent 64C -> P2 128C correction
        # ==========================================================

        correction = self.expand(
            detail
        )

        # ==========================================================
        # Step 8:
        # bounded residual strength
        #
        # alpha ∈ (0, 0.15)
        #
        # Initial alpha = exactly approximately 0.05.
        # ==========================================================

        alpha = (
            self.alpha_max
            * torch.sigmoid(
                self.alpha_logit
            )
        )

        # ==========================================================
        # Step 9:
        # keep original P2 as main information path
        # ==========================================================

        out = x + alpha * correction

        # IMPORTANT:
        #
        # NO SiLU here.
        # NO BN here.
        # NO projection of x.
        #
        # This guarantees a true identity main path.
        return out