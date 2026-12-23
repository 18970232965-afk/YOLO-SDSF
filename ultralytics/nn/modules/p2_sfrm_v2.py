# Ultralytics YOLO 🚀
# P2-SFRM-v2
# P2 Shallow Feature Reconstruction Detail Module
#
# Main improvements over P2-SFRM-v1:
# 1. Only outputs reconstruction detail instead of x + detail.
# 2. Compresses detail feature from c1 channels to c2 channels.
# 3. Uses channel-wise learnable alpha instead of one global scalar.
# 4. Keeps the module as an independent P2 detection side branch.
#
# Recommended usage:
#   Original Neck P2 ──→ OverLoCK-v2
#           │
#           └──→ P2SFRMv2 ──→ P2-MSF
#
# P2SFRMv2 must not replace the original P2 used by OverLoCK-v2.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    """Convolution + BatchNorm + SiLU."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ConvBN(nn.Module):
    """Convolution + BatchNorm without activation."""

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.conv(x))


class P2SFRMv2(nn.Module):
    """
    P2-SFRM-v2: shallow feature reconstruction detail module.

    The module does not output the complete reconstructed P2 feature.
    It only outputs reconstruction-guided detail information.

    Args:
        c1:
            Input channels, automatically inserted by parse_model().
            Current Neck P2 input normally has 128 channels.

        c2:
            Output detail channels.
            Recommended value: 64.

        scale:
            Internal degradation and reconstruction scale.
            Recommended value: 2.

        alpha_init:
            Initial channel-wise residual strength.
            Recommended value: 0.05.

        reduction:
            Reduction ratio for the spatial gate branch.
            Recommended value: 8.

    Input:
        x: [B, c1, H, W]

    Output:
        detail_out: [B, c2, H, W]
    """

    def __init__(
        self,
        c1: int,
        c2: int = 64,
        scale: int = 2,
        alpha_init: float = 0.05,
        reduction: int = 8,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.scale = int(scale)

        if self.c1 <= 0:
            raise ValueError(f"c1 must be positive, received {self.c1}.")

        if self.c2 <= 0:
            raise ValueError(f"c2 must be positive, received {self.c2}.")

        if self.scale < 2:
            raise ValueError(
                f"scale must be at least 2, received {self.scale}."
            )

        if reduction < 1:
            raise ValueError(
                f"reduction must be at least 1, received {reduction}."
            )

        gate_channels = max(16, self.c1 // int(reduction))

        # =============================================================
        # 1. Stable feature degradation
        #
        # P2 [H, W] -> low-resolution feature [H/2, W/2]
        #
        # AvgPool is retained because it is more stable than directly
        # applying a stride-2 convolution to sensitive shallow features.
        # =============================================================
        self.degrade = nn.Sequential(
            nn.AvgPool2d(
                kernel_size=self.scale,
                stride=self.scale,
            ),

            # Local low-resolution refinement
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

        # =============================================================
        # 2. PixelShuffle reconstruction
        #
        # Low-resolution feature -> reconstructed P2 feature.
        # =============================================================
        expanded_channels = self.c1 * self.scale * self.scale

        self.reconstruct = nn.Sequential(
            ConvBNAct(
                self.c1,
                expanded_channels,
                k=1,
                s=1,
            ),

            nn.PixelShuffle(self.scale),

            ConvBNAct(
                self.c1,
                self.c1,
                k=3,
                s=1,
                g=self.c1,
            ),

            ConvBN(
                self.c1,
                self.c1,
                k=1,
                s=1,
            ),
        )

        # =============================================================
        # 3. Reconstruction-difference refinement
        #
        # Signed difference:
        #     residual = original P2 - reconstructed P2
        #
        # Do not use BatchNorm after the final 1x1 convolution.
        # Otherwise BN may remove the mild residual amplitude controlled
        # by channel-wise alpha.
        # =============================================================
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

        # =============================================================
        # 4. Spatial reconstruction-difference gate
        #
        # Input:
        #     abs(original - reconstructed)
        #
        # Output:
        #     [B, 1, H, W]
        #
        # It determines where reconstruction detail should be used.
        # =============================================================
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

        # Initialize spatial gate output to approximately 0.5.
        nn.init.constant_(self.spatial_gate[-2].weight, 0.0)
        nn.init.constant_(self.spatial_gate[-2].bias, 0.0)

        # =============================================================
        # 5. Channel-wise learnable alpha
        #
        # P2-SFRM-v1 used one scalar alpha.
        # P2-SFRM-v2 gives each input channel an independent strength:
        #
        #     alpha shape = [1, c1, 1, 1]
        #
        # sigmoid(alpha_logit) is initialized to alpha_init.
        # =============================================================
        alpha_init = float(alpha_init)
        alpha_init = min(max(alpha_init, 1e-4), 1.0 - 1e-4)

        alpha_logit_value = math.log(
            alpha_init / (1.0 - alpha_init)
        )

        self.alpha_logit = nn.Parameter(
            torch.full(
                (1, self.c1, 1, 1),
                alpha_logit_value,
                dtype=torch.float32,
            )
        )

        # =============================================================
        # 6. Detail compression
        #
        # Compress 128C reconstruction detail to 64C.
        #
        # No BN and no activation are placed after this projection.
        # The next P2-MSF C3k2 block will perform feature transformation.
        # =============================================================
        self.detail_proj = nn.Conv2d(
            self.c1,
            self.c2,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """
        Initialize the detail branch conservatively.

        The spatial gate starts at 0.5 and channel alpha starts at 0.05,
        so the initial reconstruction-detail branch remains weak.
        """
        final_detail_conv = self.detail_refine[-1]

        nn.init.normal_(
            final_detail_conv.weight,
            mean=0.0,
            std=0.01,
        )
        nn.init.constant_(final_detail_conv.bias, 0.0)

        nn.init.kaiming_normal_(
            self.detail_proj.weight,
            mode="fan_out",
            nonlinearity="linear",
        )
        nn.init.constant_(self.detail_proj.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward propagation.

        Args:
            x:
                Original Neck P2 feature.
                Shape: [B, c1, H, W]

        Returns:
            Compressed reconstruction-detail feature.
                Shape: [B, c2, H, W]
        """
        if x.ndim != 4:
            raise ValueError(
                "P2SFRMv2 expects [B, C, H, W], "
                f"but received shape {tuple(x.shape)}."
            )

        if x.shape[1] != self.c1:
            raise ValueError(
                f"P2SFRMv2 expected {self.c1} input channels, "
                f"but received {x.shape[1]}."
            )

        original_size = x.shape[-2:]

        # Step 1: construct low-resolution degraded feature.
        x_low = self.degrade(x)

        # Step 2: reconstruct the feature to P2 resolution.
        x_rec = self.reconstruct(x_low)

        # Safety handling for odd feature-map sizes.
        if x_rec.shape[-2:] != original_size:
            x_rec = F.interpolate(
                x_rec,
                size=original_size,
                mode="bilinear",
                align_corners=False,
            )

        # Step 3: calculate signed reconstruction residual.
        residual = x - x_rec

        # Step 4: refine signed reconstruction detail.
        detail = self.detail_refine(residual)

        # Step 5: generate spatial gate from difference magnitude.
        spatial_gate = self.spatial_gate(residual.abs())

        # Step 6: channel-wise residual strength.
        alpha = torch.sigmoid(self.alpha_logit)

        # [B, c1, H, W]
        detail = alpha * spatial_gate * detail

        # Step 7: compress reconstruction detail to c2 channels.
        # Important: only detail is returned; original x is not added.
        detail_out = self.detail_proj(detail)

        return detail_out