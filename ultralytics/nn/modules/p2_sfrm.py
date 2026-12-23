# Ultralytics YOLO 🚀
# P2-SFRM: P2 Shallow Feature Reconstruction Module
#
# Independent shallow-feature self-reconstruction module.
#
# Main idea:
#   1. Artificially degrade the shallow P2 feature.
#   2. Reconstruct it to the original resolution with PixelShuffle.
#   3. Calculate reconstruction difference.
#   4. Use the difference to generate a spatial gate.
#   5. Apply a mild residual correction to the original P2 feature.
#
# No extra reconstruction loss is required in this version.
# Recommended position:
#   Neck P2 -> P2SFRM -> OverLoCK-v2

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
    """Convolution + BatchNorm, without activation."""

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


class P2SFRM(nn.Module):
    """
    P2 Shallow Feature Reconstruction Module.

    Args:
        c1:
            Input channels. Automatically inserted by parse_model().
            In the current YOLO11l-P2 model, Neck P2 normally has 128 channels.

        scale:
            Internal degradation and reconstruction factor.
            Recommended value: 2.

        alpha_init:
            Initial residual correction strength.
            Recommended first experiment: 0.10.

        reduction:
            Channel reduction ratio of the spatial gate branch.
            Recommended value: 8.

    Input:
        x: [B, C, H, W]

    Output:
        out: [B, C, H, W]
    """

    def __init__(
        self,
        c1: int,
        scale: int = 2,
        alpha_init: float = 0.10,
        reduction: int = 8,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.scale = int(scale)

        if self.scale < 2:
            raise ValueError(f"scale must be >= 2, but received {self.scale}.")

        if reduction < 1:
            raise ValueError(f"reduction must be >= 1, but received {reduction}.")

        gate_channels = max(16, self.c1 // int(reduction))
        #原来gate_channels = max(16, self.c1 // int(reduction))

        # -------------------------------------------------------------
        # 1. Feature degradation branch
        #
        # AvgPool produces a stable low-resolution representation.
        # DWConv models local information without heavily mixing channels.
        # -------------------------------------------------------------
        self.degrade = nn.Sequential(
            nn.AvgPool2d(
                kernel_size=self.scale,
                stride=self.scale,
            ),
            ConvBNAct(
                self.c1,
                self.c1,
                k=3,
                s=1,
                g=self.c1,
            ),
            ConvBNAct(
                self.c1,
                self.c1,
                k=1,
                s=1,
            ),
        )

        # -------------------------------------------------------------
        # 2. Feature reconstruction branch
        #
        # Conv expands channels to C * scale^2.
        # PixelShuffle reconstructs the high-resolution P2 feature.
        # -------------------------------------------------------------
        reconstruction_channels = self.c1 * self.scale * self.scale

        self.reconstruct = nn.Sequential(
            ConvBNAct(
                self.c1,
                reconstruction_channels,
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

        # -------------------------------------------------------------
        # 3. Difference refinement branch
        #
        # Signed reconstruction residual:
        #     residual = original - reconstructed
        #
        # This branch converts the residual into a feature correction.
        # -------------------------------------------------------------
        self.detail_refine = nn.Sequential(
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

        # -------------------------------------------------------------
        # 4. Spatial difference gate
        #
        # The absolute reconstruction error generates a one-channel gate.
        # Large difference does not automatically mean strong enhancement;
        # the gate is learned by the detection objective.
        # -------------------------------------------------------------
        self.gate = nn.Sequential(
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

        # Initialize the gate around 0.5.
        nn.init.constant_(self.gate[-2].weight, 0.0)
        nn.init.constant_(self.gate[-2].bias, 0.0)

        # -------------------------------------------------------------
        # 5. Learnable residual strength
        #
        # alpha = sigmoid(alpha_logit)
        # Initial alpha is alpha_init.
        # -------------------------------------------------------------
        alpha_init = float(alpha_init)
        alpha_init = min(max(alpha_init, 1e-4), 1.0 - 1e-4)

        alpha_logit = math.log(alpha_init / (1.0 - alpha_init))

        self.alpha_logit = nn.Parameter(
            torch.tensor(alpha_logit, dtype=torch.float32)
        )

        #self.out_act = nn.SiLU(inplace=True)

        self._initialize_detail_branch()

    def _initialize_detail_branch(self) -> None:
        """
        Initialize the final correction convolution with a small magnitude.

        This keeps the initial module behavior close to identity:
            output ≈ input
        """
        final_conv = self.detail_refine[-1].conv

        nn.init.normal_(
            final_conv.weight,
            mean=0.0,
            std=0.001,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward propagation.

        Args:
            x:
                Original shallow P2 feature.
                Shape: [B, C, H, W]

        Returns:
            Reconstructed and calibrated P2 feature.
                Shape: [B, C, H, W]
        """
        if x.ndim != 4:
            raise ValueError(
                f"P2SFRM expects a 4D tensor [B,C,H,W], "
                f"but received shape {tuple(x.shape)}."
            )

        original_h, original_w = x.shape[-2:]

        # Step 1: artificially degrade the shallow feature.
        x_low = self.degrade(x)

        # Step 2: reconstruct the feature to the original resolution.
        x_rec = self.reconstruct(x_low)

        # Safety handling for feature sizes that are not divisible by scale.
        if x_rec.shape[-2:] != (original_h, original_w):
            x_rec = F.interpolate(
                x_rec,
                size=(original_h, original_w),
                mode="bilinear",
                align_corners=False,
            )

        # Step 3: signed and absolute reconstruction differences.
        residual = x - x_rec
        difference_magnitude = residual.abs()

        # Step 4: convert the signed residual into a detail correction.
        detail = self.detail_refine(residual)

        # Step 5: predict where the correction should be applied.
        gate = self.gate(difference_magnitude)

        # Step 6: mild learnable residual reconstruction.
        alpha = torch.sigmoid(self.alpha_logit)

        out = x + alpha * gate * detail

        return out