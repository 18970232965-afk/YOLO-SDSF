# Ultralytics YOLO
# SDES (Subpixel Detail Enhancement Stem)
#
# Purpose:
#   Replace the bilinear 640->1280 branch with a learnable sub-pixel
#   high-resolution feature reconstruction branch.
#
# Main path:
#   RGB [B,3,H,W] -> Conv s=2 -> [B,c2,H/2,W/2]
#
# Learnable HR path (scale=2, hr_channels=8):
#   [B,3,H,W]
#       -> Conv 3 -> 8*4 = 32 channels
#       -> PixelShuffle(2)
#       -> [B,8,2H,2W]
#       -> lightweight HR detail extraction
#       -> PixelUnshuffle(2)
#       -> [B,32,H,W]
#       -> Conv s=2
#       -> [B,c2,H/2,W/2]
#       -> gated residual fusion
#
# NOTE:
# This reconstructs a learnable high-resolution FEATURE representation
# from the 640 input. It does not recover raw image information that was
# already lost when the source image was resized to 640.

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv


class SDES(nn.Module):
    """
    Subpixel Detail Enhancement Stem.

    Args:
        c1 (int):
            Input channels. Normally 3 for RGB.
        c2 (int):
            Output channels. Keep equal to the original first YOLO Conv
            output channels, e.g. 64 for YOLO11l.
        hr_channels (int):
            Channels used after PixelShuffle in the high-resolution space.
            Recommended first experiment: 8.
        scale (int):
            Learnable spatial expansion factor. Recommended: 2.
        alpha_init (float):
            Initial residual fusion strength. Recommended: 0.10.

    Example for imgsz=640:
        Input:
            [B, 3, 640, 640]

        Main branch:
            [B, 64, 320, 320]

        HR branch:
            Conv 3->32:
                [B, 32, 640, 640]
            PixelShuffle(2):
                [B, 8, 1280, 1280]
            PixelUnshuffle(2):
                [B, 32, 640, 640]
            Align Conv s=2:
                [B, 64, 320, 320]

        Output:
            [B, 64, 320, 320]
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        hr_channels: int = 8,
        scale: int = 2,
        alpha_init: float = 0.10,
    ):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)
        self.hr_channels = int(hr_channels)
        self.scale = int(scale)

        if self.scale < 2:
            raise ValueError(f"scale must be >= 2, got {self.scale}")
        if self.hr_channels < 1:
            raise ValueError(
                f"hr_channels must be >= 1, got {self.hr_channels}"
            )

        # -------------------------------------------------------------
        # 1. Normal YOLO shallow stem
        # -------------------------------------------------------------
        self.main_stem = Conv(
            self.c1,
            self.c2,
            k=3,
            s=2,
        )

        # -------------------------------------------------------------
        # 2. Learnable sub-pixel high-resolution reconstruction
        #
        # For scale=2, hr_channels=8:
        #   3 -> 8*(2^2) = 32 channels at 640x640
        #   PixelShuffle(2) -> 8 channels at 1280x1280
        #
        # This replaces:
        #   F.interpolate(..., scale_factor=2, mode="bilinear")
        # -------------------------------------------------------------
        expanded_channels = (
            self.hr_channels * self.scale * self.scale
        )

        self.hr_expand = Conv(
            self.c1,
            expanded_channels,
            k=3,
            s=1,
        )

        self.up = nn.PixelShuffle(self.scale)

        # -------------------------------------------------------------
        # 3. Lightweight high-resolution detail extraction
        #
        # Keep this deliberately cheap because it operates at 1280x1280.
        # -------------------------------------------------------------
        self.hr_detail = nn.Sequential(
            # Depthwise 3x3: local high-frequency/detail modeling
            Conv(
                self.hr_channels,
                self.hr_channels,
                k=3,
                s=1,
                g=self.hr_channels,
            ),

            # Pointwise 1x1: channel interaction
            Conv(
                self.hr_channels,
                self.hr_channels,
                k=1,
                s=1,
            ),
        )

        # -------------------------------------------------------------
        # 4. Fold HR spatial information back to the original grid
        #
        # [B,8,1280,1280] -> [B,32,640,640]
        # -------------------------------------------------------------
        self.down = nn.PixelUnshuffle(self.scale)

        folded_channels = (
            self.hr_channels * self.scale * self.scale
        )

        # Align HR branch with the main stem output:
        # [B,32,640,640] -> [B,c2,320,320]
        self.detail_align = Conv(
            folded_channels,
            self.c2,
            k=3,
            s=2,
        )

        # Small residual projection.
        # No BN here so tiny initialization remains effective.
        self.detail_out = nn.Conv2d(
            self.c2,
            self.c2,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )

        # -------------------------------------------------------------
        # 5. Spatial gate
        #
        # Gate input:
        #   main feature + |detail feature|
        #
        # Output:
        #   [B,1,H/2,W/2]
        # -------------------------------------------------------------
        gate_channels = max(
            8,
            self.c2 // 8,
        )

        self.gate = nn.Sequential(
            nn.Conv2d(
                self.c2 * 2,
                gate_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
            ),
            nn.BatchNorm2d(gate_channels),
            nn.SiLU(inplace=True),

            nn.Conv2d(
                gate_channels,
                gate_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                groups=gate_channels,
                bias=False,
            ),
            nn.BatchNorm2d(gate_channels),
            nn.SiLU(inplace=True),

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

        # -------------------------------------------------------------
        # 6. Learnable residual strength
        # -------------------------------------------------------------
        alpha_init = float(alpha_init)
        alpha_init = min(
            max(alpha_init, 1e-4),
            1.0 - 1e-4,
        )

        alpha_logit = math.log(
            alpha_init / (1.0 - alpha_init)
        )

        self.alpha_logit = nn.Parameter(
            torch.tensor(
                alpha_logit,
                dtype=torch.float32,
            )
        )

        self._initialize_residual_branch()

    def _initialize_residual_branch(self):
        # Start close to the original YOLO stem.
        nn.init.normal_(
            self.detail_out.weight,
            mean=0.0,
            std=0.001,
        )
        nn.init.zeros_(
            self.detail_out.bias
        )

        # Initial spatial gate ~= 0.5 everywhere.
        final_gate_conv = self.gate[-2]
        nn.init.zeros_(
            final_gate_conv.weight
        )
        nn.init.zeros_(
            final_gate_conv.bias
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        if x.ndim != 4:
            raise ValueError(
                "SDES expects "
                f"[B,C,H,W], got {tuple(x.shape)}"
            )

        # ---------------------------------------------------------
        # Main branch
        # [B,3,640,640] -> [B,c2,320,320]
        # ---------------------------------------------------------
        main = self.main_stem(x)

        # ---------------------------------------------------------
        # Learnable HR branch
        #
        # [B,3,640,640]
        # -> [B,32,640,640]
        # -> PixelShuffle
        # -> [B,8,1280,1280]
        # ---------------------------------------------------------
        hr = self.hr_expand(x)
        hr = self.up(hr)

        # High-resolution local detail modeling
        hr = self.hr_detail(hr)

        # ---------------------------------------------------------
        # Fold back:
        # [B,8,1280,1280]
        # -> [B,32,640,640]
        # ---------------------------------------------------------
        detail = self.down(hr)

        # ---------------------------------------------------------
        # Align with main branch:
        # [B,32,640,640]
        # -> [B,c2,320,320]
        # ---------------------------------------------------------
        detail = self.detail_align(detail)
        detail = self.detail_out(detail)

        # Safety for odd image sizes.
        if detail.shape[-2:] != main.shape[-2:]:
            detail = F.interpolate(
                detail,
                size=main.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # ---------------------------------------------------------
        # Spatially selective residual fusion
        # ---------------------------------------------------------
        gate_input = torch.cat(
            [
                main,
                detail.abs(),
            ],
            dim=1,
        )

        gate = self.gate(
            gate_input
        )

        alpha = torch.sigmoid(
            self.alpha_logit
        ).to(
            dtype=main.dtype,
            device=main.device,
        )

        out = (
            main
            + alpha
            * gate
            * detail
        )

        return out


# Historical class path retained for existing serialized checkpoints.
LearnableHRDetailStem = SDES
