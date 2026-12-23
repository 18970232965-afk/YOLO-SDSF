import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv


class HRDetailStem(nn.Module):
    def __init__(self, c1, c2, hr_channels=8, scale=2, alpha_init=0.10):
        super().__init__()
        self.c1 = int(c1)
        self.c2 = int(c2)
        self.hr_channels = int(hr_channels)
        self.scale = int(scale)

        if self.scale < 2:
            raise ValueError(f"scale must be >= 2, got {self.scale}")
        if self.hr_channels < 1:
            raise ValueError(f"hr_channels must be >= 1, got {self.hr_channels}")

        # Normal YOLO first stem: 640 -> 320
        self.main_stem = Conv(self.c1, self.c2, k=3, s=2)

        # High-resolution branch: RGB 640 -> RGB 1280 -> low-channel HR feature
        self.hr_in = Conv(self.c1, self.hr_channels, k=3, s=1)
        self.hr_detail = nn.Sequential(
            Conv(self.hr_channels, self.hr_channels, k=3, s=1, g=self.hr_channels),
            Conv(self.hr_channels, self.hr_channels, k=1, s=1),
        )

        # 1280 -> 640 by packing sub-pixels into channels
        self.fold = nn.PixelUnshuffle(self.scale)
        folded_channels = self.hr_channels * self.scale * self.scale

        # 640 -> 320, aligned with main stem
        self.detail_align = Conv(folded_channels, self.c2, k=3, s=2)

        # Small residual projection, no BN so tiny init remains tiny
        self.detail_out = nn.Conv2d(self.c2, self.c2, 1, 1, 0, bias=True)

        gate_channels = max(8, self.c2 // 8)
        self.gate = nn.Sequential(
            nn.Conv2d(self.c2 * 2, gate_channels, 1, bias=False),
            nn.BatchNorm2d(gate_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                gate_channels, gate_channels, 3, 1, 1,
                groups=gate_channels, bias=False
            ),
            nn.BatchNorm2d(gate_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(gate_channels, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        alpha_init = min(max(float(alpha_init), 1e-4), 1.0 - 1e-4)
        alpha_logit = math.log(alpha_init / (1.0 - alpha_init))
        self.alpha_logit = nn.Parameter(torch.tensor(alpha_logit, dtype=torch.float32))

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.detail_out.weight, mean=0.0, std=0.001)
        nn.init.zeros_(self.detail_out.bias)

        # Initial gate ~= 0.5
        final_gate_conv = self.gate[-2]
        nn.init.zeros_(final_gate_conv.weight)
        nn.init.zeros_(final_gate_conv.bias)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(
                f"HRDetailStem expects [B,C,H,W], got {tuple(x.shape)}"
            )

        # Standard YOLO shallow feature
        main = self.main_stem(x)

        # Explicit internal image enlargement
        x_hr = F.interpolate(
            x,
            scale_factor=self.scale,
            mode="bilinear",
            align_corners=False,
        )

        # Lightweight HR detail extraction
        hr = self.hr_in(x_hr)
        hr = self.hr_detail(hr)

        # Fold HR spatial information back to original grid
        detail = self.fold(hr)

        # Align to first stem output
        detail = self.detail_align(detail)
        detail = self.detail_out(detail)

        if detail.shape[-2:] != main.shape[-2:]:
            detail = F.interpolate(
                detail,
                size=main.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        # Learn where HR information should be injected
        gate = self.gate(torch.cat([main, detail.abs()], dim=1))

        alpha = torch.sigmoid(self.alpha_logit).to(
            dtype=main.dtype,
            device=main.device,
        )

        return main + alpha * gate * detail
