import torch
import torch.nn as nn


class DroneAttention(nn.Module):
    """
    Lightweight channel-spatial attention for small-object dense scenes.
    Good fit for YOLO11s on VisDrone.
    """

    def __init__(self, c1: int, spatial_kernel: int = 7, eca_kernel: int = 3, residual: bool = True):
        super().__init__()
        assert spatial_kernel in (3, 5, 7), "spatial_kernel must be 3, 5, or 7"
        assert eca_kernel % 2 == 1, "eca_kernel must be odd"

        self.residual = residual
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # ECA-style channel attention
        self.eca = nn.Conv1d(
            in_channels=1,
            out_channels=1,
            kernel_size=eca_kernel,
            padding=(eca_kernel - 1) // 2,
            bias=False,
        )

        # CBAM-style spatial attention
        self.spatial = nn.Conv2d(
            in_channels=2,
            out_channels=1,
            kernel_size=spatial_kernel,
            padding=spatial_kernel // 2,
            bias=False,
        )

        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        # -------- Channel attention --------
        # x: [B, C, H, W]
        ca = self.avg_pool(x).squeeze(-1).transpose(-1, -2)   # [B, 1, C]
        ca = self.eca(ca).transpose(-1, -2).unsqueeze(-1)     # [B, C, 1, 1]
        ca = self.act(ca)

        # -------- Spatial attention --------
        avg_out = torch.mean(x, dim=1, keepdim=True)           # [B, 1, H, W]
        max_out, _ = torch.max(x, dim=1, keepdim=True)         # [B, 1, H, W]
        sa = self.act(self.spatial(torch.cat([avg_out, max_out], dim=1)))  # [B, 1, H, W]

        out = x * ca * sa
        return out + identity if self.residual else out