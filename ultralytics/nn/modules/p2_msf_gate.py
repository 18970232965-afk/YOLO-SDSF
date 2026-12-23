# Ultralytics YOLO 🚀
# P2MSFGatedFusion: P2 Multi-Source Gated Fusion for tiny-object detection

import math
import torch
import torch.nn as nn


class CBR(nn.Module):
    """Conv + BN + SiLU"""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class P2MSFGatedFusion(nn.Module):
    """
    P2-MSGF: P2 Multi-Source Gated Fusion.

    Input:
        x = Concat([OverLoCK_P2, Neck_P2, Backbone_P2])

    Default channel split:
        OverLoCK_P2: 128
        Neck_P2:     128
        Backbone_P2: 256

    Output:
        fused P2 feature, [B, c2, H, W]

    Why:
        Original P2-MSF directly concat all sources.
        This module learns soft spatial weights for each source,
        reducing shallow-background noise from backbone P2.
    """

    def __init__(
        self,
        c1,
        c2,
        c_ctx=128,
        c_neck=128,
        c_raw=256,
        e=0.5,
        beta=0.25,
    ):
        super().__init__()

        self.c_ctx = int(c_ctx)
        self.c_neck = int(c_neck)
        self.c_raw = int(c_raw)

        expected_c1 = self.c_ctx + self.c_neck + self.c_raw
        if c1 != expected_c1:
            raise ValueError(
                f"P2MSFGatedFusion channel mismatch: got c1={c1}, "
                f"but expected {expected_c1} = {self.c_ctx}+{self.c_neck}+{self.c_raw}. "
                f"Please check Concat inputs."
            )

        hidden = max(32, int(c2 * e))
        gate_hidden = max(16, c2 // 4)

        self.beta = nn.Parameter(torch.tensor(float(beta)))

        # Project each source to the same channel number.
        self.proj_ctx = CBR(self.c_ctx, c2, k=1, s=1)
        self.proj_neck = CBR(self.c_neck, c2, k=1, s=1)
        self.proj_raw = CBR(self.c_raw, c2, k=1, s=1)

        # Spatial soft gate for 3 sources.
        self.gate = nn.Sequential(
            CBR(c2 * 3, gate_hidden, k=1, s=1),
            CBR(gate_hidden, gate_hidden, k=3, s=1, g=gate_hidden),
            nn.Conv2d(gate_hidden, 3, kernel_size=1, stride=1, padding=0, bias=True),
        )

        # Initialize gate to prefer OverLoCK P2 first.
        # softmax(log([0.60, 0.25, 0.15])) = [0.60, 0.25, 0.15]
        nn.init.zeros_(self.gate[-1].weight)
        with torch.no_grad():
            init_prob = torch.tensor([0.60, 0.25, 0.15], dtype=torch.float32)
            self.gate[-1].bias.copy_(torch.log(init_prob))

        # Local detail refinement after gated fusion.
        self.local_refine = nn.Sequential(
            CBR(c2, c2, k=3, s=1, g=c2),
            CBR(c2, c2, k=1, s=1),
        )

        # Channel mixing after fusion.
        self.out_proj = nn.Sequential(
            CBR(c2 * 2, hidden, k=1, s=1),
            CBR(hidden, hidden, k=3, s=1, g=hidden),
            nn.Conv2d(hidden, c2, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c2),
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x_ctx, x_neck, x_raw = torch.split(
            x,
            [self.c_ctx, self.c_neck, self.c_raw],
            dim=1,
        )

        f_ctx = self.proj_ctx(x_ctx)
        f_neck = self.proj_neck(x_neck)
        f_raw = self.proj_raw(x_raw)

        gate_logits = self.gate(torch.cat([f_ctx, f_neck, f_raw], dim=1))
        gate = torch.softmax(gate_logits, dim=1)

        w_ctx = gate[:, 0:1]
        w_neck = gate[:, 1:2]
        w_raw = gate[:, 2:3]

        fused = w_ctx * f_ctx + w_neck * f_neck + w_raw * f_raw

        detail = self.local_refine(fused)

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = self.out_proj(torch.cat([fused, beta * detail], dim=1))

        # Residual uses OverLoCK P2 as the stable main branch.
        return self.act(out + f_ctx)