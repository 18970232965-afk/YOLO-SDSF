# Ultralytics YOLO 🚀
# P2TinyRefineV2 / TADR: Tiny-Aware Detail Refinement for P2 small-object feature

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class P2TinyRefineV2(nn.Module):
    """
    P2TinyRefineV2 / TADR: Tiny-Aware Detail Refinement.

    Input:
        P2 feature, usually from P2MSFGatedFusion.

    Difference from original P2TinyRefine:
        Original:
            out = x + beta * detail

        V2:
            out = x + beta * tiny_gate * detail

        But for stable training, tiny_gate is initialized as neutral:
            mod = 0.5 + sigmoid(gate_logits)
            initial mod ≈ 1.0

        So the module starts close to normal detail refinement,
        then learns to enhance tiny-object regions and suppress background details.

    Args:
        c1: input channels, automatically inserted by parse_model
        c2: output channels
        e: hidden expansion ratio
        beta: detail refinement strength
    """

    def __init__(self, c1, c2, e=0.5, beta=0.35):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)

        hidden = max(32, int(c2 * e))
        gate_hidden = max(8, c2 // 16)

        # Learnable but clamped refinement strength.
        self.beta = nn.Parameter(torch.tensor(float(beta)))

        # Align input channels if needed.
        self.proj = CBR(c1, c2, k=1, s=1) if c1 != c2 else nn.Identity()

        # Multi-scale local detail branch.
        # 3x3 focuses on tiny edge/texture.
        # 5x5 captures slightly larger local structure.
        self.dw3 = CBR(c2, c2, k=3, s=1, g=c2)
        self.dw5 = CBR(c2, c2, k=5, s=1, g=c2)

        self.detail_fuse = nn.Sequential(
            CBR(c2 * 2, hidden, k=1, s=1),
            CBR(hidden, hidden, k=3, s=1, g=hidden),
            nn.Conv2d(hidden, c2, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c2),
        )

        # Tiny-aware spatial gate.
        # Uses:
        #   avg response
        #   max response
        #   local contrast response
        self.gate = nn.Sequential(
            CBR(3, gate_hidden, k=3, s=1),
            CBR(gate_hidden, gate_hidden, k=3, s=1, g=gate_hidden),
            nn.Conv2d(gate_hidden, 1, kernel_size=1, stride=1, padding=0, bias=True),
        )

        # Initialize gate as neutral:
        # sigmoid(0) = 0.5, mod = 0.5 + 0.5 = 1.0
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

        # Output smoothing.
        self.out = CBR(c2, c2, k=1, s=1)
        self.act = nn.SiLU(inplace=True)

    def _tiny_gate(self, x):
        """
        Build tiny-aware spatial gate.

        x: [B, C, H, W]
        return: [B, 1, H, W]
        """

        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.amax(x, dim=1, keepdim=True)

        # Local contrast: tiny targets often appear as local response changes.
        local_mean = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        contrast_map = torch.mean(torch.abs(x - local_mean), dim=1, keepdim=True)

        gate_input = torch.cat([avg_map, max_map, contrast_map], dim=1)

        gate = torch.sigmoid(self.gate(gate_input))

        # Neutral initialized modulation:
        # background can be suppressed toward 0.5
        # tiny regions can be enhanced toward 1.5
        mod = 0.5 + gate

        return mod

    def forward(self, x):
        x = self.proj(x)

        d3 = self.dw3(x)
        d5 = self.dw5(x)

        detail = self.detail_fuse(torch.cat([d3, d5], dim=1))

        tiny_mod = self._tiny_gate(x)

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = x + beta * tiny_mod * detail
        out = self.out(out)

        return self.act(out)