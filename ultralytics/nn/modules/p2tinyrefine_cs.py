# Ultralytics YOLO 🚀
# P2TinyRefineCS: Channel-Selective Tiny Refinement for P2 small-object feature

import math
import torch
import torch.nn as nn


class ConvBN(nn.Module):
    """Conv + BN, no activation."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)

    def forward(self, x):
        return self.bn(self.conv(x))


class CBR(nn.Module):
    """Conv + BN + SiLU."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(c1, c2, k, s, p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class P2TinyRefineCS(nn.Module):
    """
    P2TinyRefineCS: Channel-Selective Tiny Refinement.

    Motivation:
        Your experiments show:
            beta=0.35 works best,
            beta=0.40 becomes too strong,
            spatial gate version hurts APs.

        Therefore, instead of using one scalar beta for all channels,
        this module learns a separate residual strength for each channel.

    Original idea:
        out = x + beta * detail

    This version:
        out = x + alpha_c * detail

        alpha_c is learnable and channel-wise:
            alpha_c shape = [1, C, 1, 1]

    Args:
        c1: input channels, inserted by parse_model
        c2: output channels
        e: hidden expansion ratio
        beta_init: initial channel-wise residual strength
    """

    def __init__(self, c1, c2, e=0.5, beta_init=0.35):
        super().__init__()

        self.c1 = int(c1)
        self.c2 = int(c2)

        hidden = max(32, int(c2 * e))

        # Align channels if needed.
        self.proj = CBR(c1, c2, k=1, s=1) if c1 != c2 else nn.Identity()

        # Lightweight local detail branch.
        # Keep it simple and stable: no spatial gate, no attention.
        self.detail = nn.Sequential(
            CBR(c2, hidden, k=1, s=1),
            CBR(hidden, hidden, k=3, s=1, g=hidden),
            ConvBN(hidden, c2, k=1, s=1),
        )

        # Channel-wise learnable beta.
        # Use sigmoid(logit) to constrain alpha_c into (0, 1).
        beta_init = float(beta_init)
        beta_init = min(max(beta_init, 1e-4), 1.0 - 1e-4)
        init_logit = math.log(beta_init / (1.0 - beta_init))

        self.alpha_logit = nn.Parameter(
            torch.full((1, c2, 1, 1), init_logit, dtype=torch.float32)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        x = self.proj(x)

        detail = self.detail(x)

        # alpha_c: [1, C, 1, 1], each channel learns its own refinement strength.
        alpha_c = torch.sigmoid(self.alpha_logit)

        out = x + alpha_c * detail

        return self.act(out)