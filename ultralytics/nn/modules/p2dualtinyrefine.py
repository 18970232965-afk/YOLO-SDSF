# Ultralytics YOLO 🚀
# P2DualTinyRefine: fuse raw P2 detail and OGCF-enhanced P2 context for P2 Detect only

import torch
import torch.nn as nn
import torch.nn.functional as F


class P2DualTinyRefine(nn.Module):
    """
    P2DualTinyRefine.

    Input:
        x = [raw_p2, ctx_p2]

        raw_p2: layer 19, before OGCF, stronger local detail
        ctx_p2: layer 20, after OGCF, stronger semantic context

    Output:
        refined P2 feature for P2 Detect only

    This module should only feed the P2 detection head.
    The following PAN downsampling path should still start from ctx_p2, not refined P2.
    """

    def __init__(self, c_raw, c_ctx, c_out=None, e=0.5, beta=0.3):
        super().__init__()

        c_out = c_ctx if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # Raw P2 detail projection
        self.raw_proj = nn.Sequential(
            nn.Conv2d(c_raw, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # OGCF P2 semantic projection
        self.ctx_proj = nn.Sequential(
            nn.Conv2d(c_ctx, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Context branch: stable semantic-local representation
        self.ctx_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Detail branch from raw P2 high-frequency difference
        self.detail_branch = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Detail-context gate
        self.gate = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Learnable detail strength
        self.beta = nn.Parameter(torch.tensor(float(beta)))

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_ctx == c_out
            else nn.Conv2d(c_ctx, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2DualTinyRefine input must be [raw_p2, ctx_p2]"

        raw_p2, ctx_p2 = x

        # align size if needed
        if raw_p2.shape[-2:] != ctx_p2.shape[-2:]:
            raw_p2 = F.interpolate(
                raw_p2,
                size=ctx_p2.shape[-2:],
                mode="nearest",
            )

        raw = self.raw_proj(raw_p2)
        ctx = self.ctx_local(self.ctx_proj(ctx_p2))

        # raw P2 high-frequency detail
        avg3 = F.avg_pool2d(raw, kernel_size=3, stride=1, padding=1)
        avg5 = F.avg_pool2d(raw, kernel_size=5, stride=1, padding=2)

        diff3 = raw - avg3
        diff5 = raw - avg5

        detail = self.detail_branch(torch.cat([raw, diff3, diff5], dim=1))

        # soft gate: use ctx to avoid enhancing background noise too much
        gate = self.gate(torch.cat([detail, ctx], dim=1))
        detail = detail * (1.0 + 0.3 * gate)

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = ctx + beta * detail
        out = self.out_proj(out)

        return self.act(out + self.shortcut(ctx_p2))