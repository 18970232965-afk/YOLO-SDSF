# Ultralytics YOLO 🚀
# P2DynamicTinyHead: P2-specific dynamic tiny-object detection pre-head

import torch
import torch.nn as nn


class P2DynamicTinyHead(nn.Module):
    """
    P2-specific Dynamic Tiny-object Head.

    This module is designed to refine the P2 feature before Detect.
    It should be used only for the P2 Detect branch.

    Input:
        x: enhanced P2 feature, [B, c1, H, W]

    Output:
        refined P2 feature for Detect, [B, c2, H, W]

    Design:
        1. Multi-receptive-field dynamic branches:
           - 3x3 depthwise conv: local detail
           - 5x5 depthwise conv: wider tiny-object context
           - dilated 3x3 depthwise conv: sparse context

        2. Dynamic branch selection:
           - image-level P2 context generates branch weights

        3. Task-aware feature modulation:
           - cls-like gate focuses semantic discrimination
           - reg-like gate focuses localization/detail response

        4. Residual output:
           - avoids over-suppression and keeps training stable
    """

    def __init__(self, c1, c2, e=0.5, beta=0.3, num_branches=3):
        super().__init__()

        self.num_branches = int(num_branches)
        self.beta = nn.Parameter(torch.tensor(float(beta)))

        c_mid = max(32, int(c2 * e))
        hidden = max(16, c_mid // 4)

        # Input projection
        self.in_proj = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Base local feature
        self.local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Dynamic multi-receptive-field branches
        branch_cfgs = [
            (3, 1),  # local detail
            (5, 1),  # wider local context
            (3, 2),  # dilated context
        ]

        branches = []
        for i in range(self.num_branches):
            k, d = branch_cfgs[i % len(branch_cfgs)]
            p = (k // 2) * d

            branches.append(
                nn.Sequential(
                    nn.Conv2d(
                        c_mid,
                        c_mid,
                        k,
                        1,
                        p,
                        dilation=d,
                        groups=c_mid,
                        bias=False,
                    ),
                    nn.BatchNorm2d(c_mid),
                    nn.SiLU(inplace=True),

                    nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(c_mid),
                    nn.SiLU(inplace=True),
                )
            )

        self.branches = nn.ModuleList(branches)

        # Dynamic branch weight generator
        self.branch_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, self.num_branches, 1, 1, 0, bias=True),
        )

        # Start from uniform branch selection
        nn.init.zeros_(self.branch_weight[-1].weight)
        nn.init.zeros_(self.branch_weight[-1].bias)

        # Task-aware gates
        self.cls_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.reg_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Fuse local + dynamic + task-aware features
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
        )

        self.shortcut = (
            nn.Identity()
            if c1 == c2
            else nn.Conv2d(c1, c2, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        feat = self.in_proj(x)
        local = self.local(feat)

        # Dynamic branch selection
        logits = self.branch_weight(feat)  # [B, K, 1, 1]
        weights = torch.softmax(logits, dim=1)

        branch_outs = []
        for branch in self.branches:
            branch_outs.append(branch(feat))

        # [B, K, C, H, W]
        branch_outs = torch.stack(branch_outs, dim=1)
        weights = weights.view(x.shape[0], self.num_branches, 1, 1, 1)

        dynamic_feat = (branch_outs * weights).sum(dim=1)

        # Task-aware modulation
        cls_feat = dynamic_feat * (1.0 + 0.3 * self.cls_gate(dynamic_feat))
        reg_feat = dynamic_feat * (1.0 + 0.3 * self.reg_gate(dynamic_feat))

        fused = self.fuse(torch.cat([local, cls_feat, reg_feat], dim=1))

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = local + beta * fused
        out = self.out_proj(out)

        return self.act(out + self.shortcut(x))