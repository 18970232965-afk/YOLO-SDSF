# Ultralytics YOLO 🚀
# P2TinyRefinePlus / TGDR: Tiny-object Guided Detail Refinement

import torch
import torch.nn as nn
import torch.nn.functional as F


class P2TinyRefinePlus(nn.Module):
    """
    TGDR: Tiny-object Guided Detail Refinement.

    Input:
        x: enhanced P2 feature, [B, c1, H, W]

    Output:
        refined P2 feature for Detect, [B, c2, H, W]

    Core idea:
        1. Keep local detail refinement like P2TinyRefine.
        2. Add a tiny-object heatmap head.
        3. Use the predicted tiny heatmap to guide local detail enhancement.
        4. The heatmap is supervised by tiny-object Gaussian targets in loss.py.

    Important:
        self.tiny_logits will be collected by loss.py for auxiliary supervision.
    """

    def __init__(
        self,
        c1,
        c2,
        e=0.5,
        beta=0.30,
        guide_gain=0.35,
        aux_weight=0.15,
        small_thr=32.0,
    ):
        super().__init__()

        c_mid = max(32, int(c2 * e))
        hidden = max(16, c_mid // 4)

        self.beta = nn.Parameter(torch.tensor(float(beta)))
        self.guide_gain = nn.Parameter(torch.tensor(float(guide_gain)))

        # Used by auxiliary loss
        self.enable_tiny_aux = True
        self.aux_weight = float(aux_weight)
        self.small_thr = float(small_thr)
        self.tiny_logits = None

        # Input projection
        self.in_proj = nn.Sequential(
            nn.Conv2d(c1, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Local detail branch
        self.local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Tiny-detail high-frequency branch
        self.detail_fuse = nn.Sequential(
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

        # Tiny heatmap prediction head
        # Output: [B, 1, H, W]
        self.tiny_head = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
        )

        # Initialize tiny head as neutral:
        # sigmoid(0)=0.5, so guide_scale initially equals 1.0
        nn.init.zeros_(self.tiny_head[-1].weight)
        nn.init.zeros_(self.tiny_head[-1].bias)

        # Detail background suppression gate
        self.bg_gate = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Fuse local + guided detail
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
        )

        self.shortcut = (
            nn.Identity()
            if c1 == c2
            else nn.Sequential(
                nn.Conv2d(c1, c2, 1, 1, 0, bias=False),
                nn.BatchNorm2d(c2),
            )
        )

        self.act = nn.SiLU(inplace=True)

    def __getstate__(self):
        """
        Avoid deepcopy error when Ultralytics creates EMA.

        self.tiny_logits is a non-leaf tensor with computation graph during training.
        It should not be copied into EMA model.
        """
        state = self.__dict__.copy()
        state["tiny_logits"] = None
        return state

    def forward(self, x):
        feat = self.in_proj(x)
        local = self.local(feat)

        # Multi-scale tiny detail extraction
        bg3 = F.avg_pool2d(feat, kernel_size=3, stride=1, padding=1)
        bg5 = F.avg_pool2d(feat, kernel_size=5, stride=1, padding=2)

        high3 = feat - bg3
        high5 = feat - bg5

        # Difference between two high-frequency responses
        # Helps suppress broad background edges.
        high_diff = high3 - high5

        detail = self.detail_fuse(torch.cat([high3, high5, high_diff], dim=1))

        # Tiny-object heatmap prediction
        tiny_in = torch.cat([local, torch.abs(detail)], dim=1)
        tiny_logits = self.tiny_head(tiny_in)

        # Save logits only for training loss.
        # Do not keep stale tensors during eval / EMA copy.
        if self.training and torch.is_grad_enabled():
            self.tiny_logits = tiny_logits
        else:
            self.tiny_logits = None

        tiny_prob = torch.sigmoid(tiny_logits)

        # Tiny-guided detail enhancement.
        # When tiny_prob=0.5, scale=1.0, so initial behavior is stable.
        guide_gain = torch.clamp(self.guide_gain, 0.0, 1.0)
        guide_scale = 1.0 + guide_gain * (tiny_prob - 0.5) * 2.0

        # Background suppression.
        # It avoids enhancing all high-frequency background details.
        bg_supp = self.bg_gate(torch.cat([local, torch.abs(detail)], dim=1))

        guided_detail = detail * guide_scale * bg_supp

        fused = self.fuse(torch.cat([local, guided_detail], dim=1))

        beta = torch.clamp(self.beta, 0.0, 1.0)

        out = local + beta * fused
        out = self.out_proj(out)

        return self.act(out + self.shortcut(x))