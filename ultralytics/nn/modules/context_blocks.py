import torch
import torch.nn as nn
import torch.nn.functional as F


class CEDLite(nn.Module):
    """
    RemDet-inspired lightweight Context Enhanced block for small-object branch.
    Designed for P2/P3 features in YOLO-style neck/head.

    Input:  [B, C, H, W]
    Output: [B, C, H, W]
    """

    def __init__(self, c, e=0.5):
        super().__init__()
        c_mid = max(32, int(c * e))

        # local branch
        self.local1 = nn.Conv2d(c, c_mid, 1, 1, 0, bias=False)
        self.local2 = nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False)
        self.local_bn = nn.BatchNorm2d(c_mid)

        # context branch
        self.ctx_pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.ctx1 = nn.Conv2d(c, c_mid, 1, 1, 0, bias=False)
        self.ctx2 = nn.Conv2d(c_mid, c_mid, 5, 1, 2, groups=c_mid, bias=False)
        self.ctx_bn = nn.BatchNorm2d(c_mid)

        # fusion + channel guidance
        self.fuse = nn.Conv2d(c_mid * 2, c, 1, 1, 0, bias=False)
        self.fuse_bn = nn.BatchNorm2d(c)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.attn = nn.Sequential(
            nn.Conv2d(c, max(16, c // 4), 1, 1, 0),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, c // 4), c, 1, 1, 0),
            nn.Sigmoid(),
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        # local path
        x_local = self.local1(x)
        x_local = self.local2(x_local)
        x_local = self.act(self.local_bn(x_local))

        # context path
        x_ctx = self.ctx_pool(x)
        x_ctx = self.ctx1(x_ctx)
        x_ctx = self.ctx2(x_ctx)
        x_ctx = self.act(self.ctx_bn(x_ctx))

        # fuse
        y = torch.cat([x_local, x_ctx], dim=1)
        y = self.fuse(y)
        y = self.fuse_bn(y)

        # channel guidance
        w = self.attn(self.gap(y))
        y = y * w

        # residual
        return self.act(y + x)
    
class P2P3ContextGate(nn.Module):
    """
    Cross-layer context gate for small-object branch.

    Input:
        x = [p2, p3]
        p2: high-resolution detail feature
        p3: lower-resolution semantic context feature

    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        # P2 local detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 semantic context branch
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # spatial-channel gate
        self.gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3ContextGate input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(p3_feat, size=p2_feat.shape[-2:], mode="nearest")

        fuse = self.fuse(torch.cat([p2_feat, p3_feat], dim=1))
        gate = self.gate(fuse)

        # let p3 semantic context guide p2
        out = p2_feat + gate * p3_feat
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34ContextGate(nn.Module):
    """
    Multi-source context gate for small-object branch.

    Inputs:
        x = [p2, p3, p4]
        p2: high-resolution detail feature
        p3: mid-level semantic context
        p4: larger-receptive-field global context

    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        # P2 detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 context branch
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P4 context branch
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # fuse
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # spatial gates for P3 and P4
        self.spatial_gate = nn.Conv2d(c_mid, 2, 3, 1, 1, bias=True)

        # channel gates for P3 and P4
        self.gap = nn.AdaptiveAvgPool2d(1)
        hidden = max(16, c_mid // 4)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34ContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        p3_feat = F.interpolate(p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False)
        p3_feat = self.p3_align(p3_feat)

        p4_feat = self.p4_proj(p4)
        p4_feat = F.interpolate(p4_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False)
        p4_feat = self.p4_align(p4_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_feat, p4_feat], dim=1))

        # spatial gates
        gs = torch.sigmoid(self.spatial_gate(fuse))   # [B, 2, H, W]
        g3s = gs[:, 0:1, :, :]
        g4s = gs[:, 1:2, :, :]

        # channel gates
        gc = self.channel_gate(self.gap(fuse))        # [B, 2*c_mid, 1, 1]
        g3c, g4c = torch.chunk(gc, 2, dim=1)

        ctx3 = p3_feat * g3s * g3c
        ctx4 = p4_feat * g4s * g4c
        out = p2_feat + ctx3 + ctx4
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P3DualRangeContextGate(nn.Module):
    """
    Scale-decoupled selective context fusion for small-object branch.

    Input:
        x = [p2, p3]
    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        # P2 local detail
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # shared P3 projection
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # dual-range context branches
        self.p3_near = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_far = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 3, dilation=3, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # fusion hint
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # competition routing: near vs far
        self.route = nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True)

        # spatial guide from p2/fuse
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_mid, 1, 3, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # channel gate
        hidden = max(16, c_mid // 4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3DualRangeContextGate input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )

        p3_near = self.p3_near(p3_feat)
        p3_far = self.p3_far(p3_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_near, p3_far], dim=1))

        # routing weights
        route = torch.softmax(self.route(fuse), dim=1)  # [B,2,H,W]
        w_near = route[:, 0:1, :, :]
        w_far = route[:, 1:2, :, :]

        # spatial + channel guidance
        g_spatial = self.spatial_gate(fuse)             # [B,1,H,W]
        g_channel = self.channel_gate(self.gap(fuse))   # [B,C,1,1]

        ctx = w_near * p3_near + w_far * p3_far
        ctx = ctx * g_spatial * g_channel

        out = p2_feat + ctx
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))


class P2P3BiAlignDualContext(nn.Module):
    """
    Bidirectional aligned dual-context fusion for the small-object branch.

    Input:
        x = [p2, p3]
    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_near = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_far = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 5, 1, 2, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.route = nn.Conv2d(c_mid, 3, 1, 1, 0, bias=True)

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_mid, 1, 3, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        hidden = max(16, c_mid // 4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Use the enhanced P2 as a lightweight feedback signal to calibrate P3 semantics.
        self.p2_feedback = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 2, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_feedback_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3BiAlignDualContext input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        p3_near = self.p3_near(p3_feat)
        p3_far = self.p3_far(p3_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_near, p3_far], dim=1))

        route = torch.softmax(self.route(fuse), dim=1)  # [B,3,H,W]
        w_detail = route[:, 0:1, :, :]
        w_near = route[:, 1:2, :, :]
        w_far = route[:, 2:3, :, :]

        guide = self.spatial_gate(fuse) * self.channel_gate(self.gap(fuse))
        ctx = (w_detail * p2_feat + w_near * p3_near + w_far * p3_far) * guide

        out = p2_feat + ctx

        # Keep feedback internal so the YAML interface stays compatible with a single P2 output.
        p2_fb = self.p2_feedback(out)
        if p2_fb.shape[-2:] != p3.shape[-2:]:
            p2_fb = F.interpolate(p2_fb, size=p3.shape[-2:], mode="bilinear", align_corners=False)
        _ = self.p3_feedback_gate(p2_fb)

        out = self.out_proj(out)
        return self.act(out + self.shortcut(p2))


class P2P3PKICandidateContextGate(nn.Module):
    """
    Candidate-aware poly-kernel context fusion for the small-object branch.

    Input:
        x = [p2, p3]
    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_k3 = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_k5 = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 5, 1, 2, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_k7 = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 7, 1, 3, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Candidate-aware prior from the high-resolution branch.
        self.candidate_prior = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.route = nn.Conv2d(c_mid, 3, 1, 1, 0, bias=True)

        # Light CAA-style guidance with decoupled horizontal/vertical context.
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.caa_reduce = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
        )
        self.caa_h = nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True)
        self.caa_w = nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3PKICandidateContextGate input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        p3_k3 = self.p3_k3(p3_feat)
        p3_k5 = self.p3_k5(p3_feat)
        p3_k7 = self.p3_k7(p3_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_k3, p3_k5, p3_k7], dim=1))
        route = torch.softmax(self.route(fuse), dim=1)
        w3 = route[:, 0:1, :, :]
        w5 = route[:, 1:2, :, :]
        w7 = route[:, 2:3, :, :]

        cand = self.candidate_prior(p2_feat)

        h_ctx = self.caa_reduce(self.pool_h(fuse))
        w_ctx = self.caa_reduce(self.pool_w(fuse))
        h_attn = torch.sigmoid(self.caa_h(h_ctx))
        w_attn = torch.sigmoid(self.caa_w(w_ctx))
        spatial_guide = h_attn * w_attn

        channel_guide = self.channel_gate(self.gap(fuse))

        ctx = w3 * p3_k3 + w5 * p3_k5 + w7 * p3_k7
        ctx = ctx * cand * spatial_guide * channel_guide

        out = p2_feat + ctx
        out = self.out_proj(out)
        return self.act(out + self.shortcut(p2))


class P2P3SparseOTContextGate(nn.Module):
    """
    Sparse optimal-transport context fusion for APs-oriented small-object enhancement.

    Input:
        x = [p2, p3]
    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5, ot_stride=4, sinkhorn_iter=3, tau=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        self.ot_stride = max(2, int(ot_stride))
        self.sinkhorn_iter = max(1, int(sinkhorn_iter))
        self.tau = tau

        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.candidate_prior = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.q_proj = nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False)
        self.k_proj = nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False)
        self.v_proj = nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False)

        self.cost_bias = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
        )

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(c_mid, 1, 3, 1, 1, bias=True),
            nn.Sigmoid(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def _sinkhorn(self, logits, mu, nu):
        eps = 1e-6
        dtype = logits.dtype
        mu = mu.to(dtype)
        nu = nu.to(dtype)
        K = torch.exp(logits / self.tau).to(dtype)
        u = torch.ones_like(mu, dtype=dtype)
        v = torch.ones_like(nu, dtype=dtype)
        for _ in range(self.sinkhorn_iter):
            u = mu / (torch.matmul(K, v.unsqueeze(-1)).squeeze(-1) + eps)
            v = nu / (torch.matmul(K.transpose(1, 2), u.unsqueeze(-1)).squeeze(-1) + eps)
        return u.unsqueeze(-1) * K * v.unsqueeze(1)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3SparseOTContextGate input must be [p2, p3]"

        p2, p3 = x
        p2_feat = self.p2_local(self.p2_reduce(p2))
        dtype = p2_feat.dtype

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        cand = self.candidate_prior(p2_feat)

        p2_pool = F.avg_pool2d(p2_feat, kernel_size=self.ot_stride, stride=self.ot_stride)
        p3_pool = F.avg_pool2d(p3_feat, kernel_size=self.ot_stride, stride=self.ot_stride)
        cand_pool = F.avg_pool2d(cand, kernel_size=self.ot_stride, stride=self.ot_stride)

        q = self.q_proj(p2_pool)
        k = self.k_proj(p3_pool)
        v = self.v_proj(p3_pool)

        b, c, h, w = q.shape
        n = h * w
        q_flat = q.flatten(2).transpose(1, 2).to(dtype)  # [B, N, C]
        k_flat = k.flatten(2).transpose(1, 2).to(dtype)
        v_flat = v.flatten(2).transpose(1, 2).to(dtype)

        q_norm = F.normalize(q_flat, dim=-1)
        k_norm = F.normalize(k_flat, dim=-1)
        sim = torch.matmul(q_norm, k_norm.transpose(1, 2))

        q_grid = torch.stack(
            torch.meshgrid(
                torch.linspace(-1, 1, h, device=q.device),
                torch.linspace(-1, 1, w, device=q.device),
                indexing="ij",
            ),
            dim=0,
        ).unsqueeze(0).to(dtype)
        q_grid = q_grid.repeat(b, 1, 1, 1)
        q_grid_flat = q_grid.flatten(2).transpose(1, 2)
        geo = torch.cdist(q_grid_flat, q_grid_flat, p=2)

        bias = self.cost_bias(torch.cat([p2_pool, p3_pool], dim=1)).flatten(2)
        bias = bias.transpose(1, 2)
        cost = (1.0 - sim) + 0.1 * geo.to(dtype) + 0.05 * bias.abs().to(dtype)
        logits = -cost

        mu = cand_pool.flatten(2).squeeze(1).to(dtype) + 1e-4
        mu = mu / mu.sum(dim=1, keepdim=True)

        nu = v_flat.norm(dim=-1).to(dtype) + 1e-4
        nu = nu / nu.sum(dim=1, keepdim=True)

        plan = self._sinkhorn(logits, mu, nu)
        ctx_tokens = torch.matmul(plan.to(dtype), v_flat)
        ctx = ctx_tokens.transpose(1, 2).reshape(b, c, h, w)
        ctx = F.interpolate(ctx, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False)

        guide = cand * self.spatial_gate(p2_feat + p3_feat) * self.channel_gate(self.gap(p2_feat + p3_feat))
        mixed = self.mix(torch.cat([p2_feat, ctx * guide], dim=1))

        out = self.out_proj(p2_feat + mixed)
        return self.act(out + self.shortcut(p2))


class P2P3SOAwareContextGate(nn.Module):
    """
    Small-object-aware P2-P3 context gate.

    Input:
        x = [p2, p3]
    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_context = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 5, 1, 2, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.prior_head = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 3, 1, 1, bias=True),
        )
        self.context_route = nn.Conv2d(c_mid * 3, 2, 1, 1, 0, bias=True)
        self.gate = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3SOAwareContextGate input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        p3_local = self.p3_local(p3_feat)
        p3_context = self.p3_context(p3_feat)

        prior_logits = self.prior_head(torch.cat([p2_feat, p3_feat], dim=1))
        prior = torch.sigmoid(prior_logits)

        route_feat = torch.cat([p2_feat, p3_local, p3_context], dim=1)
        route = torch.softmax(self.context_route(route_feat), dim=1)
        ctx = route[:, 0:1] * p3_local + route[:, 1:2] * p3_context
        ctx = ctx * prior * self.gate(route_feat) * self.channel_gate(self.gap(route_feat))

        out = p2_feat + ctx
        out = self.out_proj(out)
        return self.act(out + self.shortcut(p2))


class P2P3ResidualContextGate(nn.Module):
    """
    Residual P2-P3 context refinement for APs-oriented small-object detection.

    Input:
        x = [p2, p3]
    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Keep the proven p3ctx path as the stable semantic guidance branch.
        self.base_fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.base_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.ctx_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.ctx_mid = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 5, 1, 2, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.ctx_route = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        self.refine_gate = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.gamma = nn.Parameter(torch.tensor(0.0))
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3ResidualContextGate input must be [p2, p3]"

        p2, p3 = x
        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        base = self.base_fuse(torch.cat([p2_feat, p3_feat], dim=1))
        base_ctx = self.base_gate(base) * p3_feat

        ctx_local = self.ctx_local(p3_feat)
        ctx_mid = self.ctx_mid(p3_feat)
        route_feat = torch.cat([p2_feat, ctx_local, ctx_mid], dim=1)
        route = torch.softmax(self.ctx_route(route_feat), dim=1)
        refine_ctx = route[:, 0:1] * ctx_local + route[:, 1:2] * ctx_mid
        refine_ctx = refine_ctx * self.refine_gate(route_feat) * self.channel_gate(self.gap(route_feat))

        out = p2_feat + base_ctx + self.gamma.tanh() * refine_ctx
        out = self.out_proj(out)
        return self.act(out + self.shortcut(p2))


class LiteDySample(nn.Module):
    """Lightweight dynamic point-sampling upsampler."""

    def __init__(self, c, scale=2, groups=4, offset_range=0.25):
        super().__init__()
        self.scale = scale
        self.groups = max(1, min(groups, c))
        self.offset_range = offset_range
        self.offset = nn.Conv2d(c, 2 * self.groups * scale * scale, 1, 1, 0)
        nn.init.normal_(self.offset.weight, std=0.001)
        nn.init.constant_(self.offset.bias, 0.0)

    def forward(self, x, size=None):
        b, c, h, w = x.shape
        target_h = h * self.scale if size is None else size[0]
        target_w = w * self.scale if size is None else size[1]

        offset = self.offset(x)
        offset = F.pixel_shuffle(offset, self.scale)
        offset = offset.view(b, 2, self.groups, target_h, target_w)
        offset = offset.permute(0, 2, 3, 4, 1).contiguous()
        offset = torch.tanh(offset) * self.offset_range

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, target_h, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, target_w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        base_grid = torch.stack((xx, yy), dim=-1).view(1, 1, target_h, target_w, 2)

        offset_x = offset[..., 0] * (2.0 / max(target_w - 1, 1))
        offset_y = offset[..., 1] * (2.0 / max(target_h - 1, 1))
        grid = base_grid + torch.stack((offset_x, offset_y), dim=-1)
        grid = grid.view(b * self.groups, target_h, target_w, 2)

        if c % self.groups == 0:
            x_group = x.view(b * self.groups, c // self.groups, h, w)
            y = F.grid_sample(x_group, grid, mode="bilinear", padding_mode="border", align_corners=True)
            return y.view(b, c, target_h, target_w)

        y = F.grid_sample(x, grid[:, :target_h, :target_w], mode="bilinear", padding_mode="border", align_corners=True)
        return y


class P2P3DySampleContextGate(nn.Module):
    """
    P2-P3 context gate with dynamic P3-to-P2 upsampling.

    Input:
        x = [p2, p3]
    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_upsample = LiteDySample(c_mid, scale=2, groups=4, offset_range=0.35)
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )
        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "P2P3DySampleContextGate input must be [p2, p3]"

        p2, p3 = x
        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = self.p3_upsample(p3_feat, size=p2_feat.shape[-2:])
        p3_feat = self.p3_align(p3_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_feat], dim=1))
        gate = self.gate(fuse)

        out = p2_feat + gate * p3_feat
        out = self.out_proj(out)
        return self.act(out + self.shortcut(p2))


class CoordAttLite(nn.Module):
    """
    Lightweight Coordinate Attention
    """
    def __init__(self, c, reduction=16):
        super().__init__()
        hidden = max(8, c // reduction)

        self.conv1 = nn.Conv2d(c, hidden, 1, 1, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.act = nn.SiLU(inplace=True)

        self.conv_h = nn.Conv2d(hidden, c, 1, 1, 0, bias=True)
        self.conv_w = nn.Conv2d(hidden, c, 1, 1, 0, bias=True)

    def forward(self, x):
        identity = x
        n, c, h, w = x.size()

        x_h = F.adaptive_avg_pool2d(x, (h, 1))              # [B,C,H,1]
        x_w = F.adaptive_avg_pool2d(x, (1, w)).permute(0, 1, 3, 2)  # [B,C,W,1]

        y = torch.cat([x_h, x_w], dim=2)                    # [B,C,H+W,1]
        y = self.act(self.bn1(self.conv1(y)))

        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)

        a_h = torch.sigmoid(self.conv_h(x_h))
        a_w = torch.sigmoid(self.conv_w(x_w))

        return identity * a_h * a_w


class BACA_Sparse_P2P3ContextGate(nn.Module):
    """
    Boundary-Aligned, Coordinate-Aware, Sparse P2-P3 Context Gate

    Input:
        x = [p2, p3]

    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        # P2 detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 semantic branch
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # fusion hint
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # boundary-aware gate from P2 detail
        self.boundary_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # sparse injection mask
        self.sparse_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # coordinate-aware modulation
        self.coord_att = CoordAttLite(c_mid, reduction=16)

        # channel refinement
        hidden = max(16, c_mid // 4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "BACA_Sparse_P2P3ContextGate input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_feat], dim=1))

        # boundary-aligned sparse context injection
        g_boundary = self.boundary_gate(p2_feat)   # [B,1,H,W]
        g_sparse = self.sparse_gate(fuse)          # [B,1,H,W]

        # coordinate-aware + channel-aware refinement
        ctx = self.coord_att(p3_feat)
        g_channel = self.channel_gate(self.gap(fuse))
        ctx = ctx * g_channel


        ctx = ctx * g_boundary * g_sparse

        out = p2_feat + ctx
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class BACA_BoundaryFusion_P2P3ContextGate(nn.Module):
    """
    Boundary-Fusion version of BACA:
    keep original hard sparse injection,
    but generate boundary gate from fused [P2, P3] features.
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        # P2 detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 semantic branch
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # fusion hint for sparse gate / channel gate
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # NEW: boundary fusion input = [p2_feat, p3_feat]
        self.boundary_fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # boundary-aware gate
        self.boundary_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # keep original sparse injection mask
        self.sparse_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # coordinate-aware modulation
        self.coord_att = CoordAttLite(c_mid, reduction=16)

        # channel refinement
        hidden = max(16, c_mid // 4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "BACA_BoundaryFusion_P2P3ContextGate input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_feat], dim=1))

        # NEW: boundary gate from joint P2+P3 feature
        boundary_in = self.boundary_fuse(torch.cat([p2_feat, p3_feat], dim=1))
        g_boundary = self.boundary_gate(boundary_in)   # [B,1,H,W]

        # keep original sparse branch
        g_sparse = self.sparse_gate(fuse)              # [B,1,H,W]

        # coordinate-aware + channel-aware refinement
        ctx = self.coord_att(p3_feat)
        g_channel = self.channel_gate(self.gap(fuse))
        ctx = ctx * g_channel

        # keep original hard sparse injection
        ctx = ctx * g_boundary * g_sparse

        out = p2_feat + ctx
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class LPMSLite(nn.Module):
    """
    Lightweight Partial Multi-Scale block.
    Only part of channels go through multi-scale branches.
    """

    def __init__(self, c, ratio=0.5):
        super().__init__()
        c_part = max(16, int(c * ratio))
        c_rest = c - c_part
        self.c_part = c_part
        self.c_rest = c_rest

        # two lightweight multi-scale branches on partial channels
        self.dw1 = nn.Sequential(
            nn.Conv2d(c_part, c_part, 3, 1, 1, groups=c_part, bias=False),
            nn.BatchNorm2d(c_part),
            nn.SiLU(inplace=True),
        )
        self.dw2 = nn.Sequential(
            nn.Conv2d(c_part, c_part, 3, 1, 2, dilation=2, groups=c_part, bias=False),
            nn.BatchNorm2d(c_part),
            nn.SiLU(inplace=True),
        )

        self.mix = nn.Sequential(
            nn.Conv2d(c_part * 2 + c_rest, c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        x_part = x[:, :self.c_part, :, :]
        x_rest = x[:, self.c_part:, :, :]

        y1 = self.dw1(x_part)
        y2 = self.dw2(x_part)

        out = torch.cat([y1, y2, x_rest], dim=1)
        out = self.mix(out)
        return out + x

class BACA_LPMS_P2P3ContextGate(nn.Module):
    """
    Original BACA-Sparse gate + LPMS-lite enhanced P3 branch.
    Keep hard sparse injection unchanged.
    """

    def __init__(self, c_p2, c_p3, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))

        # P2 detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 semantic branch
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # NEW: LPMS-lite on P3 semantic source
        self.p3_lpms = LPMSLite(c_mid, ratio=0.5)

        # fusion hint
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # original boundary gate
        self.boundary_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # original sparse gate
        self.sparse_gate = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # coordinate-aware modulation
        self.coord_att = CoordAttLite(c_mid, reduction=16)

        # channel refinement
        hidden = max(16, c_mid // 4)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 2, \
            "BACA_LPMS_P2P3ContextGate input must be [p2, p3]"

        p2, p3 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
            )
        p3_feat = self.p3_align(p3_feat)

        # NEW: enhance P3 before fusion
        p3_feat = self.p3_lpms(p3_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_feat], dim=1))

        # keep original BACA gates
        g_boundary = self.boundary_gate(p2_feat)
        g_sparse = self.sparse_gate(fuse)

        ctx = self.coord_att(p3_feat)
        g_channel = self.channel_gate(self.gap(fuse))
        ctx = ctx * g_channel

        # KEEP ORIGINAL HARD SPARSE INJECTION
        ctx = ctx * g_boundary * g_sparse

        out = p2_feat + ctx
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34ResidualCandidateContextGate(nn.Module):
    """
    Residual + candidate-prior version of P2P34ContextGate.
    Designed for YOLO11l-p2 small-object branch.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced p2 feature
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=0.5):
        super().__init__()
        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # P2 detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 context branch
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P4 context branch
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )
        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # fuse hint
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # candidate prior from high-resolution detail + fused context
        self.prior_head = nn.Sequential(
            nn.Conv2d(c_mid * 2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, 1, 3, 1, 1, bias=True),
            nn.Sigmoid(),
        )

        # spatial gates for P3 and P4
        self.spatial_gate = nn.Conv2d(c_mid, 2, 3, 1, 1, bias=True)

        # channel gates for P3 and P4
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # learnable residual coefficients, start from baseline-like behavior
        self.gamma3 = nn.Parameter(torch.zeros(1))
        self.gamma4 = nn.Parameter(torch.zeros(1))

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34ResidualCandidateContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        p2_feat = self.p2_local(self.p2_reduce(p2))

        p3_feat = self.p3_proj(p3)
        p3_feat = F.interpolate(
            p3_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
        )
        p3_feat = self.p3_align(p3_feat)

        p4_feat = self.p4_proj(p4)
        p4_feat = F.interpolate(
            p4_feat, size=p2_feat.shape[-2:], mode="bilinear", align_corners=False
        )
        p4_feat = self.p4_align(p4_feat)

        fuse = self.fuse(torch.cat([p2_feat, p3_feat, p4_feat], dim=1))

        # candidate prior: where small-object detail is more likely to benefit from context
        prior = self.prior_head(torch.cat([p2_feat, fuse], dim=1))  # [B,1,H,W]

        # spatial gates
        gs = torch.sigmoid(self.spatial_gate(fuse))   # [B,2,H,W]
        g3s = gs[:, 0:1, :, :]
        g4s = gs[:, 1:2, :, :]

        # channel gates
        gc = self.channel_gate(self.gap(fuse))        # [B,2*c_mid,1,1]
        g3c, g4c = torch.chunk(gc, 2, dim=1)

        ctx3 = p3_feat * g3s * g3c * prior
        ctx4 = p4_feat * g4s * g4c * prior

        out = p2_feat \
              + torch.tanh(self.gamma3) * ctx3 \
              + torch.tanh(self.gamma4) * ctx4

        out = self.out_proj(out)
        return self.act(out + self.shortcut(p2))

class LightPKIContext(nn.Module):
    """
    Lightweight Poly-Kernel context enhancement.
    用在 P3 分支：增强中尺度语义上下文。
    """

    def __init__(self, c):
        super().__init__()

        self.dw3 = nn.Sequential(
            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

        self.dw5 = nn.Sequential(
            nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

        self.route = nn.Conv2d(c * 2, 2, 1, 1, 0, bias=True)

        self.proj = nn.Sequential(
            nn.Conv2d(c, c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        y3 = self.dw3(x)
        y5 = self.dw5(x)

        route = torch.softmax(self.route(torch.cat([y3, y5], dim=1)), dim=1)
        w3 = route[:, 0:1, :, :]
        w5 = route[:, 1:2, :, :]

        y = w3 * y3 + w5 * y5
        y = self.proj(y)

        return x + y


class LightLSKContext(nn.Module):
    """
    Lightweight Large Selective Kernel / Strip context enhancement.
    用在 P4 分支：提供更大感受野的全局上下文。
    """

    def __init__(self, c):
        super().__init__()

        self.dw5 = nn.Sequential(
            nn.Conv2d(c, c, 5, 1, 2, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

        self.strip_h = nn.Sequential(
            nn.Conv2d(c, c, (1, 9), 1, (0, 4), groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

        self.strip_w = nn.Sequential(
            nn.Conv2d(c, c, (9, 1), 1, (4, 0), groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

        self.route = nn.Conv2d(c * 2, 2, 1, 1, 0, bias=True)

        self.proj = nn.Sequential(
            nn.Conv2d(c, c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        y_local = self.dw5(x)
        y_strip = self.strip_w(self.strip_h(x))

        route = torch.softmax(self.route(torch.cat([y_local, y_strip], dim=1)), dim=1)
        w_local = route[:, 0:1, :, :]
        w_strip = route[:, 1:2, :, :]

        y = w_local * y_local + w_strip * y_strip
        y = self.proj(y)

        return x + y


class P2P34PKILSKContextGate(nn.Module):
    """
    P2-guided P3/P4 enhanced context fusion.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced p2 feature

    设计目的：
    - 保留 p234ctx 的有效结构；
    - 不再增加复杂 prior/gamma；
    - 只增强 P3/P4 的上下文来源；
    - 适合 YOLO11l-p2 的小目标分支。
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=0.5):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # P2 detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 semantic branch
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_context = LightPKIContext(c_mid)

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P4 global context branch
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_context = LightLSKContext(c_mid)

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # spatial gates for P3 and P4
        self.spatial_gate = nn.Conv2d(c_mid, 2, 3, 1, 1, bias=True)

        # channel gates for P3 and P4
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34PKILSKContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # P2 detail
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # P3 context source enhancement
        p3_feat = self.p3_proj(p3)
        p3_feat = self.p3_context(p3_feat)

        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p3_feat = self.p3_align(p3_feat)

        # P4 context source enhancement
        p4_feat = self.p4_proj(p4)
        p4_feat = self.p4_context(p4_feat)

        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p4_feat = self.p4_align(p4_feat)

        # light fusion
        fuse = self.fuse(torch.cat([p2_feat, p3_feat, p4_feat], dim=1))

        gs = torch.sigmoid(self.spatial_gate(fuse))
        g3s = gs[:, 0:1, :, :]
        g4s = gs[:, 1:2, :, :]

        gc = self.channel_gate(self.gap(fuse))
        g3c, g4c = torch.chunk(gc, 2, dim=1)

        ctx3 = p3_feat * g3s * g3c
        ctx4 = p4_feat * g4s * g4c

        out = p2_feat + ctx3 + ctx4
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34P3PKIContextGate(nn.Module):
    """
    P2-guided context fusion with only P3 enhanced.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced p2 feature

    Design:
        - Keep effective P2+P3+P4 structure.
        - Enhance only P3 with lightweight PKI-style multi-kernel context.
        - Keep P4 original to avoid excessive coarse semantic/background noise.
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=0.5):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # P2 detail branch
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P3 semantic branch + lightweight PKI context
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_context = LightPKIContext(c_mid)

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # P4 branch: only projection + alignment, no extra large-kernel context
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Fusion
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # spatial gates for P3 and P4
        self.spatial_gate = nn.Conv2d(c_mid, 2, 3, 1, 1, bias=True)

        # channel gates for P3 and P4
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34P3PKIContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # P2 detail
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # P3 enhanced context
        p3_feat = self.p3_proj(p3)
        p3_feat = self.p3_context(p3_feat)

        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p3_feat = self.p3_align(p3_feat)

        # P4 original context
        p4_feat = self.p4_proj(p4)

        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p4_feat = self.p4_align(p4_feat)

        # Light fusion
        fuse = self.fuse(torch.cat([p2_feat, p3_feat, p4_feat], dim=1))

        gs = torch.sigmoid(self.spatial_gate(fuse))
        g3s = gs[:, 0:1, :, :]
        g4s = gs[:, 1:2, :, :]

        gc = self.channel_gate(self.gap(fuse))
        g3c, g4c = torch.chunk(gc, 2, dim=1)

        ctx3 = p3_feat * g3s * g3c
        ctx4 = p4_feat * g4s * g4c

        out = p2_feat + ctx3 + ctx4
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class DiffTinyPrior(nn.Module):
    """
    Difference-based tiny-object prior.

    用 P2 高频差分生成小目标候选区域 prior。
    输出范围: [0, 1]
    """

    def __init__(self, c):
        super().__init__()

        hidden = max(16, c // 4)

        self.prior = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),

            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),

            nn.Conv2d(c, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # 高频差分：小目标通常在 P2 上表现为局部突变
        avg3 = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        avg5 = F.avg_pool2d(x, kernel_size=5, stride=1, padding=2)

        diff3 = x - avg3
        diff5 = x - avg5

        return self.prior(torch.cat([x, diff3, diff5], dim=1))


class CrossScaleDenoiseGate(nn.Module):
    """
    P2-guided denoising gate.

    用 P2 和 P3/P4 的一致性，判断哪些上下文该注入 P2。
    注意：这里不用 hard mask，而是 soft modulation，避免像 resctx 那样过度抑制。
    """

    def __init__(self, c):
        super().__init__()

        hidden = max(16, c // 4)

        # spatial consistency gate
        self.spatial = nn.Sequential(
            nn.Conv2d(c * 3, c, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),

            nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),

            nn.Conv2d(c, 1, 1, 1, 0, bias=True),
        )

        # channel consistency gate
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel = nn.Sequential(
            nn.Conv2d(c * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, p2_feat, ctx_feat):
        diff = torch.abs(p2_feat - ctx_feat)
        x = torch.cat([p2_feat, ctx_feat, diff], dim=1)

        # 0.75 ~ 1.25，避免把上下文完全关掉
        spatial_gate = 0.75 + 0.5 * torch.sigmoid(self.spatial(x))

        # 0 ~ 1 channel gate
        channel_gate = self.channel(self.gap(x))

        return spatial_gate, channel_gate


class P2P34DGCFContextGate(nn.Module):
    """
    Difference-Guided Cross-layer Context Fusion.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced p2 feature

    Design:
        - P2 provides tiny-object detail and difference prior.
        - P3/P4 provide semantic context.
        - Difference prior guides where context should be injected.
        - Cross-scale denoise gates suppress noisy P3/P4 background context.
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=0.5):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # tiny-object prior from P2
        self.tiny_prior = DiffTinyPrior(c_mid)

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 global context branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # Original p234-style fusion gates
        # -------------------------
        self.fuse = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.spatial_gate = nn.Conv2d(c_mid, 2, 3, 1, 1, bias=True)

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # -------------------------
        # Cross-scale denoising gates
        # -------------------------
        self.denoise3 = CrossScaleDenoiseGate(c_mid)
        self.denoise4 = CrossScaleDenoiseGate(c_mid)

        # output
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34DGCFContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # P2 detail
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # Difference-guided tiny prior
        prior = self.tiny_prior(p2_feat)  # [B, 1, H, W]

        # P3 context
        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p3_feat = self.p3_align(p3_feat)

        # P4 context
        p4_feat = self.p4_proj(p4)
        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p4_feat = self.p4_align(p4_feat)

        # Basic p234 fusion hint
        fuse = self.fuse(torch.cat([p2_feat, p3_feat, p4_feat], dim=1))

        # p234 spatial gates
        gs = torch.sigmoid(self.spatial_gate(fuse))
        g3s = gs[:, 0:1, :, :]
        g4s = gs[:, 1:2, :, :]

        # p234 channel gates
        gc = self.channel_gate(self.gap(fuse))
        g3c, g4c = torch.chunk(gc, 2, dim=1)

        # Cross-scale denoise gates
        d3s, d3c = self.denoise3(p2_feat, p3_feat)
        d4s, d4c = self.denoise4(p2_feat, p4_feat)

        # Difference-guided soft boost
        # P3 更接近小目标，所以 prior 强一点；P4 较粗，所以 prior 弱一点
        p3_prior = 1.0 + prior
        p4_prior = 1.0 + 0.5 * prior

        ctx3 = p3_feat * g3s * g3c * d3s * d3c * p3_prior
        ctx4 = p4_feat * g4s * g4c * d4s * d4c * p4_prior

        out = p2_feat + ctx3 + ctx4
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34CFPTLiteContextGate(nn.Module):
    """
    CFPT-lite style cross-layer context fusion.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced p2 feature

    Main idea:
        - P2 keeps high-resolution small-object details.
        - P3/P4 provide semantic context.
        - Cross-layer Channel Interaction decides which semantic channels are useful.
        - Cross-layer Spatial Interaction decides where P3/P4 should inject context.
        - Softmax competition between P3 and P4 avoids injecting too much noisy context.
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=0.5):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 global context branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------------------------------
        # Cross-layer Channel Interaction, CCA-lite
        # Input: GAP(P2), GAP(P3), GAP(P4)
        # Output: channel weights for P3 and P4
        # Softmax over layers: P3 vs P4
        # -------------------------------------------------
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.channel_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------------------------------
        # Cross-layer Spatial Interaction, CSA-lite
        # Input: aligned P2/P3/P4
        # Output: spatial weights for P3 and P4
        # Softmax over layers: P3 vs P4
        # -------------------------------------------------
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        # Context refinement after cross-layer interaction
        self.context_refine = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34CFPTLiteContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # P2 detail feature
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # P3 aligned to P2
        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p3_feat = self.p3_align(p3_feat)

        # P4 aligned to P2
        p4_feat = self.p4_proj(p4)
        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p4_feat = self.p4_align(p4_feat)

        # -------------------------
        # CCA-lite: channel-level cross-layer selection
        # -------------------------
        ch_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p3_feat),
                self.gap(p4_feat),
            ],
            dim=1,
        )

        B, _, _, _ = ch_context.shape
        channel_logits = self.channel_interaction(ch_context)
        channel_logits = channel_logits.view(B, 2, -1, 1, 1)
        channel_weights = torch.softmax(channel_logits, dim=1)

        g3c = channel_weights[:, 0]
        g4c = channel_weights[:, 1]

        # -------------------------
        # CSA-lite: spatial-level cross-layer selection
        # -------------------------
        sp_context = torch.cat([p2_feat, p3_feat, p4_feat], dim=1)
        spatial_logits = self.spatial_interaction(sp_context)
        spatial_weights = torch.softmax(spatial_logits, dim=1)

        g3s = spatial_weights[:, 0:1, :, :]
        g4s = spatial_weights[:, 1:2, :, :]

        # -------------------------
        # Cross-layer context injection
        # -------------------------
        ctx3 = p3_feat * g3c * g3s
        ctx4 = p4_feat * g4c * g4s

        # Context refinement
        mixed = self.context_refine(torch.cat([p2_feat, ctx3, ctx4], dim=1))

        # Residual enhancement
        out = p2_feat + mixed
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34CFPTLiteAlphaContextGate(nn.Module):
    """
    CFPT-lite with learnable residual scaling.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced p2 feature

    Difference from P2P34CFPTLiteContextGate:
        out = p2_feat + alpha * mixed

    Purpose:
        - Keep CFPT-style cross-layer channel/spatial interaction.
        - Reduce disturbance to the original P2 branch.
        - Try to keep APs gain while recovering AP/APm/APl.
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=0.5, alpha_init=0.35):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 global context branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # Cross-layer Channel Interaction, CCA-lite
        # -------------------------
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.channel_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # Cross-layer Spatial Interaction, CSA-lite
        # -------------------------
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # Context refinement
        # -------------------------
        self.context_refine = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # Learnable residual scale
        # -------------------------
        self.alpha = nn.Parameter(torch.tensor(float(alpha_init)))

        # -------------------------
        # Output projection
        # -------------------------
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34CFPTLiteAlphaContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # P2 detail feature
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # P3 aligned to P2
        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p3_feat = self.p3_align(p3_feat)

        # P4 aligned to P2
        p4_feat = self.p4_proj(p4)
        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p4_feat = self.p4_align(p4_feat)

        # -------------------------
        # CCA-lite: channel-level cross-layer selection
        # -------------------------
        ch_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p3_feat),
                self.gap(p4_feat),
            ],
            dim=1,
        )

        B = ch_context.shape[0]
        channel_logits = self.channel_interaction(ch_context)
        channel_logits = channel_logits.view(B, 2, -1, 1, 1)
        channel_weights = torch.softmax(channel_logits, dim=1)

        g3c = channel_weights[:, 0]
        g4c = channel_weights[:, 1]

        # -------------------------
        # CSA-lite: spatial-level cross-layer selection
        # -------------------------
        sp_context = torch.cat([p2_feat, p3_feat, p4_feat], dim=1)
        spatial_logits = self.spatial_interaction(sp_context)
        spatial_weights = torch.softmax(spatial_logits, dim=1)

        g3s = spatial_weights[:, 0:1, :, :]
        g4s = spatial_weights[:, 1:2, :, :]

        # -------------------------
        # Cross-layer context injection
        # -------------------------
        ctx3 = p3_feat * g3c * g3s
        ctx4 = p4_feat * g4c * g4s

        mixed = self.context_refine(torch.cat([p2_feat, ctx3, ctx4], dim=1))

        # -------------------------
        # Alpha-scaled residual enhancement
        # -------------------------
        alpha = torch.clamp(self.alpha, 0.0, 1.0)
        out = p2_feat + alpha * mixed

        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34OverLoCKLiteContextGate(nn.Module):
    """
    OverLoCK-lite guided cross-layer context fusion.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced p2 feature

    Main idea:
        - Keep CFPT-lite cross-layer channel/spatial interaction.
        - Use P4 as overview context.
        - Overview context guides channel selection and spatial selection.
        - Designed for P2 small-object detection branch.
    """

    def __init__(self, c_p2, c_p3, c_p4, c_out=None, e=1.0, overview_gain=0.5):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 overview / global context branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------------------------------
        # CFPT-lite channel interaction
        # -------------------------------------------------
        self.gap = nn.AdaptiveAvgPool2d(1)

        self.channel_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------------------------------
        # CFPT-lite spatial interaction
        # -------------------------------------------------
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        # -------------------------------------------------
        # OverLoCK-lite overview guidance
        # P4 overview guides both channel and spatial gates.
        # -------------------------------------------------
        self.overview_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        self.overview_spatial = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 2, 1, 1, 0, bias=True),
        )

        # learnable overview strength
        self.overview_gain = nn.Parameter(torch.tensor(float(overview_gain)))

        # Context refinement
        self.context_refine = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34OverLoCKLiteContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # P2 detail feature
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # P3 aligned to P2
        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p3_feat = self.p3_align(p3_feat)

        # P4 projected first as overview source
        p4_overview = self.p4_proj(p4)

        # P4 aligned to P2 for fusion
        p4_feat = p4_overview
        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p4_feat = self.p4_align(p4_feat)

        # overview gain, constrained to [0, 1]
        og = torch.clamp(self.overview_gain, 0.0, 1.0)

        # -------------------------
        # Channel interaction + overview channel guidance
        # -------------------------
        ch_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p3_feat),
                self.gap(p4_feat),
            ],
            dim=1,
        )

        B = ch_context.shape[0]

        channel_logits = self.channel_interaction(ch_context)
        channel_logits = channel_logits.view(B, 2, -1, 1, 1)

        overview_ch_bias = self.overview_channel(p4_overview)
        overview_ch_bias = overview_ch_bias.view(B, 2, -1, 1, 1)

        channel_logits = channel_logits + og * overview_ch_bias
        channel_weights = torch.softmax(channel_logits, dim=1)

        g3c = channel_weights[:, 0]
        g4c = channel_weights[:, 1]

        # -------------------------
        # Spatial interaction + overview spatial guidance
        # -------------------------
        sp_context = torch.cat([p2_feat, p3_feat, p4_feat], dim=1)

        spatial_logits = self.spatial_interaction(sp_context)

        overview_sp_bias = self.overview_spatial(p4_overview)
        if overview_sp_bias.shape[-2:] != p2_feat.shape[-2:]:
            overview_sp_bias = F.interpolate(
                overview_sp_bias,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        spatial_logits = spatial_logits + og * overview_sp_bias
        spatial_weights = torch.softmax(spatial_logits, dim=1)

        g3s = spatial_weights[:, 0:1, :, :]
        g4s = spatial_weights[:, 1:2, :, :]

        # -------------------------
        # Overview-guided cross-layer context injection
        # -------------------------
        ctx3 = p3_feat * g3c * g3s
        ctx4 = p4_feat * g4c * g4s

        mixed = self.context_refine(torch.cat([p2_feat, ctx3, ctx4], dim=1))

        out = p2_feat + mixed
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class HSDCF(nn.Module):
    """
    High-Level Semantic-Guided Decoupled Cross-Scale Fusion.

    Compared with P2P34OverLoCKLiteContextGate:
        1. Decoupled overview guidance:
           - channel_gain controls overview channel guidance
           - spatial_gain controls overview spatial guidance
        2. Learnable P3/P4 layer bias:
           - initialize slightly favoring P3
           - reduce excessive coarse P4 spatial influence
        3. Still outputs enhanced P2 only.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced P2 feature
    """

    def __init__(
        self,
        c_p2,
        c_p3,
        c_p4,
        c_out=None,
        e=1.0,
        channel_gain=0.35,
        spatial_gain=0.20,
    ):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 overview branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        # -------------------------
        # CFPT-lite channel interaction
        # -------------------------
        self.channel_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # CFPT-lite spatial interaction
        # -------------------------
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # Overview channel guidance
        # -------------------------
        self.overview_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # Overview spatial guidance
        # -------------------------
        self.overview_spatial = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 2, 1, 1, 0, bias=True),
        )

        # Learnable decoupled overview strength
        self.channel_gain = nn.Parameter(torch.tensor(float(channel_gain)))
        self.spatial_gain = nn.Parameter(torch.tensor(float(spatial_gain)))

        # Learnable P3/P4 preference.
        # index 0 = P3, index 1 = P4
        # initialize slightly favoring P3 for small objects.
        self.channel_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1, 1)
        )

        self.spatial_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1)
        )

        # Context refinement
        self.context_refine = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "HSDCF input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # P2 detail feature
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # P3 aligned to P2
        p3_feat = self.p3_proj(p3)
        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p3_feat = self.p3_align(p3_feat)

        # P4 overview source
        p4_overview = self.p4_proj(p4)

        # P4 aligned to P2
        p4_feat = p4_overview
        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        p4_feat = self.p4_align(p4_feat)

        # Clamp gains to avoid too strong overview guidance
        cg = torch.clamp(self.channel_gain, 0.0, 1.0)
        sg = torch.clamp(self.spatial_gain, 0.0, 1.0)

        # -------------------------
        # Channel interaction
        # -------------------------
        ch_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p3_feat),
                self.gap(p4_feat),
            ],
            dim=1,
        )

        B = ch_context.shape[0]

        channel_logits = self.channel_interaction(ch_context)
        channel_logits = channel_logits.view(B, 2, -1, 1, 1)

        overview_ch_bias = self.overview_channel(p4_overview)
        overview_ch_bias = overview_ch_bias.view(B, 2, -1, 1, 1)

        channel_logits = (
            channel_logits
            + cg * overview_ch_bias
            + self.channel_layer_bias.to(dtype=channel_logits.dtype, device=channel_logits.device)
        )

        channel_weights = torch.softmax(channel_logits, dim=1)

        g3c = channel_weights[:, 0]
        g4c = channel_weights[:, 1]

        # -------------------------
        # Spatial interaction
        # -------------------------
        sp_context = torch.cat([p2_feat, p3_feat, p4_feat], dim=1)

        spatial_logits = self.spatial_interaction(sp_context)

        overview_sp_bias = self.overview_spatial(p4_overview)
        if overview_sp_bias.shape[-2:] != p2_feat.shape[-2:]:
            overview_sp_bias = F.interpolate(
                overview_sp_bias,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        spatial_logits = (
            spatial_logits
            + sg * overview_sp_bias
            + self.spatial_layer_bias.to(dtype=spatial_logits.dtype, device=spatial_logits.device)
        )

        spatial_weights = torch.softmax(spatial_logits, dim=1)

        g3s = spatial_weights[:, 0:1, :, :]
        g4s = spatial_weights[:, 1:2, :, :]

        # -------------------------
        # Cross-layer context injection
        # -------------------------
        ctx3 = p3_feat * g3c * g3s
        ctx4 = p4_feat * g4c * g4s

        mixed = self.context_refine(torch.cat([p2_feat, ctx3, ctx4], dim=1))

        out = p2_feat + mixed
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

# Historical class path retained for existing serialized checkpoints.
P2P34OverLoCKLiteV2ContextGate = HSDCF


class P2P34AdaptiveOverLoCKContextGate(nn.Module):
    """
    AOGCF: Adaptive Overview-Guided Cross-layer Fusion.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced P2 feature

    Compared with P2P34OverLoCKLiteV2ContextGate:
        1. Keeps CFPT-style channel/spatial cross-layer interaction.
        2. Keeps P4 overview guidance.
        3. Adds adaptive channel/spatial overview gains.
        4. Starts from the same behaviour as fixed-gain V2,
           then learns image-dependent gain adjustment.
    """

    def __init__(
        self,
        c_p2,
        c_p3,
        c_p4,
        c_out=None,
        e=1.0,
        channel_gain=0.35,
        spatial_gain=0.20,
        adaptive_delta=0.10,
    ):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        self.adaptive_delta = float(adaptive_delta)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 overview branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        # -------------------------
        # CFPT-style channel interaction
        # -------------------------
        self.channel_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # CFPT-style spatial interaction
        # -------------------------
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # P4 overview channel guidance
        # -------------------------
        self.overview_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # P4 overview spatial guidance
        # -------------------------
        self.overview_spatial = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # Adaptive gain generator
        # Input: global P2 detail + global P4 overview
        # Output: delta for channel_gain and spatial_gain
        # -------------------------
        self.adaptive_gain = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, 2, 1, 1, 0, bias=True),
        )

        # Important:
        # initialize adaptive branch as zero, so the module starts
        # exactly from fixed-gain OverLoCK-v2 behaviour.
        nn.init.zeros_(self.adaptive_gain[-1].weight)
        nn.init.zeros_(self.adaptive_gain[-1].bias)

        # Base gains
        self.channel_gain = nn.Parameter(torch.tensor(float(channel_gain)))
        self.spatial_gain = nn.Parameter(torch.tensor(float(spatial_gain)))

        # P3/P4 preference.
        # index 0 = P3, index 1 = P4.
        # Initialize slightly favoring P3 for small objects.
        self.channel_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1, 1)
        )

        self.spatial_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1)
        )

        # -------------------------
        # Context refinement
        # -------------------------
        self.context_refine = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34AdaptiveOverLoCKContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # -------------------------
        # P2 detail feature
        # -------------------------
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # -------------------------
        # P3 aligned to P2
        # -------------------------
        p3_feat = self.p3_proj(p3)

        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p3_feat = self.p3_align(p3_feat)

        # -------------------------
        # P4 overview source
        # -------------------------
        p4_overview = self.p4_proj(p4)

        # P4 aligned to P2
        p4_feat = p4_overview

        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p4_feat = self.p4_align(p4_feat)

        B = p2_feat.shape[0]

        # -------------------------
        # Adaptive overview gains
        # -------------------------
        gain_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p4_overview),
            ],
            dim=1,
        )

        # delta in [-1, 1]
        gain_delta = torch.tanh(self.adaptive_gain(gain_context))

        delta_c = gain_delta[:, 0:1, :, :]  # [B, 1, 1, 1]
        delta_s = gain_delta[:, 1:2, :, :]  # [B, 1, 1, 1]

        base_cg = torch.clamp(self.channel_gain, 0.0, 1.0)
        base_sg = torch.clamp(self.spatial_gain, 0.0, 1.0)

        # channel can adjust slightly more than spatial
        cg = torch.clamp(base_cg + self.adaptive_delta * delta_c, 0.0, 1.0)
        sg = torch.clamp(base_sg + self.adaptive_delta * 0.75 * delta_s, 0.0, 1.0)

        # -------------------------
        # Channel interaction
        # -------------------------
        ch_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p3_feat),
                self.gap(p4_feat),
            ],
            dim=1,
        )

        channel_logits = self.channel_interaction(ch_context)
        channel_logits = channel_logits.view(B, 2, -1, 1, 1)

        overview_ch_bias = self.overview_channel(p4_overview)
        overview_ch_bias = overview_ch_bias.view(B, 2, -1, 1, 1)

        channel_logits = (
            channel_logits
            + cg.view(B, 1, 1, 1, 1) * overview_ch_bias
            + self.channel_layer_bias.to(
                dtype=channel_logits.dtype,
                device=channel_logits.device,
            )
        )

        channel_weights = torch.softmax(channel_logits, dim=1)

        g3c = channel_weights[:, 0]
        g4c = channel_weights[:, 1]

        # -------------------------
        # Spatial interaction
        # -------------------------
        sp_context = torch.cat([p2_feat, p3_feat, p4_feat], dim=1)

        spatial_logits = self.spatial_interaction(sp_context)

        overview_sp_bias = self.overview_spatial(p4_overview)

        if overview_sp_bias.shape[-2:] != p2_feat.shape[-2:]:
            overview_sp_bias = F.interpolate(
                overview_sp_bias,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        spatial_logits = (
            spatial_logits
            + sg * overview_sp_bias
            + self.spatial_layer_bias.to(
                dtype=spatial_logits.dtype,
                device=spatial_logits.device,
            )
        )

        spatial_weights = torch.softmax(spatial_logits, dim=1)

        g3s = spatial_weights[:, 0:1, :, :]
        g4s = spatial_weights[:, 1:2, :, :]

        # -------------------------
        # Cross-layer context injection
        # -------------------------
        ctx3 = p3_feat * g3c * g3s
        ctx4 = p4_feat * g4c * g4s

        mixed = self.context_refine(torch.cat([p2_feat, ctx3, ctx4], dim=1))

        out = p2_feat + mixed
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34OverLoCKContMixContextGate(nn.Module):
    """
    CM-OGCF: Context-Mixing Overview-Guided Cross-layer Fusion.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced P2 feature

    Compared with P2P34OverLoCKLiteV2ContextGate:
        1. Keep CFPT-style P2/P3/P4 channel-spatial interaction.
        2. Keep decoupled P4 overview channel/spatial guidance.
        3. Keep P3/P4 learnable bias.
        4. Replace fixed context_refine with ContMix-Lite:
           P4 overview generates dynamic kernel-bank weights to mix context.
    """

    def __init__(
        self,
        c_p2,
        c_p3,
        c_p4,
        c_out=None,
        e=1.0,
        channel_gain=0.35,
        spatial_gain=0.20,
        num_kernels=4,
    ):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)
        self.num_kernels = int(num_kernels)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 overview branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        # -------------------------
        # CFPT-style channel interaction
        # -------------------------
        self.channel_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # CFPT-style spatial interaction
        # -------------------------
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # P4 overview channel guidance
        # -------------------------
        self.overview_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # P4 overview spatial guidance
        # -------------------------
        self.overview_spatial = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 2, 1, 1, 0, bias=True),
        )

        # Fixed learnable gains, same logic as OverLoCK-v2
        self.channel_gain = nn.Parameter(torch.tensor(float(channel_gain)))
        self.spatial_gain = nn.Parameter(torch.tensor(float(spatial_gain)))

        # P3/P4 preference bias
        # index 0 = P3, index 1 = P4
        self.channel_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1, 1)
        )

        self.spatial_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1)
        )

        # -------------------------------------------------
        # ContMix-Lite context refinement
        # -------------------------------------------------
        self.context_reduce = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Kernel bank: different local/context mixing patterns
        branches = []
        branch_cfgs = [
            (3, 1),  # local detail
            (5, 1),  # wider local context
            (3, 2),  # dilated context
            (5, 2),  # wider dilated context
        ]

        for i in range(self.num_kernels):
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
                )
            )

        self.kernel_bank = nn.ModuleList(branches)

        # P4 overview generates dynamic weights for kernel bank
        self.kernel_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, self.num_kernels, 1, 1, 0, bias=True),
        )

        # Initialize kernel selector as uniform at the beginning
        nn.init.zeros_(self.kernel_weight[-1].weight)
        nn.init.zeros_(self.kernel_weight[-1].bias)

        self.context_post = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def contmix_lite(self, context, p4_overview):
        """
        Context mixing with P4-overview-guided dynamic kernel-bank weights.

        context:
            [B, C, H, W]
        p4_overview:
            [B, C, H4, W4]
        """
        b = context.shape[0]

        kernel_logits = self.kernel_weight(p4_overview)  # [B, K, 1, 1]
        kernel_weights = torch.softmax(kernel_logits, dim=1)

        outs = []
        for branch in self.kernel_bank:
            outs.append(branch(context))

        # [B, K, C, H, W]
        outs = torch.stack(outs, dim=1)

        # [B, K, 1, 1, 1]
        kernel_weights = kernel_weights.view(b, self.num_kernels, 1, 1, 1)

        mixed = (outs * kernel_weights).sum(dim=1)
        mixed = self.context_post(mixed)

        return mixed

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34OverLoCKContMixContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # -------------------------
        # P2 detail feature
        # -------------------------
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # -------------------------
        # P3 aligned to P2
        # -------------------------
        p3_feat = self.p3_proj(p3)

        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p3_feat = self.p3_align(p3_feat)

        # -------------------------
        # P4 overview source
        # -------------------------
        p4_overview = self.p4_proj(p4)

        # P4 aligned to P2
        p4_feat = p4_overview

        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p4_feat = self.p4_align(p4_feat)

        b = p2_feat.shape[0]

        cg = torch.clamp(self.channel_gain, 0.0, 1.0)
        sg = torch.clamp(self.spatial_gain, 0.0, 1.0)

        # -------------------------
        # Channel interaction
        # -------------------------
        ch_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p3_feat),
                self.gap(p4_feat),
            ],
            dim=1,
        )

        channel_logits = self.channel_interaction(ch_context)
        channel_logits = channel_logits.view(b, 2, -1, 1, 1)

        overview_ch_bias = self.overview_channel(p4_overview)
        overview_ch_bias = overview_ch_bias.view(b, 2, -1, 1, 1)

        channel_logits = (
            channel_logits
            + cg * overview_ch_bias
            + self.channel_layer_bias.to(
                dtype=channel_logits.dtype,
                device=channel_logits.device,
            )
        )

        channel_weights = torch.softmax(channel_logits, dim=1)

        g3c = channel_weights[:, 0]
        g4c = channel_weights[:, 1]

        # -------------------------
        # Spatial interaction
        # -------------------------
        sp_context = torch.cat([p2_feat, p3_feat, p4_feat], dim=1)

        spatial_logits = self.spatial_interaction(sp_context)

        overview_sp_bias = self.overview_spatial(p4_overview)

        if overview_sp_bias.shape[-2:] != p2_feat.shape[-2:]:
            overview_sp_bias = F.interpolate(
                overview_sp_bias,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        spatial_logits = (
            spatial_logits
            + sg * overview_sp_bias
            + self.spatial_layer_bias.to(
                dtype=spatial_logits.dtype,
                device=spatial_logits.device,
            )
        )

        spatial_weights = torch.softmax(spatial_logits, dim=1)

        g3s = spatial_weights[:, 0:1, :, :]
        g4s = spatial_weights[:, 1:2, :, :]

        # -------------------------
        # Cross-layer context injection
        # -------------------------
        ctx3 = p3_feat * g3c * g3s
        ctx4 = p4_feat * g4c * g4s

        context = self.context_reduce(torch.cat([p2_feat, ctx3, ctx4], dim=1))

        # ContMix-Lite: P4 overview guides kernel-level context mixing
        mixed = self.contmix_lite(context, p4_overview)

        out = p2_feat + mixed
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))

class P2P34InstanceGuidedOverLoCKContextGate(nn.Module):
    """
    IG-OGCF: Instance-Guided Overview Cross-layer Fusion.

    Inspired by IS-Fusion's instance-scene collaborative fusion idea,
    but adapted to single-RGB YOLO P2/P3/P4 feature fusion.

    Input:
        x = [p2, p3, p4]

    Output:
        enhanced P2 feature

    Compared with OverLoCK-v2:
        1. Keep CFPT-style P2/P3/P4 channel-spatial interaction.
        2. Keep decoupled P4 overview channel/spatial guidance.
        3. Keep P3/P4 learnable bias.
        4. Add P2-driven instance gate:
           P2 predicts potential tiny-object foreground regions.
           P3/P4 context is selectively injected into those regions.
    """

    def __init__(
        self,
        c_p2,
        c_p3,
        c_p4,
        c_out=None,
        e=1.0,
        channel_gain=0.35,
        spatial_gain=0.20,
        instance_strength=0.15,
    ):
        super().__init__()

        c_out = c_p2 if c_out is None else c_out
        c_mid = max(32, int(c_out * e))
        hidden = max(16, c_mid // 4)

        # -------------------------
        # P2 detail branch
        # -------------------------
        self.p2_reduce = nn.Sequential(
            nn.Conv2d(c_p2, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p2_local = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P3 semantic branch
        # -------------------------
        self.p3_proj = nn.Sequential(
            nn.Conv2d(c_p3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p3_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # -------------------------
        # P4 overview branch
        # -------------------------
        self.p4_proj = nn.Sequential(
            nn.Conv2d(c_p4, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.p4_align = nn.Sequential(
            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        self.gap = nn.AdaptiveAvgPool2d(1)

        # -------------------------
        # CFPT-style channel interaction
        # -------------------------
        self.channel_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # CFPT-style spatial interaction
        # -------------------------
        self.spatial_interaction = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # P4 overview channel guidance
        # -------------------------
        self.overview_channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, c_mid * 2, 1, 1, 0, bias=True),
        )

        # -------------------------
        # P4 overview spatial guidance
        # -------------------------
        self.overview_spatial = nn.Sequential(
            nn.Conv2d(c_mid, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 2, 1, 1, 0, bias=True),
        )

        # Fixed gains, same as your best OverLoCK-v2
        self.channel_gain = nn.Parameter(torch.tensor(float(channel_gain)))
        self.spatial_gain = nn.Parameter(torch.tensor(float(spatial_gain)))

        # P3/P4 preference bias
        # index 0 = P3, index 1 = P4
        self.channel_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1, 1)
        )

        self.spatial_layer_bias = nn.Parameter(
            torch.tensor([0.10, -0.05], dtype=torch.float32).view(1, 2, 1, 1)
        )

        # -------------------------
        # Instance-guided foreground gate
        # -------------------------
        # Use P2 local response + high-frequency detail to estimate
        # potential tiny-object regions.
        self.instance_gate = nn.Sequential(
            nn.Conv2d(c_mid * 2, hidden, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden),
            nn.SiLU(inplace=True),

            nn.Conv2d(hidden, 1, 1, 1, 0, bias=True),
            nn.Sigmoid(),
        )

        # Keep the gate mild.
        # Initial effect is nearly neutral, but gradients can still update the gate.
        self.instance_strength = nn.Parameter(torch.tensor(float(instance_strength)))

        # -------------------------
        # Context refinement
        # -------------------------
        self.context_refine = nn.Sequential(
            nn.Conv2d(c_mid * 3, c_mid, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),

            nn.Conv2d(c_mid, c_mid, 3, 1, 1, groups=c_mid, bias=False),
            nn.BatchNorm2d(c_mid),
            nn.SiLU(inplace=True),
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv2d(c_mid, c_out, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c_out),
        )

        self.shortcut = (
            nn.Identity()
            if c_p2 == c_out
            else nn.Conv2d(c_p2, c_out, 1, 1, 0, bias=False)
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        assert isinstance(x, (list, tuple)) and len(x) == 3, \
            "P2P34InstanceGuidedOverLoCKContextGate input must be [p2, p3, p4]"

        p2, p3, p4 = x

        # -------------------------
        # P2 detail feature
        # -------------------------
        p2_feat = self.p2_local(self.p2_reduce(p2))

        # -------------------------
        # P3 aligned to P2
        # -------------------------
        p3_feat = self.p3_proj(p3)

        if p3_feat.shape[-2:] != p2_feat.shape[-2:]:
            p3_feat = F.interpolate(
                p3_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p3_feat = self.p3_align(p3_feat)

        # -------------------------
        # P4 overview source
        # -------------------------
        p4_overview = self.p4_proj(p4)

        # P4 aligned to P2
        p4_feat = p4_overview

        if p4_feat.shape[-2:] != p2_feat.shape[-2:]:
            p4_feat = F.interpolate(
                p4_feat,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        p4_feat = self.p4_align(p4_feat)

        b = p2_feat.shape[0]

        cg = torch.clamp(self.channel_gain, 0.0, 1.0)
        sg = torch.clamp(self.spatial_gain, 0.0, 1.0)

        # -------------------------
        # Channel interaction
        # -------------------------
        ch_context = torch.cat(
            [
                self.gap(p2_feat),
                self.gap(p3_feat),
                self.gap(p4_feat),
            ],
            dim=1,
        )

        channel_logits = self.channel_interaction(ch_context)
        channel_logits = channel_logits.view(b, 2, -1, 1, 1)

        overview_ch_bias = self.overview_channel(p4_overview)
        overview_ch_bias = overview_ch_bias.view(b, 2, -1, 1, 1)

        channel_logits = (
            channel_logits
            + cg * overview_ch_bias
            + self.channel_layer_bias.to(
                dtype=channel_logits.dtype,
                device=channel_logits.device,
            )
        )

        channel_weights = torch.softmax(channel_logits, dim=1)

        g3c = channel_weights[:, 0]
        g4c = channel_weights[:, 1]

        # -------------------------
        # Spatial interaction
        # -------------------------
        sp_context = torch.cat([p2_feat, p3_feat, p4_feat], dim=1)

        spatial_logits = self.spatial_interaction(sp_context)

        overview_sp_bias = self.overview_spatial(p4_overview)

        if overview_sp_bias.shape[-2:] != p2_feat.shape[-2:]:
            overview_sp_bias = F.interpolate(
                overview_sp_bias,
                size=p2_feat.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        spatial_logits = (
            spatial_logits
            + sg * overview_sp_bias
            + self.spatial_layer_bias.to(
                dtype=spatial_logits.dtype,
                device=spatial_logits.device,
            )
        )

        spatial_weights = torch.softmax(spatial_logits, dim=1)

        g3s = spatial_weights[:, 0:1, :, :]
        g4s = spatial_weights[:, 1:2, :, :]

        # -------------------------
        # Instance guidance from P2
        # -------------------------
        avg3 = F.avg_pool2d(p2_feat, kernel_size=3, stride=1, padding=1)
        detail = torch.abs(p2_feat - avg3)

        inst_map = self.instance_gate(torch.cat([p2_feat, detail], dim=1))

        # Scale in [1 - s, 1 + s], initially mild.
        s = torch.clamp(self.instance_strength, 0.0, 0.5)
        inst_scale = 1.0 + s * (inst_map - 0.5) * 2.0

        # -------------------------
        # Cross-layer context injection
        # -------------------------
        ctx3 = p3_feat * g3c * g3s
        ctx4 = p4_feat * g4c * g4s

        # Only strengthen context injection at potential instance regions.
        ctx3 = ctx3 * inst_scale
        ctx4 = ctx4 * inst_scale

        mixed = self.context_refine(torch.cat([p2_feat, ctx3, ctx4], dim=1))

        out = p2_feat + mixed
        out = self.out_proj(out)

        return self.act(out + self.shortcut(p2))