import torch
import torch.nn as nn
import torch.nn.functional as F


class BGSGate(nn.Module):
    def __init__(self, c, r=4, k=3, alpha=0.3):
        super().__init__()
        hidden = max(c // r, 8)
        self.reduce = nn.Conv2d(c, hidden, 1, 1, 0, bias=False)
        self.dw = nn.Conv2d(hidden, hidden, k, 1, k // 2, groups=hidden, bias=False)
        self.expand = nn.Conv2d(hidden, c, 1, 1, 0, bias=False)
        self.act = nn.ReLU(inplace=True)
        self.alpha = alpha

    def build_mask(self, feat, batch):
        """
        feat: [B, C, H, W]
        batch:
            batch_idx: [N]
            bboxes: [N, 4]  # xywh, normalized
        """
        device = feat.device
        B, _, H, W = feat.shape
        mask = torch.zeros((B, 1, H, W), device=device)

        if "bboxes" not in batch or "batch_idx" not in batch:
            return mask

        boxes = batch["bboxes"]
        batch_idx = batch["batch_idx"]

        if boxes.numel() == 0:
            return mask

        # xywh normalized -> xyxy on feature map
        x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = ((x - w / 2) * W).floor().long().clamp(0, W - 1)
        y1 = ((y - h / 2) * H).floor().long().clamp(0, H - 1)
        x2 = ((x + w / 2) * W).ceil().long().clamp(0, W - 1)
        y2 = ((y + h / 2) * H).ceil().long().clamp(0, H - 1)

        for i in range(boxes.shape[0]):
            b = int(batch_idx[i])
            mask[b, 0, y1[i]:y2[i] + 1, x1[i]:x2[i] + 1] = 1.0

        return mask

    def forward(self, feat, batch):
        mask = self.build_mask(feat, batch)      # [B,1,H,W]
        fg = feat * mask
        bg = feat * (1.0 - mask)

        bg_s = self.reduce(bg)
        bg_s = self.act(bg_s)
        bg_s = self.dw(bg_s)
        bg_s = self.act(bg_s)
        bg_s = self.expand(bg_s)

        enh = fg + bg_s
        out = feat + self.alpha * (enh - feat)   # residual blend
        return out