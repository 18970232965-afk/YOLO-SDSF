import torch
import torch.nn as nn
import torch.nn.functional as F


class HBSLite(nn.Module):
    """
    Simplified HBS (Hierarchical Background Smoothing) for YOLO features.

    Idea:
    - foreground regions are preserved
    - background regions are smoothed
    - training-only usage

    Input:
        x: [B, C, H, W]
        batch: training batch dict from Ultralytics dataloader
        stride: feature stride relative to input image, e.g. P3 -> 8
    Output:
        enhanced feature: [B, C, H, W]
    """

    def __init__(self, c: int, expand_mask: int = 1):
        super().__init__()
        self.expand_mask = expand_mask

        # learnable background smoothing
        self.smooth = nn.Sequential(
            nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(c),
        )

        # residual scaling, helps stability
        self.gamma = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _make_mask(
        bboxes_xywhn: torch.Tensor,
        batch_idx: torch.Tensor,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
        expand_mask: int = 1,
    ) -> torch.Tensor:
        """
        Create foreground mask on feature map from normalized xywh boxes.

        Args:
            bboxes_xywhn: [N, 4], normalized xywh in [0, 1]
            batch_idx: [N], image index of each box
            batch_size: batch size
            h, w: feature map size
        Returns:
            mask: [B, 1, H, W], 1 for foreground, 0 for background
        """
        mask = torch.zeros((batch_size, 1, h, w), device=device, dtype=torch.float32)

        if bboxes_xywhn.numel() == 0:
            return mask

        for i in range(bboxes_xywhn.shape[0]):
            bi = int(batch_idx[i].item())
            x, y, bw, bh = bboxes_xywhn[i]

            x1 = (x - bw / 2.0) * w
            y1 = (y - bh / 2.0) * h
            x2 = (x + bw / 2.0) * w
            y2 = (y + bh / 2.0) * h

            x1 = int(torch.floor(x1).clamp(0, w - 1).item())
            y1 = int(torch.floor(y1).clamp(0, h - 1).item())
            x2 = int(torch.ceil(x2).clamp(0, w).item())
            y2 = int(torch.ceil(y2).clamp(0, h).item())

            if x2 <= x1:
                x2 = min(x1 + 1, w)
            if y2 <= y1:
                y2 = min(y1 + 1, h)

            mask[bi, 0, y1:y2, x1:x2] = 1.0

        # tiny objects are too small after projection -> dilate a bit
        if expand_mask > 0:
            k = 2 * expand_mask + 1
            mask = F.max_pool2d(mask, kernel_size=k, stride=1, padding=expand_mask)

        return (mask > 0).float()

    def forward(self, x: torch.Tensor, batch: dict) -> torch.Tensor:
        """
        batch expected to contain:
            batch["bboxes"]: normalized xywh
            batch["batch_idx"]: image indices
        """
        if (not self.training) or batch is None:
            return x

        if "bboxes" not in batch or "batch_idx" not in batch:
            return x

        b, c, h, w = x.shape
        device = x.device

        bboxes = batch["bboxes"]
        batch_idx = batch["batch_idx"]

        if not isinstance(bboxes, torch.Tensor):
            bboxes = torch.as_tensor(bboxes, device=device)
        else:
            bboxes = bboxes.to(device)

        if not isinstance(batch_idx, torch.Tensor):
            batch_idx = torch.as_tensor(batch_idx, device=device)
        else:
            batch_idx = batch_idx.to(device)

        fg_mask = self._make_mask(
            bboxes_xywhn=bboxes,
            batch_idx=batch_idx,
            batch_size=b,
            h=h,
            w=w,
            device=device,
            expand_mask=self.expand_mask,
        )

        bg_mask = 1.0 - fg_mask

        fg = x * fg_mask
        bg = x * bg_mask

        bg_smooth = self.smooth(bg)

        enhanced = fg + bg_smooth
        out = x + self.gamma * (enhanced - x)
        return out