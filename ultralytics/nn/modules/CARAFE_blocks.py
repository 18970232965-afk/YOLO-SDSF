import torch
import torch.nn as nn
import torch.nn.functional as F


class CARAFE(nn.Module):
    """
    CARAFE upsampling module for YOLO11s.
    Only changes upsampling behavior, keeps channel count unchanged.

    Args:
        c1 (int): input channels
        c_mid (int): compressed channels for kernel prediction
        k_encoder (int): kernel size of encoder conv
        k_up (int): reassembly kernel size
        scale (int): upsample scale factor
    """

    def __init__(self, c1: int, c_mid: int = None, k_encoder: int = 3, k_up: int = 5, scale: int = 2):
        super().__init__()
        assert scale >= 1
        assert k_encoder % 2 == 1
        assert k_up % 2 == 1

        self.scale = scale
        self.k_up = k_up
        self.c1 = c1
        self.c_mid = c_mid if c_mid is not None else max(32, c1 // 4)

        # kernel prediction module
        self.comp = nn.Conv2d(c1, self.c_mid, kernel_size=1, stride=1, padding=0, bias=False)
        self.enc = nn.Conv2d(
            self.c_mid,
            (scale * k_up) ** 2,
            kernel_size=k_encoder,
            stride=1,
            padding=k_encoder // 2,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        return: [B, C, H*scale, W*scale]
        """
        b, c, h, w = x.shape
        s = self.scale
        k = self.k_up

        # 1) predict reassembly kernels
        kernel_tensor = self.comp(x)                 # [B, c_mid, H, W]
        kernel_tensor = self.enc(kernel_tensor)      # [B, (s*k)^2, H, W]
        kernel_tensor = F.pixel_shuffle(kernel_tensor, s)  # [B, k^2, H*s, W*s]
        kernel_tensor = F.softmax(kernel_tensor, dim=1)    # normalize over k^2

        # 2) nearest expand feature map first
        x_up = F.interpolate(x, scale_factor=s, mode="nearest")  # [B, C, H*s, W*s]

        # 3) extract local patches
        patches = F.unfold(x_up, kernel_size=k, padding=k // 2, stride=1)  # [B, C*k^2, H*s*W*s]
        patches = patches.view(b, c, k * k, h * s, w * s)                  # [B, C, k^2, H*s, W*s]

        # 4) content-aware reassembly
        out = torch.einsum("bkhw,bckhw->bchw", kernel_tensor, patches)

        return out