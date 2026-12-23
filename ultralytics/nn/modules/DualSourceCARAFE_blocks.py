import torch
import torch.nn as nn
import torch.nn.functional as F

class DualSourceCARAFE(nn.Module):
    """
    Dual-Source CARAFE
    kernel = f([x_topdown, x_lateral])
    out    = reassemble(x_topdown, kernel)
    """

    def __init__(self, c_td, c_lat, c_out=None, scale=2, k_encoder=3, k_up=5, c_mid=64):
        super().__init__()
        self.scale = scale
        self.k_up = k_up
        self.c_out = c_out if c_out is not None else c_td

        # 压缩分支
        self.td_compress = nn.Conv2d(c_td, c_mid, 1, 1, 0)
        self.lat_compress = nn.Conv2d(c_lat, c_mid, 1, 1, 0)

        # kernel prediction
        self.encoder = nn.Conv2d(
            2 * c_mid,
            (scale * k_up) ** 2,
            kernel_size=k_encoder,
            stride=1,
            padding=k_encoder // 2,
        )

        # 输出调整
        self.out_proj = nn.Conv2d(c_td, self.c_out, 1, 1, 0)

    def _kernel_normalizer(self, kernel):
        # kernel: [N, (scale*k_up)^2, H, W]
        kernel = F.pixel_shuffle(kernel, self.scale)   # [N, k_up^2, H*scale, W*scale]
        kernel = F.softmax(kernel, dim=1)
        return kernel

    def _reassemble(self, x, kernel):
        # x: [N, C, H, W]
        n, c, h, w = x.shape
        s = self.scale
        kup = self.k_up

        # 先做普通上采样，再按动态 kernel 重组
        x_up = F.interpolate(x, scale_factor=s, mode="nearest")  # [N, C, Hs, Ws]
        hs, ws = h * s, w * s

        patches = F.unfold(
            x_up,
            kernel_size=kup,
            dilation=1,
            padding=kup // 2,
            stride=1,
        )  # [N, C*kup*kup, Hs*Ws]

        patches = patches.view(n, c, kup * kup, hs, ws)          # [N, C, kup^2, Hs, Ws]
        out = (patches * kernel.unsqueeze(1)).sum(dim=2)         # [N, C, Hs, Ws]
        return out

    def forward(self, x):
        # x = [x_topdown, x_lateral]
        x_td, x_lat = x

        # 把 lateral 对齐到 top-down 的尺度，用于 kernel prediction
        if x_lat.shape[-2:] != x_td.shape[-2:]:
            x_lat_ds = F.adaptive_avg_pool2d(x_lat, x_td.shape[-2:])
        else:
            x_lat_ds = x_lat

        td_feat = self.td_compress(x_td)
        lat_feat = self.lat_compress(x_lat_ds)

        kernel = self.encoder(torch.cat([td_feat, lat_feat], dim=1))
        kernel = self._kernel_normalizer(kernel)

        out = self._reassemble(x_td, kernel)
        out = self.out_proj(out)
        return out