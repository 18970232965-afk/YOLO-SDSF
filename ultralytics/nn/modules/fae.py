import torch
import torch.nn as nn
import torch.nn.functional as F


class FAEBlock(nn.Module):
    """
    Frequency-Aware Enhancement Block
    idea from tiny-object frequency imbalance:
    enhance useful high-frequency details, suppress noisy low-frequency background
    """

    def __init__(self, c1, c2, k=3, alpha=0.65, beta=0.20):
        super().__init__()
        c2 = c1 if c2 is None else c2

        if c1 != c2:
            self.proj = nn.Conv2d(c1, c2, 1)
        else:
            self.proj = nn.Identity()

        self.alpha = alpha
        self.beta = beta

        self.conv_high = nn.Conv2d(c1, c1, k, 1, k // 2, groups=c1, bias=False)
        self.conv_low = nn.Conv2d(c1, c1, k, 1, k // 2, groups=c1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.proj(x) 
        low = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        high = x - low

        w_high = self.sigmoid(self.conv_high(high))
        w_low = self.sigmoid(self.conv_low(low))

        out = x + self.alpha * (w_high * high) - self.beta * (w_low * low)
        return out