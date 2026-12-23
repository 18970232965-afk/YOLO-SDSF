import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    """LayerNorm for BCHW tensors."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, H, W]
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x = (x - mean) / torch.sqrt(var + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class DWConvBNAct(nn.Module):
    """Depthwise separable conv style local extractor."""
    def __init__(self, c: int, act: bool = True):
        super().__init__()
        self.dw = nn.Conv2d(c, c, kernel_size=3, stride=1, padding=1, groups=c, bias=False)
        self.bn1 = nn.BatchNorm2d(c)
        self.pw = nn.Conv2d(c, c, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.dw(x)
        x = self.bn1(x)
        x = self.act(x)
        x = self.pw(x)
        x = self.bn2(x)
        x = self.act(x)
        return x


class BidirectionalSSM(nn.Module):
    """
    Lightweight bidirectional Mamba-style sequence mixer.

    This is not the official Mamba selective scan implementation.
    It is a YOLO-friendly approximation:
    - projects features to a smaller state space
    - performs forward/backward cumulative state updates
    - merges both directions
    """
    def __init__(self, dim: int, d_state: int = 32):
        super().__init__()
        self.dim = dim
        self.d_state = d_state

        self.in_proj = nn.Linear(dim, dim, bias=True)
        self.x_proj = nn.Linear(dim, d_state, bias=True)
        self.dt_proj = nn.Linear(dim, d_state, bias=True)
        self.out_proj = nn.Linear(d_state, dim, bias=True)

        self.A = nn.Parameter(torch.randn(d_state))
        self.D = nn.Parameter(torch.ones(dim))

    def _scan(self, x_state: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """
        x_state: [B, N, d_state]
        dt:      [B, N, d_state]
        """
        B, N, S = x_state.shape
        state = torch.zeros(B, S, device=x_state.device, dtype=x_state.dtype)
        ys = []

        A = -torch.exp(self.A).view(1, 1, S)  # stable negative dynamics

        for t in range(N):
            decay = torch.exp(A[:, :, :] * dt[:, t:t + 1, :]).squeeze(1)  # [B, S]
            state = state * decay + x_state[:, t, :]
            ys.append(state)

        return torch.stack(ys, dim=1)  # [B, N, S]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, N, C]
        """
        u = self.in_proj(x)                       # [B, N, C]
        x_state = self.x_proj(u)                  # [B, N, S]
        dt = torch.sigmoid(self.dt_proj(u))       # [B, N, S]

        y_fwd = self._scan(x_state, dt)
        y_bwd = torch.flip(
            self._scan(torch.flip(x_state, dims=[1]), torch.flip(dt, dims=[1])),
            dims=[1]
        )

        y = 0.5 * (y_fwd + y_bwd)
        y = self.out_proj(y)                      # [B, N, C]
        y = y + self.D * x
        return y


class MambaBlock(nn.Module):
    """
    YOLO-friendly MambaBlock v2.

    Improvements over v1:
    - residual scaling (gamma)
    - gating
    - bidirectional SSM
    - local branch + global branch fusion
    - optional spatial downsample before sequence modeling for speed/stability
    """
    def __init__(
        self,
        c: int,
        expansion: float = 1.0,
        d_state: int = 32,
        downsample_ssm: bool = True,
        pool_kernel: int = 2,
    ):
        super().__init__()
        hidden_dim = int(c * expansion)

        self.downsample_ssm = downsample_ssm
        self.pool_kernel = pool_kernel

        self.norm1 = LayerNorm2d(c)

        # local branch
        self.local_branch = nn.Sequential(
            nn.Conv2d(c, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            DWConvBNAct(hidden_dim),
        )

        # gating branch
        self.gate = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )

        # global branch (SSM)
        self.ssm = BidirectionalSSM(hidden_dim, d_state=d_state)

        self.norm2 = LayerNorm2d(hidden_dim)

        self.ffn = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_dim, c, kernel_size=1, bias=False),
            nn.BatchNorm2d(c),
        )

        # residual scaling for stability
        self.gamma = nn.Parameter(torch.ones(1) * 0.1)

    def _ssm_forward_2d(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        """
        B, C, H, W = x.shape
        x_in = x

        if self.downsample_ssm and min(H, W) >= self.pool_kernel * 2:
            x = F.avg_pool2d(x, kernel_size=self.pool_kernel, stride=self.pool_kernel)
            _, _, Hp, Wp = x.shape
        else:
            Hp, Wp = H, W

        # flatten to sequence
        x_seq = x.flatten(2).transpose(1, 2)      # [B, N, C]
        x_seq = self.ssm(x_seq)
        x = x_seq.transpose(1, 2).reshape(B, C, Hp, Wp)

        if (Hp, Wp) != (H, W):
            x = F.interpolate(x, size=(H, W), mode="bilinear", align_corners=False)

        return x_in + x * 0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        x = self.norm1(x)

        # local feature extraction
        x = self.local_branch(x)

        # gate
        g = self.gate(x)

        # global SSM branch
        x_global = self._ssm_forward_2d(x)

        # gated fusion
        x = x + g * x_global

        x = self.norm2(x)
        x = self.ffn(x)

        # scaled residual
        x = identity + self.gamma * x
        return x