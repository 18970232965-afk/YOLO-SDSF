import torch
import torch.nn as nn


class SimAM(nn.Module):
    """
    SimAM: A Simple, Parameter-Free Attention Module
    Insert after P3/P4 head blocks for VisDrone small-object detection.

    Args:
        c1 (int): input channels, kept only for compatibility with parse_model
        e_lambda (float): numerical stability term
    """
    def __init__(self, c1, e_lambda=1e-4):
        super().__init__()
        self.c1 = c1
        self.e_lambda = e_lambda
        self.activation = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()

        n = h * w - 1
        if n <= 0:
            return x

        # variance-like energy
        x_minus_mu_square = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = x_minus_mu_square / (
            4 * (x_minus_mu_square.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)
        ) + 0.5

        return x * self.activation(y)