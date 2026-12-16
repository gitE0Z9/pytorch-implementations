import torch
from torch import nn


class LayerScale(nn.Module):

    def __init__(self, hidden_dim: int, gamma: float = 1e-5, channel_dim: int = -1):
        """Per-channel learnable scale [2103.17239]

        Args:
            hidden_dim (int): hidden dimension.
            gamma (float, optional): initial value of scale. Defaults to 1e-5.
        """
        super().__init__()
        self.channel_dim = channel_dim
        self.gamma = nn.Parameter(torch.full((hidden_dim,), gamma))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = [1] * x.ndim
        shape[self.channel_dim] = -1
        return x * self.gamma.view(*shape)
