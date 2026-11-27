import torch
from torch import nn


# pytorch's official implementation can't be derivated.
class ChannelShuffle(nn.Module):
    def __init__(self, groups: int = 1):
        """Channel shuffle layer in paper [1707.01083v2]

        Args:
            groups (int, optional): number of groups of channels. Defaults to 1.
        """
        super().__init__()
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            x.unflatten(1, (self.groups, x.size(1) // self.groups))
            .transpose(1, 2)
            .reshape(*x.shape)
        )
