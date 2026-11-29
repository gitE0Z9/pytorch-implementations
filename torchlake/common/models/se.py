from typing import Literal

import torch
from torch import nn


class SqueezeExcitation(nn.Module):

    def __init__(
        self,
        input_channel: int,
        reduction_ratio: float = 1,
        activations: tuple[nn.Module | None] = (nn.ReLU(True), nn.Sigmoid()),
        dimension: Literal["1d", "2d", "3d"] = "2d",
    ):
        """Squeeze and excitation module from [1709.01507v4]

        Args:
            input_channel (int):input channel size.
            reduction_ratio (float, optional): reduction ratio. Defaults to 1.
            activations (tuple[nn.Module  |  None], optional): activations for fc1 and fc2. Defaults to (nn.ReLU(True), nn.Sigmoid()).
            dimension (Literal["1d", "2d", "3d"], optional): spatial dimension of input. Defaults to "2d".
        """
        super().__init__()
        conv_class = {
            "1d": nn.Conv1d,
            "2d": nn.Conv2d,
            "3d": nn.Conv3d,
        }[dimension]
        # squeeze over all spatial axes
        self.spatial_dims = tuple(range(2, 2 + int(dimension[0])))

        self.s = conv_class(input_channel, input_channel // reduction_ratio, 1)
        self.e = conv_class(input_channel // reduction_ratio, input_channel, 1)
        self.s_activation, self.e_activation = (
            activation or nn.Identity() for activation in activations
        )

    def get_attention(self, x: torch.Tensor) -> torch.Tensor:
        y = x.mean(self.spatial_dims, keepdim=True)
        y = self.s(y)
        y = self.s_activation(y)
        y = self.e(y)
        return self.e_activation(y)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.get_attention(x)
