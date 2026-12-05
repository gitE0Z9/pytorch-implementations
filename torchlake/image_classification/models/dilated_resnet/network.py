import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation


class DilatedConvBlock(nn.Module):

    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        stride: int = 1,
        dilation: int = 1,
    ):
        """basic block of DRN [1705.09914], dilated version of resnet basic block
        kernel: 3x3 -> 3x3, stride on the first conv

        Args:
            input_channel (int): input channel size.
            output_channel (int): output channel size.
            stride (int, optional): stride of the first conv. Defaults to 1.
            dilation (int, optional): dilation of both convs. Defaults to 1.
        """
        super().__init__()
        self.layers = nn.Sequential(
            Conv2dNormActivation(
                input_channel,
                output_channel,
                3,
                stride=stride,
                padding=dilation,
                dilation=dilation,
            ),
            Conv2dNormActivation(
                output_channel,
                output_channel,
                3,
                padding=dilation,
                dilation=dilation,
                activation_layer=None,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DilatedBottleNeck(nn.Module):

    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int = 1,
        dilation: int = 1,
        expansion_factor: int = 4,
    ):
        """bottleneck block of DRN [1705.09914], dilated version of resnet bottleneck
        kernel: 1x1 -> 3x3 -> 1x1, stride and dilation on the 3x3 conv

        Args:
            input_channel (int): input channel size.
            hidden_dim (int): hidden dimension.
            stride (int, optional): stride of the 3x3 conv. Defaults to 1.
            dilation (int, optional): dilation of the 3x3 conv. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
        """
        super().__init__()
        self.layers = nn.Sequential(
            Conv2dNormActivation(input_channel, hidden_dim, 1),
            Conv2dNormActivation(
                hidden_dim,
                hidden_dim,
                3,
                stride=stride,
                padding=dilation,
                dilation=dilation,
            ),
            Conv2dNormActivation(
                hidden_dim,
                hidden_dim * expansion_factor,
                1,
                activation_layer=None,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
