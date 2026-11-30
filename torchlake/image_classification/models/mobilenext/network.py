from math import ceil

import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.utils.numerical import make_divisible


class SandglassBlock(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        stride: int = 1,
        reduction_ratio: int = 6,
        identity_multiplier: float = 1,
        head_depthwise: bool = True,
        tail_depthwise: bool = True,
    ):
        """sandglass block in paper [2007.02269]
        dw 3x3, relu6 -> 1x1 reduce, linear -> 1x1 expand, relu6 -> dw 3x3, linear, stride

        Args:
            input_channel (int): input channel size
            output_channel (int): output channel size
            stride (int, optional): stride of the tail depthwise conv. Defaults to 1.
            reduction_ratio (int, optional): hidden dim = input channel / reduction ratio. Defaults to 6.
            identity_multiplier (float, optional): portion of channels added by the shortcut, alpha in paper. Defaults to 1.
            head_depthwise (bool, optional): enable the first depthwise conv. Defaults to True.
            tail_depthwise (bool, optional): enable the last depthwise conv. Defaults to True.
        """
        super().__init__()
        assert tail_depthwise or stride == 1, "stride needs the tail depthwise conv"
        # no shortcut if the shape changes
        # the first alpha * M channels are added with the identity
        self.identity_channel = (
            int(input_channel * identity_multiplier)
            if input_channel == output_channel and stride == 1
            else 0
        )

        # official: hidden dim is at least output channel / 6, rounded to multiple of 16
        hidden_dim = input_channel // reduction_ratio
        if hidden_dim < output_channel / 6:
            hidden_dim = make_divisible(ceil(output_channel / 6), 16, round_limit=0.9)

        self.layers = nn.Sequential(
            Conv2dNormActivation(
                input_channel,
                hidden_dim,
                1,
                activation_layer=None,
            ),
            Conv2dNormActivation(
                hidden_dim,
                output_channel,
                1,
                activation_layer=nn.ReLU6,
            ),
        )

        if head_depthwise:
            self.layers.insert(
                0,
                Conv2dNormActivation(
                    input_channel,
                    input_channel,
                    3,
                    groups=input_channel,
                    activation_layer=nn.ReLU6,
                ),
            )

        if tail_depthwise:
            self.layers.append(
                Conv2dNormActivation(
                    output_channel,
                    output_channel,
                    3,
                    stride=stride,
                    groups=output_channel,
                    activation_layer=None,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.layers(x)
        if self.identity_channel != 0:
            y[:, : self.identity_channel] += x[:, : self.identity_channel]

        return y
