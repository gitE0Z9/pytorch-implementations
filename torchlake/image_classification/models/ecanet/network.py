import math

import torch
from torch import nn

from torchlake.common.mixins.network import SEMixin
from torchlake.common.models import ResBlock

from ..mobilenetv2.network import InvertedResidualBlock
from ..resnet.network import BottleNeckB


class EfficientChannelAttention2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        kernel: int | None = None,
        gamma: int = 2,
        b: int = 1,
    ):
        """efficient channel attention module in paper [1910.03151]
        global average pooling -> 1d conv across channels without dimensionality reduction -> sigmoid

        Args:
            input_channel (int): input channel size
            kernel (int | None, optional): kernel size of the 1d conv, adaptively determined by channel size if None. Defaults to None.
            gamma (int, optional): gamma of the mapping from channel size to kernel size. Defaults to 2.
            b (int, optional): b of the mapping from channel size to kernel size. Defaults to 1.
        """
        super().__init__()
        if kernel is None:
            # k = |log2(C) / gamma + b / gamma|_odd, ties are rounded up to the next odd number
            t = (input_channel.bit_length() - 1 + b) // gamma
            kernel = t if t % 2 else t + 1

        self.kernel = kernel
        self.conv = nn.Conv1d(1, 1, kernel, padding=kernel // 2, bias=False)

    def get_attention(self, x: torch.Tensor) -> torch.Tensor:
        # b, 1, c
        y = x.mean((2, 3))[:, None, :]
        y = self.conv(y).sigmoid()

        # b, c, 1, 1
        return y[:, 0, :, None, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.get_attention(x)


class ECABottleNeck(SEMixin, BottleNeckB):
    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int = 1,
        expansion_factor: int = 4,
        pre_activation: bool = False,
        kernel: int | None = None,
        gamma: int = 2,
        b: int = 1,
    ):
        """bottleneck block in eca-net [1910.03151], resnet-b bottleneck followed by eca, the same position as se
        kernel: 1x1 -> 3x3 -> 1x1 -> eca
        channel: input_channel -> hidden_dim -> expansion_factor * hidden_dim

        Args:
            input_channel (int): input channel size
            hidden_dim (int): hidden dimension
            stride (int, optional): stride of block. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
            pre_activation (bool, optional): put activation before convolution layer in paper[1603.05027v3]. Defaults to False.
            kernel (int | None, optional): kernel size of eca, adaptive if None. Defaults to None.
            gamma (int, optional): gamma of the mapping from channel size to kernel size. Defaults to 2.
            b (int, optional): b of the mapping from channel size to kernel size. Defaults to 1.
        """
        super().__init__(
            input_channel,
            hidden_dim,
            stride,
            expansion_factor,
            pre_activation,
        )
        self.se = EfficientChannelAttention2d(
            hidden_dim * expansion_factor,
            kernel,
            gamma=gamma,
            b=b,
        )


class ECAInvertedResidualBlock(InvertedResidualBlock):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        kernel: int = 3,
        stride: int = 1,
        expansion_ratio: int = 1,
        eca_kernel: int | None = None,
        gamma: int = 2,
        b: int = 1,
    ):
        """inverted residual block in eca-net [1910.03151], eca after the linear pointwise conv, before the residual connection

        Args:
            input_channel (int): input channel size.
            output_channel (int): output channel size.
            kernel (int, optional): kernel size of depthwise separable convolution layer. Defaults to 3.
            stride (int, optional): stride of depthwise separable convolution layer. Defaults to 1.
            expansion_ratio (int, optional): expansion ratio. Defaults to 1.
            eca_kernel (int | None, optional): kernel size of eca, adaptive if None. Defaults to None.
            gamma (int, optional): gamma of the mapping from channel size to kernel size. Defaults to 2.
            b (int, optional): b of the mapping from channel size to kernel size. Defaults to 1.
        """
        super().__init__(
            input_channel,
            output_channel,
            kernel,
            stride,
            expansion_ratio,
        )
        bottleneck = (
            self.layer.block if isinstance(self.layer, ResBlock) else self.layer
        )
        bottleneck.layers.append(
            EfficientChannelAttention2d(
                output_channel,
                eca_kernel,
                gamma=gamma,
                b=b,
            )
        )
