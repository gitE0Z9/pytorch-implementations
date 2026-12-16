from math import ceil

import torch
from torch import nn
from torchvision.ops import StochasticDepth

from torchlake.common.models.layer_scale.network import LayerScale
from torchlake.common.models.residual import ResBlock


class LargeKernelAttention(nn.Module):
    def __init__(self, hidden_dim: int, kernel: int = 21, dilation: int = 3):
        """large kernel attention (LKA) in paper [2202.09741]
        a 21x21 conv decomposed into 5x5 depthwise conv, 7x7 depthwise conv with dilation 3 and 1x1 conv,
        the result is multiplied to the input as attention, without sigmoid.

        Args:
            hidden_dim (int): channel size
            kernel (int): large kernel size, K in paper. Defaults to 21.
            dilation (int): dilation, d in paper. Defaults to 3.
        """
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                2 * dilation - 1,
                padding=(2 * dilation - 1) // 2,
                groups=hidden_dim,
            ),
            nn.Conv2d(
                hidden_dim,
                hidden_dim,
                ceil(kernel / dilation),
                padding=dilation**2,
                dilation=dilation,
                groups=hidden_dim,
            ),
            nn.Conv2d(hidden_dim, hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.layers(x)


class VANBlock(nn.Module):
    def __init__(
        self,
        input_channel: int,
        kernel: int = 21,
        dilation: int = 3,
        expansion_factor: float = 4,
        drop_path: float = 0,
        layer_scale: float = 1e-2,
    ):
        """block of visual attention network in paper [2202.09741]
        bn -> 1x1 -> gelu -> lka -> 1x1, then bn -> ffn with 3x3 depthwise conv, both residual with layer scale

        Args:
            input_channel (int): channel size
            kernel (int): large kernel size, K in paper. Defaults to 21.
            dilation (int): dilation, d in paper. Defaults to 3.
            expansion_factor (float, optional): expansion ratio of the ffn. Defaults to 4.
            drop_path (float, optional): stochastic depth probability. Defaults to 0.
            layer_scale (float, optional): initial value of layer scale. Defaults to 1e-2.
        """
        super().__init__()
        hidden_dim = int(input_channel * expansion_factor)

        self.norm1 = nn.BatchNorm2d(input_channel)
        self.attention = ResBlock(
            input_channel,
            input_channel,
            nn.Sequential(
                nn.Conv2d(input_channel, input_channel, 1),
                nn.GELU(),
                LargeKernelAttention(input_channel, kernel, dilation),
                nn.Conv2d(input_channel, input_channel, 1),
            ),
            activation=None,
        )
        self.layer_scale1 = LayerScale(input_channel, layer_scale, channel_dim=1)

        self.norm2 = nn.BatchNorm2d(input_channel)
        self.mlp = nn.Sequential(
            nn.Conv2d(input_channel, hidden_dim, 1),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, input_channel, 1),
        )
        self.layer_scale2 = LayerScale(input_channel, layer_scale, channel_dim=1)

        self.drop_path = StochasticDepth(drop_path, "row")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm1(x)
        # paper page 5: modified layer scale
        # https://github.com/Visual-Attention-Network/VAN-Classification/blob/e19779b53a1b0828b51ecb4412d577541aee83a7/models/van.py#L76-L83
        y = x + self.drop_path(self.layer_scale1(self.attention(y) + y))
        y = self.norm2(y)
        return y + self.drop_path(self.layer_scale2(self.mlp(y)))
