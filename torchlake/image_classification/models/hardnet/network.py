import math

import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation


class CombConv(nn.Module):

    def __init__(self, input_channel: int, output_channel: int, stride: int = 1):
        """depthwise version of HarDNet conv layer [1909.00948]
        1x1 conv-bn-relu6 -> 3x3 depthwise conv-bn

        Args:
            input_channel (int): input channel size.
            output_channel (int): output channel size.
            stride (int, optional): stride of depthwise conv. Defaults to 1.
        """
        super().__init__()
        self.layers = nn.Sequential(
            Conv2dNormActivation(
                input_channel,
                output_channel,
                1,
                activation_layer=nn.ReLU6,
            ),
            Conv2dNormActivation(
                output_channel,
                output_channel,
                3,
                stride,
                groups=output_channel,
                activation_layer=None,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class HarDBlock(nn.Module):

    def __init__(
        self,
        input_channel: int,
        growth_rate: int,
        growth_multiplier: float,
        num_layer: int,
        depthwise: bool = False,
    ):
        """harmonic dense block [1909.00948]
        layer k takes outputs of layer k - 2^n for every n where 2^n divides k (layer 0 is the input),
        and has growth_rate * growth_multiplier^m channels, m is the number of such n > 0.
        output is the concatenation of odd layers and the last layer.

        Args:
            input_channel (int): input channel size.
            growth_rate (int): base output channel size of each layer.
            growth_multiplier (float): channel multiplier of layers with more links.
            num_layer (int): number of layers.
            depthwise (bool, optional): use 1x1 conv + depthwise conv instead of 3x3 conv. Defaults to False.
        """
        super().__init__()
        channels = [input_channel]
        self.links: list[list[int]] = []
        self.layers = nn.ModuleList()
        for k in range(1, num_layer + 1):
            # 2^n divides k for n = 0 .. m, m is the number of trailing zeros of k
            m = (k & -k).bit_length() - 1
            link = [k - 2**n for n in range(m + 1)]
            # multiply left to right like official, then round to an even number
            output_channel = int(math.prod([growth_rate] + [growth_multiplier] * m) + 1) // 2 * 2
            input_channel = sum(channels[i] for i in link)

            self.links.append(link)
            channels.append(output_channel)
            self.layers.append(
                CombConv(input_channel, output_channel)
                if depthwise
                else Conv2dNormActivation(
                    input_channel,
                    output_channel,
                    3,
                    activation_layer=nn.ReLU6,
                )
            )

        # odd layers and the last layer
        self.output_indices = [k for k in range(1, num_layer + 1) if k % 2 or k == num_layer]
        self.output_channel = sum(channels[k] for k in self.output_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for link, layer in zip(self.links, self.layers):
            y = torch.cat([features[i] for i in link], 1)
            features.append(layer(y))

        return torch.cat([features[i] for i in self.output_indices], 1)
