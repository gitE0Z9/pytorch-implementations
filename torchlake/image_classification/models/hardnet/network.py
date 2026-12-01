import math

import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models import ConvBNReLU


# paper fig. 3b, named after CombConvLayer of the official code
# https://github.com/PingoLH/Pytorch-HarDNet/blob/de9662f30ffa7474c8a24b4bceb38b49be0903a0/hardnet.py#L14-L21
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


def get_harmonic_links(
    growth_rate: int,
    growth_multiplier: float,
    num_layer: int,
) -> tuple[list[list[int]], list[int]]:
    """links and output channels of layers in a harmonic dense block [1909.00948]
    layer k takes outputs of layer k - 2^n for every n where 2^n divides k (layer 0 is the input),
    and has growth_rate * growth_multiplier^m channels, m is the number of such n > 0.

    Args:
        growth_rate (int): base output channel size of each layer.
        growth_multiplier (float): channel multiplier of layers with more links.
        num_layer (int): number of layers.

    Returns:
        tuple[list[list[int]], list[int]]: links of layer 1 .. num_layer, output channels of layer 1 .. num_layer.
    """
    links, channels = [], []
    for k in range(1, num_layer + 1):
        # 2^n divides k for n = 0 .. m, m is the number of trailing zeros of k
        m = (k & -k).bit_length() - 1
        links.append([k - 2**n for n in range(m + 1)])
        # multiply left to right like official, then round to an even number
        channels.append(
            int(math.prod([growth_rate] + [growth_multiplier] * m) + 1) // 2 * 2
        )

    return links, channels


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
        layers are linked as get_harmonic_links,
        output is the concatenation of odd layers and the last layer.

        Args:
            input_channel (int): input channel size.
            growth_rate (int): base output channel size of each layer.
            growth_multiplier (float): channel multiplier of layers with more links.
            num_layer (int): number of layers.
            depthwise (bool, optional): use 1x1 conv + depthwise conv instead of 3x3 conv. Defaults to False.
        """
        super().__init__()
        self.links, layer_channels = get_harmonic_links(
            growth_rate, growth_multiplier, num_layer
        )
        channels = [input_channel, *layer_channels]

        self.layers = nn.ModuleList()
        for link, output_channel in zip(self.links, layer_channels):
            input_channel = sum(channels[i] for i in link)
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
        self.output_indices = [
            k for k in range(1, num_layer + 1) if k % 2 or k == num_layer
        ]
        self.output_channel = sum(channels[k] for k in self.output_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for link, layer in zip(self.links, self.layers):
            y = torch.cat([features[i] for i in link], 1)
            features.append(layer(y))

        return torch.cat([features[i] for i in self.output_indices], 1)


class DenseHarDBlock(nn.Module):

    def __init__(
        self,
        input_channel: int,
        growth_rate: int,
        growth_multiplier: float,
        num_layer: int,
    ):
        """harmonic dense block of the DenseNet-style HarDNet [1909.00948]
        same links and channels as HarDBlock, but layers are BN-ReLU-Conv with a bottleneck on some layers,
        and the input is bypassed as a part of the output, i.e. global dense connection.

        Args:
            input_channel (int): input channel size.
            growth_rate (int): base output channel size of each layer.
            growth_multiplier (float): channel multiplier of layers with more links.
            num_layer (int): number of layers.
        """
        super().__init__()
        self.links, layer_channels = get_harmonic_links(
            growth_rate, growth_multiplier, num_layer
        )
        channels = [input_channel, *layer_channels]

        self.layers = nn.ModuleList()
        for k, (link, output_channel) in enumerate(zip(self.links, layer_channels), 1):
            input_channel = sum(channels[i] for i in link)

            layer = nn.Sequential()
            # paper only says 16 layers become 20 with bottlenecks counted,
            # bottlenecks on layers divisible by 4, i.e. the most linked ones, match the depth of 96, 117 and 138
            if k % 4 == 0:
                # sqrt(c_in / c_out) * c_out, sec 3.2
                hidden_dim = int(math.sqrt(input_channel * output_channel))
                layer.append(ConvBNReLU(input_channel, hidden_dim, 1, conv_last=True))
                input_channel = hidden_dim
            layer.append(
                ConvBNReLU(input_channel, output_channel, 3, padding=1, conv_last=True)
            )
            self.layers.append(layer)

        # input, odd layers and the last layer
        self.output_indices = [0] + [
            k for k in range(1, num_layer + 1) if k % 2 or k == num_layer
        ]
        self.output_channel = sum(channels[k] for k in self.output_indices)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = [x]
        for link, layer in zip(self.links, self.layers):
            y = torch.cat([features[i] for i in link], 1)
            features.append(layer(y))

        return torch.cat([features[i] for i in self.output_indices], 1)


class InvertedTransition(nn.Module):

    def __init__(self, input_channel: int, output_channel: int):
        """inverted transition down module [1909.00948], fig. 3a
        avg pool and max pool are concatenated before Conv1x1, half CIO of Conv1x1 at the cost of doubled weights

        Args:
            input_channel (int): input channel size.
            output_channel (int): output channel size.
        """
        super().__init__()
        # paper doesn't show where BN-ReLU goes, we still follow pre-activate design
        self.norm = nn.Sequential(
            nn.BatchNorm2d(input_channel),
            nn.ReLU(True),
        )
        self.avg_pool = nn.AvgPool2d(2, 2)
        self.max_pool = nn.MaxPool2d(2, 2)
        self.conv = nn.Conv2d(input_channel * 2, output_channel, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        y = torch.cat([self.avg_pool(y), self.max_pool(y)], 1)
        return self.conv(y)
