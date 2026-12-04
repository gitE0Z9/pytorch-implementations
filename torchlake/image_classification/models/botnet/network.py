import torch
from torch import nn
from torchlake.common.models import ConvBNReLU

from ..aacn.network import RelativePositionAttention2d


class MHSA2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        feature_map_size: tuple[int, int],
        num_head: int = 4,
    ):
        """global multi-head self attention with 2d relative position logits in paper [2101.11605]
        attention of [1904.09925] with all channels attentional and no W^O

        Args:
            input_channel (int): input channel size
            output_channel (int): output channel size
            feature_map_size (tuple[int, int]): height and width of input
            num_head (int, optional): number of heads. Defaults to 4.
        """
        super().__init__()
        assert (
            output_channel % num_head == 0
        ), "output channel must be divisible by number of heads"

        self.qkv = nn.Conv2d(input_channel, 3 * output_channel, 1, bias=False)
        nn.init.normal_(self.qkv.weight, std=0.01)
        self.attention = RelativePositionAttention2d(
            num_head,
            output_channel // num_head,
            feature_map_size,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.attention(*self.qkv(x).chunk(3, 1))


class BoTBottleNeck(nn.Module):
    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        feature_map_size: tuple[int, int],
        stride: int = 1,
        expansion_factor: int = 4,
        num_head: int = 4,
    ):
        """bottleneck transformer block, resnet bottleneck with 3x3 conv replaced by MHSA in paper [2101.11605]
        kernel: 1x1 -> MHSA -> 1x1
        channel: input_channel -> hidden_dim -> expansion_factor * hidden_dim

        Args:
            input_channel (int): input channel size
            hidden_dim (int): hidden dimension
            feature_map_size (tuple[int, int]): height and width of input
            stride (int, optional): stride of block, downsample by 2x2 average pooling after MHSA. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
            num_head (int, optional): number of heads. Defaults to 4.
        """
        super().__init__()
        self.layers = nn.Sequential(
            ConvBNReLU(input_channel, hidden_dim, 1),
            MHSA2d(hidden_dim, hidden_dim, feature_map_size, num_head),
            # strided: avg pool here
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(True),
            ConvBNReLU(
                hidden_dim,
                hidden_dim * expansion_factor,
                1,
                activation=None,
            ),
        )

        if stride > 1:
            # ceil mode: tf padding same, matches strided 1x1 conv shortcut
            # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L257-L258
            self.layers.insert(2, nn.AvgPool2d(2, 2, ceil_mode=True))

        # official repo: last bn gamma init zero
        # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L265-L266
        nn.init.zeros_(self.layers[-1].bn.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
