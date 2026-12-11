import torch
import torch.nn.functional as F
from torch import nn

from torchlake.common.mixins.network import SEMixin
from torchlake.common.models import ConvBNReLU

from ..resnet.network import BottleNeck


class GatherExcite2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        extent_ratio: int | None = None,
        parametrized_gather: bool = True,
        parametrized_excite: bool = False,
        feature_map_size: tuple[int, int] | None = None,
        reduction_ratio: int = 16,
    ):
        """gather-excite operator in paper [1810.12348v3]
        gather context of each extent -> (mlp) -> nearest interpolation -> sigmoid -> rescale input
        GE-θ⁻ is parametrized_gather=False, GE-θ is parametrized_gather=True, GE-θ⁺ is parametrized_gather=True and parametrized_excite=True

        Args:
            input_channel (int): input channel size
            extent_ratio (int | None, optional): extent ratio e, a power of 2, global if None. Defaults to None.
            parametrized_gather (bool, optional): gather with depthwise convs instead of average pooling. Defaults to True.
            parametrized_excite (bool, optional): excite with a 1x1 conv bottleneck before the sigmoid. Defaults to False.
            feature_map_size (tuple[int, int] | None, optional): height and width of input, required by the global depthwise conv. Defaults to None.
            reduction_ratio (int, optional): reduction ratio of the mlp. Defaults to 16.
        """
        super().__init__()
        if extent_ratio is not None:
            assert extent_ratio.bit_count() == 1, "extent ratio has to be power of 2"
        self.extent_ratio = extent_ratio

        # official repo: gather/bn is followed by relu only in GE-θ⁺, before the mlp
        # https://github.com/hujie-frank/GENet/blob/ae791f84056bc72aa1ac30ccee234e3e9f696e28/models/RN50-GEPP.prototxt#L317-L322
        activation = nn.ReLU(True) if parametrized_excite else None
        if not parametrized_gather:
            self.gather = (
                nn.AdaptiveAvgPool2d(1)
                if extent_ratio is None
                # official repo figure: kernel 2e-1 with stride e, padding not given, e-1 keeps output ceil(H/e)
                # https://github.com/hujie-frank/GENet/blob/ae791f84056bc72aa1ac30ccee234e3e9f696e28/figures/GEPF8.jpg
                else nn.AvgPool2d(
                    2 * extent_ratio - 1,
                    extent_ratio,
                    padding=extent_ratio - 1,
                    count_include_pad=False,
                )
            )
        elif extent_ratio is None:
            # official repo: depthwise conv with kernel of the whole feature map, then bn
            # https://github.com/hujie-frank/GENet/blob/ae791f84056bc72aa1ac30ccee234e3e9f696e28/models/RN50-GEP.prototxt#L263-L316
            self.gather = ConvBNReLU(
                input_channel,
                input_channel,
                feature_map_size,
                group=input_channel,
                activation=activation,
            )
        else:
            # paper says e/2 convs, official repo figure has log2(e) stride-2 convs, no relu after the last
            # https://github.com/hujie-frank/GENet/blob/ae791f84056bc72aa1ac30ccee234e3e9f696e28/figures/GEP8.jpg
            num_conv = extent_ratio.bit_length() - 1
            self.gather = nn.Sequential(
                *[
                    ConvBNReLU(
                        input_channel,
                        input_channel,
                        3,
                        stride=2,
                        padding=1,
                        group=input_channel,
                        activation=(nn.ReLU(True) if i < num_conv - 1 else activation),
                    )
                    for i in range(num_conv)
                ]
            )

        self.excite = None
        if parametrized_excite:
            # official repo: GE-θ⁺ mlp exists only with global extent, put before interpolation here as in paper
            # https://github.com/hujie-frank/GENet/blob/ae791f84056bc72aa1ac30ccee234e3e9f696e28/models/RN50-GEPP.prototxt#L323-L382
            self.excite = nn.Sequential(
                nn.Conv2d(input_channel, input_channel // reduction_ratio, 1),
                nn.ReLU(True),
                nn.Conv2d(input_channel // reduction_ratio, input_channel, 1),
            )

    def get_attention(self, x: torch.Tensor) -> torch.Tensor:
        y = self.gather(x)
        if self.excite is not None:
            y = self.excite(y)

        # global context broadcasts, no interpolation needed
        if self.extent_ratio is not None:
            y = F.interpolate(y, size=x.shape[-2:], mode="nearest")

        return y.sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.get_attention(x)


class GEBottleNeck(SEMixin, BottleNeck):
    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int = 1,
        expansion_factor: int = 4,
        pre_activation: bool = False,
        extent_ratio: int | None = None,
        parametrized_gather: bool = True,
        parametrized_excite: bool = False,
        feature_map_size: tuple[int, int] | None = None,
    ):
        """bottleneck block in gather-excite resnet [1810.12348v3], resnet bottleneck followed by gather-excite, the same position as se
        kernel: 1x1 -> 3x3 -> 1x1 -> ge
        channel: input_channel -> hidden_dim -> expansion_factor * hidden_dim

        Args:
            input_channel (int): input channel size
            hidden_dim (int): hidden dimension
            stride (int, optional): stride of block. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
            pre_activation (bool, optional): put activation before convolution layer in paper[1603.05027v3]. Defaults to False.
            extent_ratio (int | None, optional): extent ratio e, a power of 2, global if None. Defaults to None.
            parametrized_gather (bool, optional): gather with depthwise convs instead of average pooling. Defaults to True.
            parametrized_excite (bool, optional): excite with a 1x1 conv bottleneck before the sigmoid. Defaults to False.
            feature_map_size (tuple[int, int] | None, optional): height and width of output, required by the global depthwise conv. Defaults to None.
        """
        super().__init__(
            input_channel,
            hidden_dim,
            stride,
            expansion_factor,
            pre_activation,
        )
        self.se = GatherExcite2d(
            hidden_dim * expansion_factor,
            extent_ratio,
            parametrized_gather,
            parametrized_excite,
            feature_map_size,
        )
