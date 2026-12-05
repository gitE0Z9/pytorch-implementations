from typing import Literal

from torch import nn

from ..mobilenetv2.model import MobileNetV2
from ..resnet.model import BottleneckArgs, ResNet, StemArgs
from .network import ECABottleNeck, ECAInvertedResidualBlock


class ECAResNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal[50, 101, 152] = 50,
        config: tuple[BottleneckArgs | StemArgs] | None = None,
    ):
        """ECA-Net [1910.03151], resnet with efficient channel attention in every bottleneck

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            key (Literal[50, 101, 152], optional): model variant. Defaults to 50.
            config (tuple[StemArgs | BottleneckArgs] | None, optional): stage config, format is (input_dim, hidden_dim, expansion, number_block, layer_cls). Defaults to None.
        """
        super().__init__(input_channel, output_size, False, key, config)

    @property
    def config(self) -> tuple[StemArgs | BottleneckArgs]:
        # official specs: torchvision resnet with stride on 3x3 conv
        # official: released weights use fixed eca kernels per stage, 3,5,5,7 for resnet-50 and 3,3,5,7 for resnet-101,
        # the adaptive kernel of paper gives 5,5,5,7 for channels 256,512,1024,2048
        # https://github.com/BangguWu/ECANet/blob/b332f6b3e6e2afe8a3287dc8ee8440a0fbec74c4/README.md
        return (
            self._config
            or {
                50: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, ECABottleNeck),
                    BottleneckArgs(128, 4, 4, ECABottleNeck),
                    BottleneckArgs(256, 4, 6, ECABottleNeck),
                    BottleneckArgs(512, 4, 3, ECABottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, ECABottleNeck),
                    BottleneckArgs(128, 4, 4, ECABottleNeck),
                    BottleneckArgs(256, 4, 23, ECABottleNeck),
                    BottleneckArgs(512, 4, 3, ECABottleNeck),
                ),
                152: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, ECABottleNeck),
                    BottleneckArgs(128, 4, 8, ECABottleNeck),
                    BottleneckArgs(256, 4, 36, ECABottleNeck),
                    BottleneckArgs(512, 4, 3, ECABottleNeck),
                ),
            }[self.key]
        )


class ECAMobileNetV2(MobileNetV2):
    """ECA-MobileNetV2 [1910.03151], mobilenet v2 with eca in every inverted residual block"""

    def build_blocks(self, **kwargs):
        # official: eca kernel is 1 for channels below 96, else 3, the adaptive kernel of paper gives 3 or 5
        # https://github.com/BangguWu/ECANet/blob/b332f6b3e6e2afe8a3287dc8ee8440a0fbec74c4/models/eca_mobilenetv2.py#L77-L80
        self.blocks = nn.Sequential()
        for in_c, out_c, stride, expansion_ratio, num_layer in self.config:
            for l in range(num_layer):
                self.blocks.append(
                    ECAInvertedResidualBlock(
                        int((in_c if l == 0 else out_c) * self.width_multiplier),
                        int(out_c * self.width_multiplier),
                        stride=stride if l == 0 else 1,
                        expansion_ratio=expansion_ratio,
                    )
                )
