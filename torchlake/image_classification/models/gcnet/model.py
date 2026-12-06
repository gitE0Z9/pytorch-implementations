from typing import Literal

from ..resnet.model import BottleneckArgs, ResNet, StemArgs
from ..resnet.network import BottleNeckB
from .network import GCBottleNeck


class GCResNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal[50, 101] = 50,
        config: tuple[BottleneckArgs | StemArgs] | None = None,
    ):
        """GCNet [1904.11492], resnet with global context blocks in c3, c4 and c5

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            key (Literal[50, 101], optional): model variant. Defaults to 50.
            config (tuple[BottleneckArgs | StemArgs] | None, optional): stage config, layer_cls of each stage can be GCBottleNeck or BottleNeckB. Defaults to None.
        """
        super().__init__(input_channel, output_size, False, key, config)

    @property
    def config(self) -> tuple[BottleneckArgs]:
        # official specs: mmdetection resnet in pytorch style, stride on 3x3 conv
        return (
            self._config
            or {
                50: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, BottleNeckB),
                    BottleneckArgs(128, 4, 4, GCBottleNeck),
                    BottleneckArgs(256, 4, 6, GCBottleNeck),
                    BottleneckArgs(512, 4, 3, GCBottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, BottleNeckB),
                    BottleneckArgs(128, 4, 4, GCBottleNeck),
                    BottleneckArgs(256, 4, 23, GCBottleNeck),
                    BottleneckArgs(512, 4, 3, GCBottleNeck),
                ),
            }[self.key]
        )
