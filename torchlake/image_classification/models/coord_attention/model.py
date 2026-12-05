from ..resnet.model import BottleneckArgs, ResNet, StemArgs
from .network import BottleNeck


class CoordAttentionResNet(ResNet):
    @property
    def config(self) -> tuple[StemArgs | BottleneckArgs]:
        """parameter of layers

        Returns:
            tuple[StemArgs | BottleneckArgs]: parameters of layers
        """
        return (
            self._config
            or {
                50: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, BottleNeck),
                    BottleneckArgs(128, 4, 4, BottleNeck),
                    BottleneckArgs(256, 4, 6, BottleNeck),
                    BottleneckArgs(512, 4, 3, BottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, BottleNeck),
                    BottleneckArgs(128, 4, 4, BottleNeck),
                    BottleneckArgs(256, 4, 23, BottleNeck),  # more block
                    BottleneckArgs(512, 4, 3, BottleNeck),
                ),
                152: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, BottleNeck),
                    BottleneckArgs(128, 4, 8, BottleNeck),  # more block
                    BottleneckArgs(256, 4, 36, BottleNeck),  # more block
                    BottleneckArgs(512, 4, 3, BottleNeck),
                ),
            }[self.key]
        )
