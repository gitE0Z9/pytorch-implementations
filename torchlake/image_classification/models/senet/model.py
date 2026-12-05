from ..resnet.model import BasicBlockArgs, BottleneckArgs, ResNet, StemArgs
from .network import SEBasicBlock, SEBottleNeck, SEXBasicBlock, SEXBottleNeck


class SEResNet(ResNet):
    @property
    def config(self) -> tuple[BasicBlockArgs | BottleneckArgs | StemArgs]:
        """parameter of layers

        Returns:
            tuple[BasicBlockArgs | BottleneckArgs | StemArgs]: parameters of layers
        """
        return (
            self._config
            or {
                18: (
                    StemArgs(64),
                    BasicBlockArgs(64, 2, SEBasicBlock),  # less block
                    BasicBlockArgs(128, 2, SEBasicBlock),  # less block
                    BasicBlockArgs(256, 2, SEBasicBlock),  # less block
                    BasicBlockArgs(512, 2, SEBasicBlock),  # less block
                ),
                34: (
                    StemArgs(64),
                    BasicBlockArgs(64, 3, SEBasicBlock),  # narrower
                    BasicBlockArgs(128, 4, SEBasicBlock),  # narrower
                    BasicBlockArgs(256, 6, SEBasicBlock),  # narrower
                    BasicBlockArgs(512, 3, SEBasicBlock),  # narrower
                ),
                50: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, SEBottleNeck),
                    BottleneckArgs(128, 4, 4, SEBottleNeck),
                    BottleneckArgs(256, 4, 6, SEBottleNeck),
                    BottleneckArgs(512, 4, 3, SEBottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, SEBottleNeck),
                    BottleneckArgs(128, 4, 4, SEBottleNeck),
                    BottleneckArgs(256, 4, 23, SEBottleNeck),  # more block
                    BottleneckArgs(512, 4, 3, SEBottleNeck),
                ),
                152: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, SEBottleNeck),
                    BottleneckArgs(128, 4, 8, SEBottleNeck),  # more block
                    BottleneckArgs(256, 4, 36, SEBottleNeck),  # more block
                    BottleneckArgs(512, 4, 3, SEBottleNeck),
                ),
            }[self.key]
        )


class SEResNeXt(ResNet):
    @property
    def config(self) -> tuple[BasicBlockArgs | BottleneckArgs | StemArgs]:
        """parameter of layers

        Returns:
            tuple[BasicBlockArgs | BottleneckArgs | StemArgs]: parameters of layers
        """
        return (
            self._config
            or {
                18: (
                    StemArgs(64),
                    BasicBlockArgs(64, 2, SEXBasicBlock),  # less block
                    BasicBlockArgs(128, 2, SEXBasicBlock),  # less block
                    BasicBlockArgs(256, 2, SEXBasicBlock),  # less block
                    BasicBlockArgs(512, 2, SEXBasicBlock),  # less block
                ),
                34: (
                    StemArgs(64),
                    BasicBlockArgs(64, 3, SEXBasicBlock),  # narrower
                    BasicBlockArgs(128, 4, SEXBasicBlock),  # narrower
                    BasicBlockArgs(256, 6, SEXBasicBlock),  # narrower
                    BasicBlockArgs(512, 3, SEXBasicBlock),  # narrower
                ),
                50: (
                    StemArgs(64),
                    BottleneckArgs(128, 2, 3, SEXBottleNeck),
                    BottleneckArgs(256, 2, 4, SEXBottleNeck),
                    BottleneckArgs(512, 2, 6, SEXBottleNeck),
                    BottleneckArgs(1024, 2, 3, SEXBottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(128, 2, 3, SEXBottleNeck),
                    BottleneckArgs(256, 2, 4, SEXBottleNeck),
                    BottleneckArgs(512, 2, 23, SEXBottleNeck),  # more block
                    BottleneckArgs(1024, 2, 3, SEXBottleNeck),
                ),
                152: (
                    StemArgs(64),
                    BottleneckArgs(128, 2, 3, SEXBottleNeck),
                    BottleneckArgs(256, 2, 8, SEXBottleNeck),  # more block
                    BottleneckArgs(512, 2, 36, SEXBottleNeck),  # more block
                    BottleneckArgs(1024, 2, 3, SEXBottleNeck),
                ),
            }[self.key]
        )
