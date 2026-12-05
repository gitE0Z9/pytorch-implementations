from ..resnet.model import BasicBlockArgs, BottleneckArgs, ResNet, StemArgs
from .network import BasicBlock, BottleNeck


class ResNeXt(ResNet):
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
                    BasicBlockArgs(64, 2, BasicBlock),  # less block
                    BasicBlockArgs(128, 2, BasicBlock),  # less block
                    BasicBlockArgs(256, 2, BasicBlock),  # less block
                    BasicBlockArgs(512, 2, BasicBlock),  # less block
                ),
                34: (
                    StemArgs(64),
                    BasicBlockArgs(64, 3, BasicBlock),  # narrower
                    BasicBlockArgs(128, 4, BasicBlock),  # narrower
                    BasicBlockArgs(256, 6, BasicBlock),  # narrower
                    BasicBlockArgs(512, 3, BasicBlock),  # narrower
                ),
                50: (
                    StemArgs(64),
                    BottleneckArgs(128, 2, 3, BottleNeck),
                    BottleneckArgs(256, 2, 4, BottleNeck),
                    BottleneckArgs(512, 2, 6, BottleNeck),
                    BottleneckArgs(1024, 2, 3, BottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(128, 2, 3, BottleNeck),
                    BottleneckArgs(256, 2, 4, BottleNeck),
                    BottleneckArgs(512, 2, 23, BottleNeck),  # more block
                    BottleneckArgs(1024, 2, 3, BottleNeck),
                ),
                152: (
                    StemArgs(64),
                    BottleneckArgs(128, 2, 3, BottleNeck),
                    BottleneckArgs(256, 2, 8, BottleNeck),  # more block
                    BottleneckArgs(512, 2, 36, BottleNeck),  # more block
                    BottleneckArgs(1024, 2, 3, BottleNeck),
                ),
            }[self.key]
        )
