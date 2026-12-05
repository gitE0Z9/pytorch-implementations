from copy import deepcopy
from typing import Literal

from torch import nn

from ..resnet.model import StemArgs, BasicBlockArgs, ResNet
from .network import ACB, ACBasicBlock


class ACNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal[18, 56] = 18,
        config: tuple[BasicBlockArgs] | None = None,
    ):
        """ResNet with asymmetric convolution blocks of ACNet [1908.03930]
        every 3x3 conv is replaced by ACB.

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            key (Literal[18, 56], optional): 18 for imagenet, 56 for cifar. Defaults to 18.
            config (tuple[BasicBlockArgs] | None, optional): stage config. Defaults to None.
        """
        super().__init__(input_channel, output_size, False, key, config)

    @property
    def config(self) -> tuple[BasicBlockArgs]:
        return (
            self._config
            or {
                # resnet-18 for imagenet, [1512.03385] Table 1
                18: (
                    StemArgs(64),
                    BasicBlockArgs(64, 2, ACBasicBlock),
                    BasicBlockArgs(128, 2, ACBasicBlock),
                    BasicBlockArgs(256, 2, ACBasicBlock),
                    BasicBlockArgs(512, 2, ACBasicBlock),
                ),
                # resnet-56 for cifar, [1512.03385] section 4.2
                56: (
                    StemArgs(16),
                    BasicBlockArgs(16, 9, ACBasicBlock),
                    BasicBlockArgs(32, 9, ACBasicBlock),
                    BasicBlockArgs(64, 9, ACBasicBlock),
                ),
            }[self.key]
        )

    def build_foot(self, input_channel: int):
        # paper: adds 1x3 and 3x1 branches even to AlexNet's 11x11 and 5x5 layers (section 4.2)
        # official repo: keeps nn.Conv2d for kernel size 1 or >= 7, only other sizes become ACB, followed here
        # https://github.com/DingXiaoH/ACNet/blob/748fb0c734b41c48eacaacf7fc5e851e33a63ce8/acnet/acnet_builder.py#L36-L38
        if self.key == 18:
            super().build_foot(input_channel)
        elif self.key == 56:
            # stem of resnet for cifar is a single 3x3 conv without max pooling [1512.03385] section 4.2
            # since kernel size does not match the above rule, swap conv with acb
            self.foot = nn.Sequential(
                ACB(input_channel, self.config[0].output_dim, 3),
                nn.ReLU(True),
            )
        else:
            raise ValueError(
                f"key {self.key} is not supported. Only 18 and 56 are supported"
            )

    def reparameterize(self) -> "ACNet":
        """fuse branches of every ACB into a single conv, for inference only

        Returns:
            ACNet: new reparameterized model
        """
        dest = deepcopy(self)
        if isinstance(dest.foot[0], ACB):
            dest.foot[0] = dest.foot[0].reparameterize()

        for stage in dest.blocks:
            for block in stage:
                layers = block.block.layers
                layers[0] = layers[0].reparameterize()
                layers[2] = layers[2].reparameterize()

        return dest
