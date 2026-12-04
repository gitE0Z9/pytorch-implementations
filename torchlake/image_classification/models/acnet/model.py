from copy import deepcopy
from typing import Literal

from torch import nn

from ..resnet.model import ConvBlockArgs, ResNet
from .network import ACB, ACConvBlock


class ACNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal[18, 56] = 18,
        config: tuple[ConvBlockArgs] | None = None,
    ):
        """ResNet with asymmetric convolution blocks of ACNet [1908.03930]
        every 3x3 conv is replaced by ACB, 1x1 and kernels >= 7 stay plain as in official builder.

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            key (Literal[18, 56], optional): 18 for imagenet, 56 for cifar. Defaults to 18.
            config (tuple[ConvBlockArgs] | None, optional): stage config, format is (input_dim, output_dim, number_block, layer_cls). Defaults to None.
        """
        super().__init__(input_channel, output_size, False, key, config)

    @property
    def config(self) -> tuple[ConvBlockArgs]:
        return (
            self._config
            or {
                18: (
                    ConvBlockArgs(64, 64, 2, ACConvBlock),
                    ConvBlockArgs(64, 128, 2, ACConvBlock),
                    ConvBlockArgs(128, 256, 2, ACConvBlock),
                    ConvBlockArgs(256, 512, 2, ACConvBlock),
                ),
                # resnet-56 for cifar [1512.03385] section 4.2
                56: (
                    ConvBlockArgs(16, 16, 9, ACConvBlock),
                    ConvBlockArgs(16, 32, 9, ACConvBlock),
                    ConvBlockArgs(32, 64, 9, ACConvBlock),
                ),
            }[self.key]
        )

    def build_foot(self, input_channel: int):
        # imagenet: 7x7 stem stays plain, official builder skips kernels >= 7
        if self.key == 18:
            super().build_foot(input_channel)
            return

        # cifar: 3x3 stem, no max pooling
        self.foot = nn.Sequential(
            ACB(input_channel, self.config[0].input_dim, 3),
            nn.ReLU(True),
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
