from typing import Literal

from torchlake.common.models.coord_conv import CoordConv2d

from ..resnet.model import BottleneckArgs, BasicBlockArgs, ResNet, StemArgs


class CoordConvResNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        pre_activation: bool = False,
        key: Literal[18, 34, 50, 101, 152] = 50,
        coord_output_channel: int = 8,
        config: tuple[BasicBlockArgs | BottleneckArgs | StemArgs] | None = None,
    ):
        """ResNet with an extra CoordConv layer at the beginning [1807.03247]
        the extra layer is a 1x1 CoordConv on image, i, j and r, as in the ImageNet experiment

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            pre_activation (bool, optional): put activation before convolution layer in paper[1603.05027v3]. Defaults to False.
            key (Literal[18, 34, 50, 101, 152], optional): key of configs. Defaults to 50.
            coord_output_channel (int, optional): output channel size of the CoordConv layer. Defaults to 8.
            config (tuple[BasicBlockArgs | BottleneckArgs | StemArgs] | None, optional): stage config. Defaults to None.
        """
        self.coord_output_channel = coord_output_channel
        super().__init__(input_channel, output_size, pre_activation, key, config)

    def build_foot(self, input_channel: int):
        super().build_foot(self.coord_output_channel)
        # paper: no normalization or activation mentioned after the CoordConv layer
        self.foot.insert(
            0,
            CoordConv2d(input_channel, self.coord_output_channel, 1, with_r=True),
        )
