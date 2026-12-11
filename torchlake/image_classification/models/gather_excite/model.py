from math import ceil
from typing import Literal

from torch import nn

from torchlake.common.models import ResBlock

from ..resnet.model import BottleneckArgs, ResNet, StemArgs
from .network import GEBottleNeck


class GEResNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal[50, 101] = 50,
        extent_ratio: int | None = None,
        image_size: int = 224,
        parametrized_gather: bool = True,
        parametrized_excite: bool = False,
        config: tuple[BottleneckArgs] | None = None,
    ):
        """Gather-Excite ResNet [1810.12348v3], resnet with gather-excite in every bottleneck

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            image_size (int, optional): input image size, the only size accepted by the global depthwise gather. Defaults to 224.
            key (Literal[50, 101], optional): model variant. Defaults to 50.
            extent (int | None, optional): extent ratio e of every block, a power of 2, global if None. Defaults to None.
            parametrized_gather (bool, optional): gather with depthwise convs instead of average pooling. Defaults to True.
            parametrized_excite (bool, optional): excite with a 1x1 conv bottleneck before the sigmoid. Defaults to False.
            config (tuple[BottleneckArgs] | None, optional): stage config, layer_cls of each stage can be GEBottleNeck or BottleNeck. Defaults to None.
        """
        self.image_size = image_size
        self.extent_ratio = extent_ratio
        self.parametrized_gather = parametrized_gather
        self.parametrized_excite = parametrized_excite
        super().__init__(input_channel, output_size, False, key, config)

    @property
    def config(self) -> tuple[BottleneckArgs]:
        # https://github.com/hujie-frank/GENet/blob/ae791f84056bc72aa1ac30ccee234e3e9f696e28/models/RN50-GEP.prototxt#L882
        return (
            self._config
            or {
                50: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, GEBottleNeck),
                    BottleneckArgs(128, 4, 4, GEBottleNeck),
                    BottleneckArgs(256, 4, 6, GEBottleNeck),
                    BottleneckArgs(512, 4, 3, GEBottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, GEBottleNeck),
                    BottleneckArgs(128, 4, 4, GEBottleNeck),
                    BottleneckArgs(256, 4, 23, GEBottleNeck),
                    BottleneckArgs(512, 4, 3, GEBottleNeck),
                ),
            }[self.key]
        )

    def build_blocks(self, **kwargs):
        in_c = self.config[0].output_dim
        # feature map size after the stem, stride 4
        size = ceil(ceil(self.image_size / 2) / 2)

        self.blocks = nn.Sequential()
        for stage_idx, stage_args in enumerate(self.config[1:]):
            out_c = stage_args.output_dim

            stage = nn.Sequential()
            for block_idx in range(stage_args.num_block):
                stride = 2 if block_idx == 0 and stage_idx > 0 else 1
                size = ceil(size / stride)

                block = (
                    GEBottleNeck(
                        in_c,
                        stage_args.hidden_dim,
                        stride=stride,
                        expansion_factor=stage_args.expansion_factor,
                        extent_ratio=self.extent_ratio,
                        parametrized_gather=self.parametrized_gather,
                        parametrized_excite=self.parametrized_excite,
                        feature_map_size=(size, size),
                        pre_activation=False,
                    )
                    if stage_args.layer_cls is GEBottleNeck
                    else stage_args.layer_cls(
                        in_c,
                        stage_args.hidden_dim,
                        stride=stride,
                        expansion_factor=stage_args.expansion_factor,
                        preactivation=False,
                    )
                )
                stage.append(
                    ResBlock(
                        in_c,
                        out_c,
                        stride=stride,
                        block=block,
                        activation=nn.ReLU(True),
                    )
                )

                in_c = out_c

            self.blocks.append(stage)
