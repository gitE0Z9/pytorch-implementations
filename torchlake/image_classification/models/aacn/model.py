from math import ceil
from typing import Literal

from torch import nn
from torchlake.common.models import ResBlock

from ..resnet.model import BottleneckArgs, ResNet
from ..resnet.network import BottleNeck
from .network import AABottleNeck


class AAResNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        image_size: int = 224,
        key: Literal[50, 101, 152] = 50,
        key_ratio: float = 0.2,
        value_ratio: float = 0.1,
        num_head: int = 8,
        downsample: bool = True,
        config: tuple[BottleneckArgs] | None = None,
    ):
        """Attention augmented ResNet [1904.09925], 3x3 convs of every block in the last 3 stages are augmented

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            image_size (int, optional): input image size, relative position embeddings are sized by the feature map, so the model only accepts this size. Defaults to 224.
            key (Literal[50, 101, 152], optional): model variant. Defaults to 50.
            key_ratio (float, optional): kappa, ratio of key depth to output filters. Defaults to 0.2.
            value_ratio (float, optional): upsilon, ratio of attentional channels to output filters. Defaults to 0.1.
            num_head (int, optional): number of heads. Defaults to 8.
            downsample (bool, optional): run attention at half resolution in the first augmented stage. Defaults to True.
            config (tuple[BottleneckArgs] | None, optional): stage config, layer_cls of each stage can be AABottleNeck or BottleNeck. Defaults to None.
        """
        self.image_size = image_size
        self.key_ratio = key_ratio
        self.value_ratio = value_ratio
        self.num_head = num_head
        self.downsample = downsample
        super().__init__(input_channel, output_size, False, key, config)

    @property
    def config(self) -> tuple[BottleneckArgs]:
        # paper: kappa = 2 upsilon = 0.2 and 8 heads for resnet-50/101/152, stage c3, c4, c5 is augmented
        return (
            self._config
            or {
                50: (
                    BottleneckArgs(64, 64, 4, 3, BottleNeck),
                    BottleneckArgs(256, 128, 4, 4, AABottleNeck),
                    BottleneckArgs(512, 256, 4, 6, AABottleNeck),
                    BottleneckArgs(1024, 512, 4, 3, AABottleNeck),
                ),
                101: (
                    BottleneckArgs(64, 64, 4, 3, BottleNeck),
                    BottleneckArgs(256, 128, 4, 4, AABottleNeck),
                    BottleneckArgs(512, 256, 4, 23, AABottleNeck),
                    BottleneckArgs(1024, 512, 4, 3, AABottleNeck),
                ),
                152: (
                    BottleneckArgs(64, 64, 4, 3, BottleNeck),
                    BottleneckArgs(256, 128, 4, 8, AABottleNeck),
                    BottleneckArgs(512, 256, 4, 36, AABottleNeck),
                    BottleneckArgs(1024, 512, 4, 3, AABottleNeck),
                ),
            }[self.key]
        )

    def build_blocks(self, **kwargs):
        # feature map size after the stem, stride 4
        size = ceil(ceil(self.image_size / 2) / 2)

        # paper: downsample only in the first augmented stage
        downsample_stage_idx = next(
            (
                stage_idx
                for stage_idx, args in enumerate(self.config)
                if args.layer_cls is AABottleNeck
            ),
            None,
        )

        self.blocks = nn.Sequential()
        for stage_idx, (
            in_c,
            hidden_dim,
            expansion_factor,
            num_block,
            layer_cls,
        ) in enumerate(self.config):
            out_c = hidden_dim * expansion_factor

            stage = nn.Sequential()
            for block_idx in range(num_block):
                stride = 2 if block_idx == 0 and stage_idx > 0 else 1
                size = ceil(size / stride)

                layer = (
                    AABottleNeck(
                        in_c,
                        hidden_dim,
                        (size, size),
                        stride=stride,
                        expansion_factor=expansion_factor,
                        key_ratio=self.key_ratio,
                        value_ratio=self.value_ratio,
                        num_head=self.num_head,
                        downsample=self.downsample
                        and stage_idx == downsample_stage_idx,
                    )
                    if layer_cls is AABottleNeck
                    else layer_cls(
                        in_c,
                        hidden_dim,
                        stride=stride,
                        expansion_factor=expansion_factor,
                    )
                )
                stage.append(
                    ResBlock(
                        in_c,
                        out_c,
                        stride=stride,
                        block=layer,
                        activation=nn.ReLU(True),
                    )
                )

                in_c = out_c

            self.blocks.append(stage)
