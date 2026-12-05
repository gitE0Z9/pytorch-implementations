from math import ceil
from typing import Literal

from torch import nn

from torchlake.common.models import ResBlock

from ..resnet.model import BottleneckArgs, ResNet, StemArgs
from ..resnet.network import BottleNeck
from .network import BoTBottleNeck


class BoTNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        image_size: int = 224,
        key: Literal[50, "s1-50"] = 50,
        config: tuple[StemArgs | BottleneckArgs] | None = None,
    ):
        """Bottleneck transformer network [2101.11605]

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            image_size (int, optional): input image size, the only size accepted. Defaults to 224.
            key (Literal[50, "s1-50"], optional): model variant, s1 uses stride 1 in the last stage. Defaults to 50.
            config (tuple[StemArgs | BottleneckArgs] | None, optional): stage config, layer_cls of each stage can be BoTBottleNeck or BottleNeck. Defaults to None.
        """
        self.image_size = image_size
        super().__init__(input_channel, output_size, False, key, config)

    @property
    def config(self) -> tuple[StemArgs | BottleneckArgs]:
        return self._config or (
            StemArgs(64),
            BottleneckArgs(64, 4, 3, BottleNeck),
            BottleneckArgs(128, 4, 4, BottleNeck),
            BottleneckArgs(256, 4, 6, BottleNeck),
            BottleneckArgs(512, 4, 3, BoTBottleNeck),
        )

    def build_blocks(self, **kwargs):
        # feature map size after the stem, stride 4
        size = ceil(ceil(self.image_size / 2) / 2)

        self.blocks = nn.Sequential()
        for stage_idx, (
            in_c,
            hidden_dim,
            expansion_factor,
            num_block,
            layer_cls,
        ) in enumerate(self.config):
            out_c = hidden_dim * expansion_factor
            is_last_stage = stage_idx == len(self.config) - 1

            stage = nn.Sequential()
            for block_idx in range(num_block):
                stride = 1
                if block_idx == 0 and stage_idx > 0:
                    # s1 keeps the resolution of the last stage
                    stride = (
                        1
                        if is_last_stage
                        and isinstance(self.key, str)
                        and self.key.startswith("s1-")
                        else 2
                    )

                layer = (
                    BoTBottleNeck(
                        in_c,
                        hidden_dim,
                        (size, size),
                        stride=stride,
                        expansion_factor=expansion_factor,
                    )
                    if layer_cls is BoTBottleNeck
                    else layer_cls(
                        in_c,
                        hidden_dim,
                        stride=stride,
                        expansion_factor=expansion_factor,
                    )
                )
                # official repo: projection shortcut of BoT block has relu, likely copied from the next BNReLU, not followed here
                # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L242-L252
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
                size = ceil(size / stride)

            self.blocks.append(stage)
