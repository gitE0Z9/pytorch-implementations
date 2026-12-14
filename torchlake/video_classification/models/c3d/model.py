from typing import NamedTuple

from torch import nn
from torchvision.ops import Conv3dNormActivation

from torchlake.common.models.flatten import FlattenFeature
from torchlake.common.models.model_base import ModelBase


class StageArgs(NamedTuple):
    input_channel: int
    output_channel: int
    kernel: int
    num_blocks: int


class C3D(ModelBase):

    def __init__(
        self,
        input_channel: int,
        output_size: int,
    ):
        super().__init__(input_channel, output_size)

    @property
    def feature_dim(self) -> int:
        return 512

    @property
    def config(self) -> tuple[StageArgs]:
        return (
            StageArgs(64, 128, 3, 1),
            StageArgs(128, 256, 3, 2),
            StageArgs(256, 512, 3, 2),
            StageArgs(512, 512, 3, 2),
        )

    def build_foot(self, input_channel, **kwargs):
        self.foot = nn.Sequential(
            Conv3dNormActivation(input_channel, self.config[0].input_channel, 3),
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
        )

    def build_blocks(self, **kwargs):
        blocks = []
        for cfg in self.config:
            for block_idx in range(cfg.num_blocks):
                blocks.append(
                    Conv3dNormActivation(
                        cfg.input_channel if block_idx == 0 else cfg.output_channel,
                        cfg.output_channel,
                        cfg.kernel,
                    )
                )

            blocks.append(nn.MaxPool3d(2, 2))

        self.blocks = nn.Sequential(*blocks)

    def build_head(self, output_size: int, **kwargs):
        self.head = nn.Sequential(
            FlattenFeature(dimension="3d"),
            nn.Linear(self.feature_dim, 4096),
            nn.Linear(4096, output_size),
        )
