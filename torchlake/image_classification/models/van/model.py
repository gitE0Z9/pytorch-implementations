from typing import Literal, NamedTuple

import torch
from torch import nn
from torchvision.models.convnext import LayerNorm2d

from torchlake.common.models.model_base import ModelBase

from .network import VANBlock


class StageArgs(NamedTuple):
    output_dim: int
    num_block: int
    expansion_factor: float


class VAN(ModelBase):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal["b0", "b1", "b2", "b3", "b4", "b5", "b6"] = "b0",
        drop_path: float = 0,
        config: tuple[StageArgs] | None = None,
    ):
        """Visual attention network [2202.09741]

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            key (Literal["b0", "b1", "b2", "b3", "b4", "b5", "b6"], optional): model variant. Defaults to "b0".
            drop_path (float, optional): max stochastic depth probability, linearly increased over blocks. Defaults to 0.
            config (tuple[StageArgs] | None, optional): stage config. Defaults to None.
        """
        self.key = key
        self.drop_path = drop_path
        self._config = config
        super().__init__(input_channel, output_size)
        self.init_weights()

    def init_weights(self):
        # official repo: conv normal with fan_out divided by groups, linear trunc normal
        # https://github.com/Visual-Attention-Network/VAN-Classification/blob/e19779b53a1b0828b51ecb4412d577541aee83a7/models/van.py#L195-L208
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                fan_out = (
                    m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
                )
                nn.init.normal_(m.weight, std=(2.0 / fan_out) ** 0.5)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                nn.init.zeros_(m.bias)

    @property
    def feature_dim(self) -> int:
        return self.config[-1].output_dim

    @property
    def config(self) -> tuple[StageArgs]:
        # paper table 5
        return (
            self._config
            or {
                "b0": (
                    StageArgs(32, 3, 8),
                    StageArgs(64, 3, 8),
                    StageArgs(160, 5, 4),
                    StageArgs(256, 2, 4),
                ),
                "b1": (
                    StageArgs(64, 2, 8),
                    StageArgs(128, 2, 8),
                    StageArgs(320, 4, 4),
                    StageArgs(512, 2, 4),
                ),
                "b2": (
                    StageArgs(64, 3, 8),
                    StageArgs(128, 3, 8),
                    StageArgs(320, 12, 4),
                    StageArgs(512, 3, 4),
                ),
                "b3": (
                    StageArgs(64, 3, 8),
                    StageArgs(128, 5, 8),
                    StageArgs(320, 27, 4),
                    StageArgs(512, 3, 4),
                ),
                "b4": (
                    StageArgs(64, 3, 8),
                    StageArgs(128, 6, 8),
                    StageArgs(320, 40, 4),
                    StageArgs(512, 3, 4),
                ),
                "b5": (
                    StageArgs(96, 3, 8),
                    StageArgs(192, 3, 8),
                    StageArgs(480, 24, 4),
                    StageArgs(768, 3, 4),
                ),
                "b6": (
                    StageArgs(96, 6, 8),
                    StageArgs(192, 6, 8),
                    StageArgs(384, 90, 4),
                    StageArgs(768, 6, 4),
                ),
            }[self.key]
        )

    def build_foot(self, input_channel: int, **kwargs):
        self.foot = nn.Sequential(
            nn.Conv2d(input_channel, self.config[0].output_dim, 7, stride=4, padding=3),
            nn.BatchNorm2d(self.config[0].output_dim),
        )

    def build_blocks(self, **kwargs):
        num_blocks = [stage_args.num_block for stage_args in self.config]
        drop_paths = torch.linspace(0, self.drop_path, sum(num_blocks)).split(
            num_blocks
        )

        in_c = self.config[0].output_dim
        self.blocks = nn.Sequential()
        for stage_idx, stage_args in enumerate(self.config):
            stage = nn.Sequential()
            if stage_idx > 0:
                stage = stage.extend(
                    (
                        nn.Conv2d(in_c, stage_args.output_dim, 3, stride=2, padding=1),
                        nn.BatchNorm2d(stage_args.output_dim),
                    )
                )

            for drop_path in drop_paths[stage_idx].tolist():
                stage.append(
                    VANBlock(
                        stage_args.output_dim,
                        expansion_factor=stage_args.expansion_factor,
                        drop_path=drop_path,
                    )
                )

            stage.append(LayerNorm2d(stage_args.output_dim, eps=1e-6))

            self.blocks.append(stage)
            in_c = stage_args.output_dim
