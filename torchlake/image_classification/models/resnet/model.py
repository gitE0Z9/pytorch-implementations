from typing import Literal, NamedTuple

from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models import ResBlock
from torchlake.common.models.model_base import ModelBase

from .network import BasicBlock, BottleNeck, BottleNeckB, ResBlockD


class StemArgs(NamedTuple):
    output_dim: int


class BasicBlockArgs(NamedTuple):
    output_dim: int
    num_block: int
    layer_cls: nn.Module


class BottleneckArgs(NamedTuple):
    hidden_dim: int
    expansion_factor: int
    num_block: int
    layer_cls: nn.Module

    @property
    def output_dim(self) -> int:
        return self.hidden_dim * self.expansion_factor


class ResNet(ModelBase):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        pre_activation: bool = False,
        key: Literal[18, 34, 50, 101, 152] = 50,
        config: tuple[BasicBlockArgs | BottleneckArgs] | None = None,
    ):
        """ResNet

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output channel size. Defaults to 1.
            pre_activation (bool, Defaults False): put activation before convolution layer in paper[1603.05027v3]
            key (Literal[18, 34, 50, 101, 152], optional): key of configs. Defaults to 50.
            config (tuple[BasicBlockArgs | BottleneckArgs], optional): stage conifg. Defaults to None.
        """
        self.pre_activation = pre_activation
        self.key = key
        self._config = config
        super().__init__(input_channel, output_size)

    @property
    def feature_dim(self):
        return self.config[-1].output_dim

    @property
    def config(self) -> tuple[BasicBlockArgs | BottleneckArgs]:
        """parameter of layers

        Returns:
            tuple[BasicBlockArgs | BottleneckArgs]: parameters of layers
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
                    BottleneckArgs(64, 4, 3, BottleNeck),
                    BottleneckArgs(128, 4, 4, BottleNeck),
                    BottleneckArgs(256, 4, 6, BottleNeck),
                    BottleneckArgs(512, 4, 3, BottleNeck),
                ),
                101: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, BottleNeck),
                    BottleneckArgs(128, 4, 4, BottleNeck),
                    BottleneckArgs(256, 4, 23, BottleNeck),  # more block
                    BottleneckArgs(512, 4, 3, BottleNeck),
                ),
                152: (
                    StemArgs(64),
                    BottleneckArgs(64, 4, 3, BottleNeck),
                    BottleneckArgs(128, 4, 8, BottleNeck),  # more block
                    BottleneckArgs(256, 4, 36, BottleNeck),  # more block
                    BottleneckArgs(512, 4, 3, BottleNeck),
                ),
            }[self.key]
        )

    def build_foot(self, input_channel: int):
        self.foot = nn.Sequential(
            Conv2dNormActivation(input_channel, self.config[0].output_dim, 7, stride=2),
            nn.MaxPool2d(3, stride=2, padding=1),
        )

    def build_blocks(self):
        in_c = self.config[0].output_dim

        self.blocks = nn.Sequential()
        for stage_idx, stage_args in enumerate(self.config[1:]):
            stage = nn.Sequential()

            is_basic_block_stage = isinstance(stage_args, BasicBlockArgs)

            for block_idx in range(stage_args.num_block):
                stride = 2 if block_idx == 0 and stage_idx > 0 else 1

                if is_basic_block_stage:
                    layer = stage_args.layer_cls(
                        in_c,
                        stage_args.output_dim,
                        stride=stride,
                        pre_activation=self.pre_activation,
                    )
                else:
                    layer = stage_args.layer_cls(
                        in_c,
                        stage_args.hidden_dim,
                        stride=stride,
                        expansion_factor=stage_args.expansion_factor,
                        pre_activation=self.pre_activation,
                    )
                stage.append(
                    ResBlock(
                        in_c,
                        stage_args.output_dim,
                        stride=stride,
                        block=layer,
                        activation=None if self.pre_activation else nn.ReLU(True),
                    )
                )

                in_c = stage_args.output_dim

            self.blocks.append(stage)

    def build_neck(self, **kwargs):
        self.neck = None

        if self.pre_activation:
            self.neck = nn.Sequential(
                nn.BatchNorm2d(self.feature_dim),
                nn.ReLU(True),
            )


class ResNetB(ResNet):
    @property
    def config(self) -> tuple[StemArgs | BottleneckArgs]:
        """parameter of layers

        Returns:
            tuple[StemArgs | BottleneckArgs]: parameters of layers
        """
        return {
            50: (
                StemArgs(64),
                BottleneckArgs(64, 4, 3, BottleNeckB),
                BottleneckArgs(128, 4, 4, BottleNeckB),
                BottleneckArgs(256, 4, 6, BottleNeckB),
                BottleneckArgs(512, 4, 3, BottleNeckB),
            ),
            101: (
                StemArgs(64),
                BottleneckArgs(64, 4, 3, BottleNeckB),
                BottleneckArgs(128, 4, 4, BottleNeckB),
                BottleneckArgs(256, 4, 23, BottleNeckB),  # more block
                BottleneckArgs(512, 4, 3, BottleNeckB),
            ),
            152: (
                StemArgs(64),
                BottleneckArgs(64, 4, 3, BottleNeckB),
                BottleneckArgs(128, 4, 8, BottleNeckB),  # more block
                BottleneckArgs(256, 4, 36, BottleNeckB),  # more block
                BottleneckArgs(512, 4, 3, BottleNeckB),
            ),
        }[self.key]


class ResNetC(ResNet):
    def build_foot(self, input_channel: int):
        h = self.config[0].output_dim
        # turn 7x7 to three 3x3 stacked
        self.foot = nn.Sequential(
            Conv2dNormActivation(input_channel, h, 3, stride=2),
            Conv2dNormActivation(h, h, 3),
            Conv2dNormActivation(h, h, 3),
            nn.MaxPool2d(3, stride=2, padding=1),
        )


class ResNetD(ResNet):
    @property
    def config(self) -> tuple[BottleneckArgs | StemArgs]:
        """parameter of layers

        Returns:
            tuple[BottleneckArgs | StemArgs]: parameters of layers
        """
        return {
            50: (
                StemArgs(64),
                BottleneckArgs(64, 4, 3, BottleNeckB),
                BottleneckArgs(128, 4, 4, BottleNeckB),
                BottleneckArgs(256, 4, 6, BottleNeckB),
                BottleneckArgs(512, 4, 3, BottleNeckB),
            ),
            101: (
                StemArgs(64),
                BottleneckArgs(64, 4, 3, BottleNeckB),
                BottleneckArgs(128, 4, 4, BottleNeckB),
                BottleneckArgs(256, 4, 23, BottleNeckB),  # more block
                BottleneckArgs(512, 4, 3, BottleNeckB),
            ),
            152: (
                StemArgs(64),
                BottleneckArgs(64, 4, 3, BottleNeckB),
                BottleneckArgs(128, 4, 8, BottleNeckB),  # more block
                BottleneckArgs(256, 4, 36, BottleNeckB),  # more block
                BottleneckArgs(512, 4, 3, BottleNeckB),
            ),
        }[self.key]

    def build_blocks(self):
        in_c = self.config[0].output_dim

        self.blocks = nn.Sequential()
        for stage_idx, stage_args in enumerate(self.config[1:]):
            stage = nn.Sequential()
            for block_idx in range(stage_args.num_block):
                stride = 2 if block_idx == 0 and stage_idx > 0 else 1

                stage.append(
                    ResBlockD(
                        in_c,
                        stage_args.output_dim,
                        stride=stride,
                        block=stage_args.layer_cls(
                            in_c,
                            stage_args.hidden_dim,
                            stride=stride,
                            expansion_factor=stage_args.expansion_factor,
                            pre_activation=self.pre_activation,
                        ),
                        activation=None if self.pre_activation else nn.ReLU(True),
                    )
                )

                in_c = stage_args.output_dim

            self.blocks.append(stage)
