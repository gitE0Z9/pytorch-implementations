from typing import Literal, NamedTuple

from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models import ResBlock
from torchlake.common.models.model_base import ModelBase
from ..resnet.model import StemArgs

from .network import DilatedBottleNeck, DilatedConvBlock


class ConvArgs(NamedTuple):
    output_dim: int
    num_block: int
    stride: int
    dilation: int


class BasicBlockArgs(NamedTuple):
    output_dim: int
    num_block: int
    stride: int
    dilation: int
    residual: bool = True


class BottleneckArgs(NamedTuple):
    hidden_dim: int
    expansion_factor: int
    num_block: int
    stride: int
    dilation: int

    @property
    def output_dim(self) -> int:
        return self.hidden_dim * self.expansion_factor


class DilatedResNet(ModelBase):

    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal[
            "c26",
            "c42",
            "c58",
            "d22",
            "d24",
            "d38",
            "d40",
            "d54",
            "d56",
            "d105",
            "d107",
        ] = "d22",
        config: tuple[ConvArgs] | None = None,
    ):
        """Dilated residual network [1705.09914]
        output stride is 8, stages after the third downsampling are dilated instead.

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            key (Literal["c26","c42","c58","d22","d24","d38","d40","d54","d56","d105","d107"], optional): model variant, C has residual blocks in early stages and degridding layers, D replaces them with plain convs. Defaults to "d22".
            config (tuple[StageArgs] | None, optional): stage config. Defaults to None.
        """
        self.key = key
        self._config = config
        super().__init__(input_channel, output_size)

    @property
    def feature_dim(self) -> int:
        return self.config[-1].output_dim

    @property
    def config(self) -> tuple[ConvArgs | BasicBlockArgs | BottleneckArgs | StemArgs]:
        # first two stages(stage 1, 2) and the last two degridding stages(stage 7, 8)
        # official repo: DRN-C uses basic blocks (non-residual for degridding), DRN-D uses plain convs
        # https://github.com/fyu/drn/blob/d75db2ee7070426db7a9264ee61cf489f8cf178c/drn.py#L131-L163
        return (
            self._config
            or {
                "c26": (
                    StemArgs(16),
                    BasicBlockArgs(16, 1, 1, 1),
                    BasicBlockArgs(32, 1, 2, 1),
                    BasicBlockArgs(64, 2, 2, 1),
                    BasicBlockArgs(128, 2, 2, 1),
                    BasicBlockArgs(256, 2, 1, 2),
                    BasicBlockArgs(512, 2, 1, 4),
                    BasicBlockArgs(512, 1, 1, 2, residual=False),
                    BasicBlockArgs(512, 1, 1, 1, residual=False),
                ),
                "c42": (
                    StemArgs(16),
                    BasicBlockArgs(16, 1, 1, 1),
                    BasicBlockArgs(32, 1, 2, 1),
                    BasicBlockArgs(64, 3, 2, 1),
                    BasicBlockArgs(128, 4, 2, 1),
                    BasicBlockArgs(256, 6, 1, 2),
                    BasicBlockArgs(512, 3, 1, 4),
                    BasicBlockArgs(512, 1, 1, 2, residual=False),
                    BasicBlockArgs(512, 1, 1, 1, residual=False),
                ),
                "c58": (
                    StemArgs(16),
                    BasicBlockArgs(16, 1, 1, 1),
                    BasicBlockArgs(32, 1, 2, 1),
                    BottleneckArgs(64, 4, 3, 2, 1),
                    BottleneckArgs(128, 4, 4, 2, 1),
                    BottleneckArgs(256, 4, 6, 1, 2),
                    BottleneckArgs(512, 4, 3, 1, 4),
                    BasicBlockArgs(512, 1, 1, 2, residual=False),
                    BasicBlockArgs(512, 1, 1, 1, residual=False),
                ),
                "d22": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BasicBlockArgs(64, 2, 2, 1),
                    BasicBlockArgs(128, 2, 2, 1),
                    BasicBlockArgs(256, 2, 1, 2),
                    BasicBlockArgs(512, 2, 1, 4),
                    ConvArgs(512, 1, 1, 2),
                    ConvArgs(512, 1, 1, 1),
                ),
                "d24": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BasicBlockArgs(64, 2, 2, 1),
                    BasicBlockArgs(128, 2, 2, 1),
                    BasicBlockArgs(256, 2, 1, 2),
                    BasicBlockArgs(512, 2, 1, 4),
                    ConvArgs(512, 2, 1, 2),
                    ConvArgs(512, 2, 1, 1),
                ),
                "d38": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BasicBlockArgs(64, 3, 2, 1),
                    BasicBlockArgs(128, 4, 2, 1),
                    BasicBlockArgs(256, 6, 1, 2),
                    BasicBlockArgs(512, 3, 1, 4),
                    ConvArgs(512, 1, 1, 2),
                    ConvArgs(512, 1, 1, 1),
                ),
                "d40": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BasicBlockArgs(64, 3, 2, 1),
                    BasicBlockArgs(128, 4, 2, 1),
                    BasicBlockArgs(256, 6, 1, 2),
                    BasicBlockArgs(512, 3, 1, 4),
                    ConvArgs(512, 2, 1, 2),
                    ConvArgs(512, 2, 1, 1),
                ),
                "d54": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BottleneckArgs(64, 4, 3, 2, 1),
                    BottleneckArgs(128, 4, 4, 2, 1),
                    BottleneckArgs(256, 4, 6, 1, 2),
                    BottleneckArgs(512, 4, 3, 1, 4),
                    ConvArgs(512, 1, 1, 2),
                    ConvArgs(512, 1, 1, 1),
                ),
                "d56": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BottleneckArgs(64, 4, 3, 2, 1),
                    BottleneckArgs(128, 4, 4, 2, 1),
                    BottleneckArgs(256, 4, 6, 1, 2),
                    BottleneckArgs(512, 4, 3, 1, 4),
                    ConvArgs(512, 2, 1, 2),
                    ConvArgs(512, 2, 1, 1),
                ),
                "d105": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BottleneckArgs(64, 4, 3, 2, 1),
                    BottleneckArgs(128, 4, 4, 2, 1),
                    BottleneckArgs(256, 4, 23, 1, 2),
                    BottleneckArgs(512, 4, 3, 1, 4),
                    ConvArgs(512, 1, 1, 2),
                    ConvArgs(512, 1, 1, 1),
                ),
                "d107": (
                    StemArgs(16),
                    ConvArgs(16, 1, 1, 1),
                    ConvArgs(32, 1, 2, 1),
                    BottleneckArgs(64, 4, 3, 2, 1),
                    BottleneckArgs(128, 4, 4, 2, 1),
                    BottleneckArgs(256, 4, 23, 1, 2),
                    BottleneckArgs(512, 4, 3, 1, 4),
                    ConvArgs(512, 2, 1, 2),
                    ConvArgs(512, 2, 1, 1),
                ),
            }[self.key]
        )

    def build_foot(self, input_channel: int, **kwargs):
        self.foot = nn.Sequential(
            Conv2dNormActivation(input_channel, self.config[0].output_dim, 7),
        )

    def build_blocks(self, **kwargs):
        in_c = self.config[0].output_dim

        self.blocks = nn.Sequential()
        for stage_args in self.config[1:]:
            stage = nn.Sequential()

            is_conv_stage = isinstance(stage_args, ConvArgs)
            is_basic_block_stage = isinstance(stage_args, BasicBlockArgs)
            is_bottleneck_stage = isinstance(stage_args, BottleneckArgs)

            for block_idx in range(stage_args.num_block):
                stride = stage_args.stride if block_idx == 0 else 1

                if is_basic_block_stage:
                    block = DilatedConvBlock(
                        in_c,
                        stage_args.output_dim,
                        stride,
                        stage_args.dilation,
                    )
                elif is_bottleneck_stage:
                    block = DilatedBottleNeck(
                        in_c,
                        stage_args.hidden_dim,
                        stride=stride,
                        dilation=stage_args.dilation,
                        expansion_factor=stage_args.expansion_factor,
                    )
                elif is_conv_stage:
                    block = Conv2dNormActivation(
                        in_c,
                        stage_args.output_dim,
                        3,
                        stride=stride,
                        padding=stage_args.dilation,
                        dilation=stage_args.dilation,
                    )
                else:
                    raise TypeError(
                        f"stage args type {type(stage_args)} is not supported."
                    )

                if (is_bottleneck_stage) or (
                    is_basic_block_stage and stage_args.residual
                ):
                    block = ResBlock(
                        in_c,
                        stage_args.output_dim,
                        block=block,
                        stride=stride,
                    )

                stage.append(block)
                in_c = stage_args.output_dim

            self.blocks.append(stage)
