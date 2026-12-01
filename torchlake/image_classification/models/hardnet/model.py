from typing import Literal, NamedTuple

from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models.model_base import ModelBase

from torchlake.common.models import ConvBNReLU

from .network import (
    DenseHarDBlock,
    HarDBlock,
    InvertedTransition,
    get_harmonic_links,
)


class StemArgs(NamedTuple):
    hidden_dim: int
    output_dim: int
    # 1x1 second conv and depthwise conv downsampling
    depthwise: bool


class StageArgs(NamedTuple):
    growth_rate: int
    growth_multiplier: float
    num_layer: int
    output_dim: int
    downsample: bool
    depthwise: bool
    # dropout before transition
    dropout_prob: float = 0


# offical repo uses ReLU6, paper uses ReLU
# https://github.com/PingoLH/Pytorch-HarDNet/blob/de9662f30ffa7474c8a24b4bceb38b49be0903a0/hardnet.py#L46
class HarDNet(ModelBase):

    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        dropout_prob: float | None = None,
        key: Literal["39ds", "68", "68ds", "85"] = "68",
        config: tuple[StemArgs | StageArgs] | None = None,
    ):
        """Harmonic densely connected network [1909.00948]

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            dropout_prob (float | None, optional): dropout probability of fully connected layers, official value of the variant if None, i.e. 0.05 for 39ds and 68ds, 0.1 for 68, 0.2 for 85. Defaults to None.
            key (Literal["39ds", "68", "68ds", "85"], optional): model variant, ds means depthwise separable. Defaults to "68".
            config (tuple[StemArgs | StageArgs] | None, optional): config, first one is the stem. Defaults to None.
        """
        if dropout_prob is None:
            dropout_prob = {"39ds": 0.05, "68": 0.1, "68ds": 0.05, "85": 0.2}[key]

        self.dropout_prob = dropout_prob
        self.key = key
        self._config = config
        super().__init__(input_channel, output_size)

    @property
    def feature_dim(self) -> int:
        return self.config[-1].output_dim

    @property
    def config(self) -> tuple[StemArgs | StageArgs]:
        # official specs: PingoLH/Pytorch-HarDNet hardnet.py
        return (
            self._config
            or {
                "39ds": (
                    StemArgs(24, 48, True),
                    StageArgs(16, 1.6, 4, 96, True, True),
                    StageArgs(20, 1.6, 16, 320, True, True),
                    StageArgs(64, 1.6, 8, 640, True, True),
                    StageArgs(160, 1.6, 4, 1024, False, True),
                ),
                "68": (
                    StemArgs(32, 64, False),
                    StageArgs(14, 1.7, 8, 128, True, False),
                    StageArgs(16, 1.7, 16, 256, False, False),
                    StageArgs(20, 1.7, 16, 320, True, False),
                    StageArgs(40, 1.7, 16, 640, True, False),
                    StageArgs(160, 1.7, 4, 1024, False, False),
                ),
                "68ds": (
                    StemArgs(32, 64, True),
                    StageArgs(14, 1.7, 8, 128, True, True),
                    StageArgs(16, 1.7, 16, 256, False, True),
                    StageArgs(20, 1.7, 16, 320, True, True),
                    StageArgs(40, 1.7, 16, 640, True, True),
                    StageArgs(160, 1.7, 4, 1024, False, True),
                ),
                # repo only, not paper
                # https://github.com/PingoLH/Pytorch-HarDNet/blob/de9662f30ffa7474c8a24b4bceb38b49be0903a0/hardnet.py#L137-L144
                "85": (
                    StemArgs(48, 96, False),
                    StageArgs(24, 1.7, 8, 192, True, False),
                    StageArgs(24, 1.7, 16, 256, False, False),
                    StageArgs(28, 1.7, 16, 320, True, False),
                    StageArgs(36, 1.7, 16, 480, False, False),
                    StageArgs(48, 1.7, 16, 720, True, False),
                    StageArgs(256, 1.7, 4, 1280, False, False, 0.1),
                ),
            }[self.key]
        )

    def build_foot(self, input_channel: int, **kwargs):
        stem: StemArgs = self.config[0]
        self.foot = nn.Sequential(
            Conv2dNormActivation(
                input_channel,
                stem.hidden_dim,
                3,
                stride=2,
                activation_layer=nn.ReLU6,
            ),
            Conv2dNormActivation(
                stem.hidden_dim,
                stem.output_dim,
                1 if stem.depthwise else 3,
                activation_layer=nn.ReLU6,
            ),
            (
                Conv2dNormActivation(
                    stem.output_dim,
                    stem.output_dim,
                    3,
                    stride=2,
                    groups=stem.output_dim,
                    activation_layer=None,
                )
                if stem.depthwise
                else nn.MaxPool2d(3, 2, 1)
            ),
        )

    def build_blocks(self, **kwargs):
        in_c = self.config[0].output_dim

        self.blocks = nn.Sequential()
        for stage_cfg in self.config[1:]:
            block = HarDBlock(
                in_c,
                stage_cfg.growth_rate,
                stage_cfg.growth_multiplier,
                stage_cfg.num_layer,
                depthwise=stage_cfg.depthwise,
            )
            self.blocks.append(block)

            if stage_cfg.dropout_prob > 0:
                self.blocks.append(nn.Dropout(stage_cfg.dropout_prob))

            # transition
            self.blocks.append(
                Conv2dNormActivation(
                    block.output_channel,
                    stage_cfg.output_dim,
                    1,
                    activation_layer=nn.ReLU6,
                )
            )

            if stage_cfg.downsample:
                self.blocks.append(
                    Conv2dNormActivation(
                        stage_cfg.output_dim,
                        stage_cfg.output_dim,
                        3,
                        stride=2,
                        groups=stage_cfg.output_dim,
                        activation_layer=None,
                    )
                    if stage_cfg.depthwise
                    else nn.MaxPool2d(2, 2)
                )

            in_c = stage_cfg.output_dim

    def build_head(self, output_size: int, **kwargs):
        super().build_head(output_size, **kwargs)
        self.head.insert(1, nn.Dropout(self.dropout_prob))


class DenseStageArgs(NamedTuple):
    growth_rate: int
    growth_multiplier: float
    num_layer: int
    num_block: int


class DenseHarDNet(ModelBase):

    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        transition_reduction: float = 0.85,
        key: Literal["96s", "96l", "117s", "117l", "138s", "138l"] = "96s",
        config: tuple[DenseStageArgs] | None = None,
    ):
        """Harmonic densely connected network with DenseNet design [1909.00948]
        global dense connections, BN-ReLU-Conv, bottleneck layers and inverted transitions.
        no official code, specs from paper table 1.

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            reduction_ratio (float, optional): channel reduction rate of transitions. Defaults to 0.85.
            key (Literal["96s", "96l", "117s", "117l", "138s", "138l"], optional): model variant, s and l mean small and large. Defaults to "96s".
            config (tuple[DenseStageArgs] | None, optional): stage config, a stage per stride from 4 to 32. Defaults to None.
        """
        self.reduction_ratio = transition_reduction
        self.key = key
        self._config = config
        super().__init__(input_channel, output_size)

    @property
    def feature_dim(self) -> int:
        # stem width, each block adds its odd layers and last layer, each transition reduces
        channel = 64
        for stage_idx, stage_cfg in enumerate(self.config):
            _, layer_channels = get_harmonic_links(
                stage_cfg.growth_rate,
                stage_cfg.growth_multiplier,
                stage_cfg.num_layer,
            )
            growth = sum(
                c
                for k, c in enumerate(layer_channels, 1)
                if k % 2 or k == stage_cfg.num_layer
            )
            for block_idx in range(stage_cfg.num_block):
                channel += growth
                if (
                    stage_idx != len(self.config) - 1
                    or block_idx != stage_cfg.num_block - 1
                ):
                    channel = int(channel * self.reduction_ratio)

        return channel

    @property
    def config(self) -> tuple[DenseStageArgs]:
        # paper table 1
        return (
            self._config
            or {
                "96s": (
                    DenseStageArgs(20, 1.6, 8, 1),
                    DenseStageArgs(20, 1.6, 16, 1),
                    DenseStageArgs(20, 1.6, 16, 2),
                    DenseStageArgs(20, 1.6, 16, 1),
                ),
                "96l": (
                    DenseStageArgs(26, 1.6, 8, 1),
                    DenseStageArgs(26, 1.6, 16, 1),
                    DenseStageArgs(26, 1.6, 16, 2),
                    DenseStageArgs(26, 1.6, 16, 1),
                ),
                "117s": (
                    DenseStageArgs(26, 1.6, 8, 1),
                    DenseStageArgs(26, 1.6, 16, 1),
                    DenseStageArgs(26, 1.6, 16, 3),
                    DenseStageArgs(26, 1.6, 16, 1),
                ),
                "117l": (
                    DenseStageArgs(30, 1.6, 8, 1),
                    DenseStageArgs(30, 1.6, 16, 1),
                    DenseStageArgs(30, 1.6, 16, 3),
                    DenseStageArgs(30, 1.6, 16, 1),
                ),
                "138s": (
                    DenseStageArgs(30, 1.6, 8, 1),
                    DenseStageArgs(30, 1.6, 16, 1),
                    DenseStageArgs(30, 1.6, 16, 3),
                    DenseStageArgs(30, 1.6, 16, 2),
                ),
                "138l": (
                    DenseStageArgs(32, 1.65, 8, 1),
                    DenseStageArgs(32, 1.65, 16, 1),
                    DenseStageArgs(32, 1.65, 16, 3),
                    DenseStageArgs(32, 1.65, 16, 2),
                ),
            }[self.key]
        )

    def build_foot(self, input_channel: int, **kwargs):
        self.foot = nn.Sequential(
            Conv2dNormActivation(input_channel, 64, 7, stride=2),
            nn.MaxPool2d(3, 2, 1),
        )

    def build_blocks(self, **kwargs):
        in_c = 64

        self.blocks = nn.Sequential()
        for stage_idx, stage_cfg in enumerate(self.config):
            for block_idx in range(stage_cfg.num_block):
                block = DenseHarDBlock(
                    in_c,
                    stage_cfg.growth_rate,
                    stage_cfg.growth_multiplier,
                    stage_cfg.num_layer,
                )
                self.blocks.append(block)
                in_c = block.output_channel

                if (
                    stage_idx != len(self.config) - 1
                    or block_idx != stage_cfg.num_block - 1
                ):
                    out_c = int(in_c * self.reduction_ratio)
                    # paper doesn't say which transition is used, only the inverted one matches params and MACs of table 4
                    self.blocks.append(
                        InvertedTransition(in_c, out_c)
                        if block_idx == stage_cfg.num_block - 1
                        else ConvBNReLU(in_c, out_c, 1, conv_last=True)
                    )
                    in_c = out_c

    def build_neck(self, **kwargs):
        # pre-activation
        self.neck = nn.Sequential(
            nn.BatchNorm2d(self.feature_dim),
            nn.ReLU(True),
        )
