from typing import Literal, NamedTuple

from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models.model_base import ModelBase

from .network import HarDBlock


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
