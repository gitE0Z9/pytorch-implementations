from typing import Literal

from torch import nn

from torchlake.common.models import ResBlock

from ..resnet.model import BasicBlockArgs, BottleneckArgs, ResNet, StemArgs
from ..resnet.network import BottleNeck
from .network import DropoutBasicBlock


class WideResNet(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        deepening_factor: int = 1,
        widening_factor: int = 1,
        dropout_prob: float = 0,
        pre_activation: bool = True,
        key: Literal["wrn", 50, 101, 152] = "wrn",
        config: tuple[StemArgs | BasicBlockArgs | BottleneckArgs] | None = None,
    ):
        """Wide ResNet in paper [1605.07146v4]

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output channel size. Defaults to 1.
            pre_activation (bool, optional): put activation before convolution layer in paper[1603.05027v3]. Defaults to True.
            deepening_factor (int, optional): depth muliplier l in paper [1605.07146v4], number of layer = 6 * k + 4. Defaults to 1.
            widening_factor (int, optional): width muliplier k in paper [1605.07146v4]. Defaults to 1.
            dropout_prob (float, optional): dropout probability of convolution block. Defaults to 0.
            key (Literal["wrn", 50, 101, 152], optional): key of configs. Defaults to "wrn".
            config (tuple[StemArgs | BasicBlockArgs | BottleneckArgs], optional): stage conifg. Defaults to None.
        """
        self.dropout_prob = dropout_prob
        self.deepening_factor = deepening_factor
        self.widening_factor = widening_factor
        super().__init__(
            input_channel,
            output_size,
            pre_activation=pre_activation,
            key=key,
            config=config,
        )

    @property
    def feature_dim(self):
        return int(self.config[-1].output_dim * self.widening_factor)

    @property
    def config(self) -> tuple[BasicBlockArgs | BottleneckArgs | StemArgs]:
        """parameter of layers

        Returns:
            tuple[BasicBlockArgs | BottleneckArgs | StemArgs]: parameters of layers
        """
        return (
            self._config
            or {
                "wrn": (
                    StemArgs(16),
                    BasicBlockArgs(16, 1, DropoutBasicBlock),
                    BasicBlockArgs(32, 1, DropoutBasicBlock),
                    BasicBlockArgs(64, 1, DropoutBasicBlock),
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
            DropoutBasicBlock(
                input_channel,
                self.config[0].output_dim,
                pre_activation=self.pre_activation,
            ),
        )

    def build_blocks(self):
        in_c = self.config[0].output_dim

        self.blocks = nn.Sequential()
        for stage_idx, stage_args in enumerate(self.config[1:]):
            stage = nn.Sequential()

            is_basic_block_stage = isinstance(stage_args, BasicBlockArgs)

            for block_idx in range(stage_args.num_block * self.deepening_factor):
                stride = 2 if block_idx == 0 and stage_idx > 0 else 1

                if is_basic_block_stage:
                    layer = stage_args.layer_cls(
                        in_c,
                        int(stage_args.output_dim * self.widening_factor),
                        stride=stride,
                        pre_activation=self.pre_activation,
                        dropout_prob=self.dropout_prob,
                    )
                else:
                    layer = stage_args.layer_cls(
                        in_c,
                        int(stage_args.hidden_dim * self.widening_factor),
                        stride=stride,
                        expansion_factor=stage_args.expansion_factor,
                        pre_activation=self.pre_activation,
                    )

                stage.append(
                    ResBlock(
                        in_c,
                        int(stage_args.output_dim * self.widening_factor),
                        block=layer,
                        stride=stride,
                        activation=None if self.pre_activation else nn.ReLU(True),
                    )
                )

                in_c = int(stage_args.output_dim * self.widening_factor)

            self.blocks.append(stage)
