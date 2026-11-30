from typing import NamedTuple

from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models.model_base import ModelBase
from torchlake.common.utils.numerical import make_divisible

from .network import SandglassBlock


class StageArgs(NamedTuple):
    output_dim: int
    num_block: int
    stride: int
    reduction_ratio: int
    # depthwise convs of the first block in the stage, other blocks have both
    head_depthwise: bool
    tail_depthwise: bool


class MobileNeXt(ModelBase):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        width_multiplier: float = 1,
        identity_multiplier: float = 1,
        dropout_prob: float = 0.2,
        config: tuple[StageArgs] | None = None,
    ):
        """MobileNeXt [2007.02269]

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            width_multiplier (float, optional): width multiplier. Defaults to 1.
            identity_multiplier (float, optional): portion of channels added by the shortcut, alpha in paper. Defaults to 1.
            dropout_prob (float, optional): dropout probability before classifier. Defaults to 0.2.
            config (tuple[StageArgs] | None, optional): stage config. Defaults to None.
        """
        self.width_multiplier = width_multiplier
        self.identity_multiplier = identity_multiplier
        self.dropout_prob = dropout_prob
        self._config = config
        super().__init__(input_channel, output_size)

    @property
    def feature_dim(self) -> int:
        # official: the last 1280 is not scaled down
        return max(
            make_divisible(
                self.config[-1].output_dim * self.width_multiplier,
                8,
                round_limit=0.9,
            ),
            self.config[-1].output_dim,
        )

    @property
    def config(self) -> tuple[StageArgs]:
        # official specs: zhoudaquan/rethinking_bottleneck_design mobilenext/codebase/models/mnext.py
        # official drops depthwise convs of the first block when channel changes, unless the stage has one stride-1 block
        return self._config or (
            StageArgs(96, 1, 2, 2, True, True),
            StageArgs(144, 1, 1, 6, True, True),
            # paper: StageArgs(192, 3, 2, 6, True, True),
            StageArgs(192, 3, 2, 6, False, True),
            # paper: StageArgs(288, 3, 2, 6, True, True),
            StageArgs(288, 3, 2, 6, False, True),
            # paper: StageArgs(384, 4, 1, 6, True, True),
            StageArgs(384, 4, 1, 6, False, False),
            # paper: StageArgs(576, 4, 2, 6, True, True),
            StageArgs(576, 4, 2, 6, False, True),
            # paper: StageArgs(960, 2, 1, 6, True, True),
            StageArgs(960, 3, 1, 6, False, False),
            StageArgs(1280, 1, 1, 6, True, True),
        )

    def build_foot(self, input_channel: int, **kwargs):
        self.foot = Conv2dNormActivation(
            input_channel,
            make_divisible(32 * self.width_multiplier, 8, round_limit=0.9),
            3,
            stride=2,
            activation_layer=nn.ReLU6,
        )

    def build_blocks(self, **kwargs):
        in_c = make_divisible(32 * self.width_multiplier, 8, round_limit=0.9)

        self.blocks = nn.Sequential()
        for stage_idx, stage_cfg in enumerate(self.config):
            out_c = (
                self.feature_dim
                if stage_idx == len(self.config) - 1
                else make_divisible(
                    stage_cfg.output_dim * self.width_multiplier,
                    8,
                    round_limit=0.9,
                )
            )
            for block_idx in range(stage_cfg.num_block):
                self.blocks.append(
                    SandglassBlock(
                        in_c,
                        out_c,
                        stride=stage_cfg.stride if block_idx == 0 else 1,
                        reduction_ratio=stage_cfg.reduction_ratio,
                        identity_multiplier=self.identity_multiplier,
                        head_depthwise=stage_cfg.head_depthwise or block_idx != 0,
                        tail_depthwise=stage_cfg.tail_depthwise or block_idx != 0,
                    )
                )
                in_c = out_c

    def build_head(self, output_size: int, **kwargs):
        super().build_head(output_size, **kwargs)
        self.head.insert(1, nn.Dropout(self.dropout_prob))
