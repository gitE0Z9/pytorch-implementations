from typing import Literal


from torchlake.common.models import ResBlock

from ..resnet.model import BottleneckArgs, ResNet
from .network import DoubleAttention2d


class A2Net(ResNet):
    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        key: Literal[50, 101] = 50,
        positions: dict[int, tuple[int]] | None = None,
        reduction_ratio: float = 4,
        config: tuple[BottleneckArgs] | None = None,
    ):
        """A2-Net [1810.11579], resnet with double attention blocks inserted between residual units

        Args:
            input_channel (int, optional): input channel size. Defaults to 3.
            output_size (int, optional): output size. Defaults to 1.
            key (Literal[50, 101], optional): model variant. Defaults to 50.
            positions (dict[int, tuple[int]] | None, optional): key is stage index and value is indices of residual units followed by a double attention block. Defaults to None, i.e. 2 blocks in conv3 and 3 in conv4.
            reduction_ratio (float, optional): reduction ratio. Defaults to 1.
            config (tuple[BottleneckArgs] | None, optional): stage config, format is (input_dim, hidden_dim, expansion, number_block, layer_cls). Defaults to None.
        """
        # paper: 5 blocks at conv3 and conv4 without exact positions, no official code released
        # here the 5-block setting of non-local [1711.07971], after every other unit, 2 in res3 and 3 in res4
        self.positions = positions or {1: (1, 3), 2: (1, 3, 5)}
        self.reduction_ratio = reduction_ratio
        super().__init__(input_channel, output_size, False, key, config)

    def build_blocks(self, **kwargs):
        super().build_blocks(**kwargs)

        for stage_idx, block_indices in self.positions.items():
            stage_cfg = self.config[stage_idx + 1]
            c = stage_cfg.output_dim

            stage = self.blocks[stage_idx]
            # insert from the back so earlier indices stay valid
            for block_idx in sorted(block_indices, reverse=True):
                stage.insert(
                    block_idx + 1,
                    ResBlock(
                        c,
                        c,
                        block=DoubleAttention2d(
                            c,
                            int(c // self.reduction_ratio),
                            int(c // self.reduction_ratio),
                        ),
                        activation=None,
                    ),
                )
