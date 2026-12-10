from copy import deepcopy
from typing import Sequence

import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models.model_base import ModelBase

from .network import SpatialTransform2d


class SpatialTransformNetwork(ModelBase):

    def __init__(
        self,
        backbone: nn.Module,
        input_channel: int,
        feature_dim: int,
        hidden_dim: int = 32,
        output_size: int = 1,
        dropout_prob: float = 0.5,
        multi: bool = False,
        num_transformer: int = 1,
    ):
        self.hidden_dim = hidden_dim
        self._feature_dim = feature_dim
        self.dropout_prob = dropout_prob
        self.num_transformer = num_transformer
        super().__init__(
            input_channel,
            output_size,
            blocks_kwargs={
                "backbone": backbone,
                "multi": multi,
            },
        )

    @property
    def feature_dim(self) -> int:
        return self._feature_dim * self.num_transformer

    def build_foot(self, input_channel):
        self.foot = nn.Sequential(
            SpatialTransform2d(
                # 4x
                localization_network=nn.Sequential(
                    Conv2dNormActivation(
                        input_channel,
                        self.hidden_dim,
                        norm_layer=None,
                    ),
                    nn.MaxPool2d(2, 2),
                    Conv2dNormActivation(
                        self.hidden_dim,
                        self.hidden_dim,
                        norm_layer=None,
                    ),
                    nn.MaxPool2d(2, 2),
                    nn.Conv2d(self.hidden_dim, self.hidden_dim, 3, padding=1),
                ),
                hidden_dim=self.hidden_dim,
                num_transformer=self.num_transformer,
            ),
        )

    def build_blocks(self, **kwargs):
        backbone: nn.Module = kwargs.pop("backbone")

        if kwargs.pop("multi", False):
            # torchlake's classifier
            if (
                hasattr(backbone, "blocks")
                and hasattr(backbone, "config")
                and isinstance(backbone.config, Sequence)
            ):
                offset = 0
                for i, stage_config in enumerate(backbone.config):
                    backbone.blocks.insert(offset)
                    offset += stage_config.num_block + i
                self.blocks = backbone
            else:
                raise NotImplementedError("please write your own multi stn")
        elif self.num_transformer > 1:
            self.blocks = nn.ModuleList(
                [deepcopy(backbone) for _ in range(self.num_transformer)]
            )
        else:
            self.blocks = backbone

    def build_head(self, output_size, **kwargs):
        super().build_head(output_size, **kwargs)
        self.head.insert(1, nn.Dropout(p=self.dropout_prob))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.foot(x)

        if self.num_transformer == 1:
            y = self.blocks(y.pop())
        else:
            y = torch.cat(tuple(block(y.pop(0)) for block in self.blocks), 1)

        return self.head(y)
