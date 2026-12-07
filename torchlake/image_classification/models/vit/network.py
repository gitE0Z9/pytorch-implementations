from itertools import pairwise
from math import prod
from typing import Sequence

import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models.position_encoding import PositionEncoding2d


class Stem(nn.Module):
    def __init__(
        self,
        input_channel: int,
        embed_dim: int,
        image_size: int,
        patch_size: int,
        enable_cls_token: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_patch = image_size // patch_size
        self.enable_cls_token = enable_cls_token
        self.pos_embed = PositionEncoding2d(self.embed_dim, self.num_patch)

        if enable_cls_token:
            self.cls_embed = nn.Parameter(torch.rand(embed_dim))

        self.projection = self.build_projection(input_channel)

    def build_projection(self, input_channel: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(
                input_channel,
                self.embed_dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
            ),
            nn.Flatten(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # patch embedding
        # b, d, s
        y = self.projection(x)

        # position embedding
        # b, d, n, n
        y = y.unflatten(2, (self.num_patch, self.num_patch))
        # b, d, n, n + b, d, n, n => b, d, s => b, s, d
        y = (y + self.pos_embed(y)).flatten(2).transpose(1, 2)

        # cls embedding
        if self.enable_cls_token:
            # b, 1, d
            cls_embed = self.cls_embed.expand(x.size(0), 1, -1)
            # b, 1+s, d
            return torch.cat([cls_embed, y], 1)

        # b, s, d
        return y


class ConvStem(Stem):

    def __init__(
        self,
        input_channel: int,
        embed_dim: int,
        image_size: int,
        patch_size: int,
        hidden_dims: Sequence[int] | None = None,
        enable_cls_token: bool = True,
    ):
        """Conv stem [2106.14881]"""

        if hidden_dims is None:
            # default: every layer has stride 2 and doubles channels, ending at embed_dim
            assert patch_size.bit_count() == 1, "patch_size must be a power of 2"
            num_layer = patch_size.bit_length() - 1
            hidden_dims = tuple(embed_dim >> i for i in range(num_layer))[::-1]

        self.hidden_dims = hidden_dims
        # paper: a 3x3 conv either has stride 2 and doubles channels, or stride 1 and keeps them
        self.strides = tuple(
            1 if in_c == out_c else 2
            for in_c, out_c in pairwise((input_channel, *hidden_dims))
        )
        assert (
            prod(self.strides) == patch_size
        ), "total stride of conv stem must equal patch_size"

        super().__init__(
            input_channel,
            embed_dim,
            image_size,
            patch_size,
            enable_cls_token,
        )

    def build_projection(self, input_channel: int) -> nn.Module:
        layers = []
        for c, s in zip(self.hidden_dims, self.strides):
            layers.append(Conv2dNormActivation(input_channel, c, 3, stride=s))
            input_channel = c

        return nn.Sequential(
            *layers,
            nn.Conv2d(input_channel, self.embed_dim, 1),
            nn.Flatten(2),
        )


class MultiHeadAttentionPool(nn.Module):

    def __init__(self, embed_dim: int, hidden_dim: int, num_head: int):
        """Multihead attention pooling in [2106.04560]

        Args:
            embed_dim (int): embedding dimension.
            hidden_dim (int): hidden dimension of the MLP.
            num_head (int): number of attention heads.
        """
        super().__init__()
        # initialization must have at least 2d
        self.wq = nn.Parameter(torch.empty(1, embed_dim))
        nn.init.xavier_uniform_(self.wq)

        self.attention = nn.MultiheadAttention(embed_dim, num_head, batch_first=True)
        self.layers = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # b, 1, d
        q = self.wq.expand(x.size(0), 1, -1)
        y, _ = self.attention(q, x, x, need_weights=False)
        y = y + self.layers(y)

        # b, d
        return y.squeeze(1)
