# ViT [2010.11929]
# - fine-tune: drop the pre-training mlp head, use a zero-initialized linear head,
#   2d-interpolate position embeddings for higher resolution (384 by default)
#
# ViT-g/14, ViT-G/14 [2106.04560]
# - model: no cls token, MAP head with as many heads as the encoder, no non-linear pre-logits
# - pre-train: JFT-3B at 224, sigmoid cross entropy, head bias initialized to -10
# - optimizer: adafactor with bf16 first momentum, no lr scaling by weight norm,
#   second momentum decay clipped at 0.999, grad clip 1.0
# - weight decay: decoupled, 3.0 for head and 0.03 for body
# - schedule: rsqrt with 10k linear warmup, linear cooldown to zero
# - batch size: 4096 for smaller models, up to 32768 for g and G
# - fine-tune: 518 for g and G, sgd momentum, no weight decay, cosine 20k steps,
#   polyak averaging only for G

from typing import Sequence

import torch
from torch import nn

from torchlake.common.models.model_base import ModelBase
from torchlake.common.utils.initialization import lecun_normal_

from .network import ConvStem, MultiHeadAttentionPool, Stem


class ViT(ModelBase):
    def __init__(
        self,
        input_channel: int,
        output_size: int,
        image_size: int,
        patch_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_head: int,
        num_encoder_layers: int,
        enable_conv_stem: bool = False,
        conv_stem_channels: Sequence[int] | None = None,
        enable_map_head: bool = False,
    ):
        self.enable_conv_stem = enable_conv_stem
        self.enable_map_head = enable_map_head
        self.conv_stem_channels = conv_stem_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_head = num_head
        self.num_encoder_layers = num_encoder_layers
        super().__init__(input_channel, output_size)
        self.init_weights()

    @property
    def feature_dim(self) -> int:
        return self.embed_dim

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # lecun normal for stem, conv stem keeps default kaiming uniform
        if not self.enable_conv_stem:
            proj: nn.Conv2d = self.foot.projection[0]
            lecun_normal_(proj.weight)
            if proj.bias is not None:
                nn.init.zeros_(proj.bias)

        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def build_foot(self, input_channel: int):
        # MAP head pools all tokens, so no cls token
        if self.enable_conv_stem:
            self.foot = ConvStem(
                input_channel,
                self.embed_dim,
                self.image_size,
                self.patch_size,
                hidden_dims=self.conv_stem_channels,
                enable_cls_token=not self.enable_map_head,
            )
        else:
            self.foot = Stem(
                input_channel,
                self.embed_dim,
                self.image_size,
                self.patch_size,
                enable_cls_token=not self.enable_map_head,
            )

    def build_blocks(self):
        self.blocks = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                self.embed_dim,
                self.num_head,
                dim_feedforward=self.hidden_dim,
                batch_first=True,
                norm_first=True,
            ),
            self.num_encoder_layers,
            norm=nn.LayerNorm(self.embed_dim),
            enable_nested_tensor=False,
        )

    def build_neck(self):
        if self.enable_map_head:
            self.neck = MultiHeadAttentionPool(
                self.embed_dim,
                self.hidden_dim,
                self.num_head,
            )
        else:
            self.neck = None

    def build_head(self, output_size: int):
        # paper: a MLP with one hidden layer when pre-training
        # a single linear layer when fine-tuning
        self.head = nn.Sequential(
            nn.Linear(self.feature_dim, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # b, ?+s, h
        y = self.foot(x)
        y = self.blocks(y)

        # b, h
        if self.enable_map_head:
            y = self.neck(y)
        else:
            y = y[:, 0, :]

        # b, o
        return self.head(y)


def vit_tiny(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=3,
        num_encoder_layers=12,
        embed_dim=192,
        hidden_dim=768,
    )


def vit_small(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=6,
        num_encoder_layers=12,
        embed_dim=384,
        hidden_dim=1536,
    )


def vit_base(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=12,
        num_encoder_layers=12,
        embed_dim=768,
        hidden_dim=3072,
    )


def vit_large(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=16,
        num_encoder_layers=24,
        embed_dim=1024,
        hidden_dim=4096,
    )


def vit_huge(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=16,
        num_encoder_layers=32,
        embed_dim=1280,
        hidden_dim=5120,
    )


def vit_giant(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int = 14,
):
    """ViT-g/14 [2106.04560]"""
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=16,
        num_encoder_layers=40,
        embed_dim=1408,
        hidden_dim=6144,
        enable_map_head=True,
    )


def vit_gigantic(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int = 14,
):
    """ViT-G/14 [2106.04560]"""
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=16,
        num_encoder_layers=48,
        embed_dim=1664,
        hidden_dim=8192,
        enable_map_head=True,
    )


# conv stem variants [2106.14881], one block fewer than patchify counterparts to match flops


def vit_c_1gf(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int = 16,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=3,
        num_encoder_layers=11,
        embed_dim=192,
        hidden_dim=576,
        enable_conv_stem=True,
    )


def vit_c_4gf(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int = 16,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=6,
        num_encoder_layers=11,
        embed_dim=384,
        hidden_dim=1152,
        enable_conv_stem=True,
    )


def vit_c_18gf(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int = 16,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=12,
        num_encoder_layers=11,
        embed_dim=768,
        hidden_dim=3072,
        enable_conv_stem=True,
        conv_stem_channels=(64, 128, 128, 256, 256, 512),
    )


def vit_c_36gf(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int = 16,
):
    return ViT(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=16,
        num_encoder_layers=13,
        embed_dim=1024,
        hidden_dim=4096,
        enable_conv_stem=True,
        conv_stem_channels=(64, 128, 128, 256, 256, 512),
    )
