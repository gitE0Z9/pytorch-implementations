from typing import Callable

import pytest
import torch

from ..models.vit.model import (
    ViT,
    vit_base,
    vit_c_1gf,
    vit_c_4gf,
    vit_c_18gf,
    vit_small,
    vit_tiny,
)
from ..models.vit.network import ConvStem, MultiHeadAttentionPool, Stem

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_SIZE = 10
IMAGE_SIZE = 32
PATCH_SIZE = 16
EMBED_DIM = 64
NUM_PATCH = (IMAGE_SIZE // PATCH_SIZE) ** 2


class TestNetwork:
    def test_stem_forward_shape(self):
        x = torch.rand((BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE))

        model = Stem(INPUT_CHANNEL, EMBED_DIM, IMAGE_SIZE, PATCH_SIZE)

        y = model(x)

        # cls token + patches
        assert y.shape == torch.Size((BATCH_SIZE, 1 + NUM_PATCH, EMBED_DIM))

    @pytest.mark.parametrize(
        "name,hidden_channels,strides",
        [
            ["default", None, (2, 2, 2, 2)],
            # 18GF-like: constant channels mean stride 1, last width differs from embed_dim
            ["with_stride_1", (16, 32, 32, 64, 64, 128), (2, 2, 1, 2, 1, 2)],
        ],
    )
    def test_conv_stem_forward_shape(
        self,
        name: str,
        hidden_channels: tuple[int] | None,
        strides: tuple[int],
    ):
        x = torch.rand((BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE))

        model = ConvStem(
            INPUT_CHANNEL,
            EMBED_DIM,
            IMAGE_SIZE,
            PATCH_SIZE,
            hidden_dims=hidden_channels,
        )
        assert model.strides == strides

        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, 1 + NUM_PATCH, EMBED_DIM))

    def test_conv_stem_wrong_total_stride(self):
        # total stride 8 does not match patch size 16
        with pytest.raises(AssertionError):
            ConvStem(INPUT_CHANNEL, EMBED_DIM, IMAGE_SIZE, PATCH_SIZE, (16, 32, 64))

    def test_multihead_attention_pool_forward_shape(self):
        x = torch.rand((BATCH_SIZE, NUM_PATCH, EMBED_DIM))

        model = MultiHeadAttentionPool(EMBED_DIM, EMBED_DIM * 4, 4)

        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, EMBED_DIM))


class TestModel:
    def setup_method(self):
        self.x = torch.rand((BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE))

    @pytest.mark.parametrize("is_training", (True, False))
    @pytest.mark.parametrize("enable_conv_stem", (True, False))
    @pytest.mark.parametrize("enable_map_head", (True, False))
    def test_vit_forward_shape(
        self,
        is_training: bool,
        enable_conv_stem: bool,
        enable_map_head: bool,
    ):
        model = model = ViT(
            INPUT_CHANNEL,
            OUTPUT_SIZE,
            image_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            embed_dim=EMBED_DIM,
            hidden_dim=EMBED_DIM * 4,
            num_head=4,
            num_encoder_layers=2,
            enable_conv_stem=enable_conv_stem,
            enable_map_head=enable_map_head,
        )
        # position encoding is fixed during training and interpolated during inference
        model.train(is_training)
        y = model(self.x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize(
        "builder",
        [vit_tiny, vit_small, vit_base, vit_c_1gf, vit_c_4gf, vit_c_18gf],
    )
    def test_vit_variant_forward_shape(self, builder: Callable[..., ViT]):
        model = builder(INPUT_CHANNEL, OUTPUT_SIZE, IMAGE_SIZE, PATCH_SIZE)

        y = model(self.x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
