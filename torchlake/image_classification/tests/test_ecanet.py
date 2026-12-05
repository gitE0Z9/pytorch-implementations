from math import ceil

import pytest
import torch

from ..models.ecanet.model import ECAMobileNetV2, ECAResNet
from ..models.ecanet.network import (
    ECABottleNeck,
    ECAInvertedResidualBlock,
    EfficientChannelAttention2d,
)

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 13


class TestNetwork:
    @pytest.mark.parametrize("input_channel", [64, 256, 2048])
    def test_efficent_channel_attention_2d_forward_shape(self, input_channel: int):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = EfficientChannelAttention2d(input_channel)
        y = model(x)

        assert y.shape == x.shape

    @pytest.mark.parametrize(
        "input_channel,expected_kernel",
        [
            [64, 3],
            [256, 5],
            [512, 5],
            [1024, 5],
            [2048, 7],
        ],
    )
    def test_efficent_channel_attention_2d_adaptive_kernel(
        self, input_channel: int, expected_kernel: int
    ):
        model = EfficientChannelAttention2d(input_channel)

        assert model.kernel == expected_kernel
        assert model.conv.weight.shape == torch.Size((1, 1, expected_kernel))

    @pytest.mark.parametrize(
        "input_channel,hidden_dim,stride",
        [
            [64, 64, 2],
            [256, 64, 1],
        ],
    )
    @pytest.mark.parametrize("pre_activation", [False, True])
    def test_eca_bottleneck_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int,
        pre_activation: bool,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = ECABottleNeck(
            input_channel,
            hidden_dim,
            stride=stride,
            pre_activation=pre_activation,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, hidden_dim * 4, output_map_size, output_map_size)
        )

    @pytest.mark.parametrize(
        "input_channel,output_channel,stride,expansion_ratio",
        [
            [32, 16, 1, 1],
            [24, 24, 1, 6],
            [32, 64, 2, 6],
        ],
    )
    def test_eca_inverted_residual_block_forward_shape(
        self,
        input_channel: int,
        output_channel: int,
        stride: int,
        expansion_ratio: int,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = ECAInvertedResidualBlock(
            input_channel,
            output_channel,
            stride=stride,
            expansion_ratio=expansion_ratio,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, output_channel, output_map_size, output_map_size)
        )


class TestModel:
    @pytest.mark.parametrize("key", [50, 101, 152])
    def test_eca_resnet_forward_shape(self, key: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = ECAResNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    def test_eca_mobilenetv2_forward_shape(self):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = ECAMobileNetV2(INPUT_CHANNEL, OUTPUT_SIZE)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
