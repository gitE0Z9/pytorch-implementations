from math import ceil

import pytest
import torch

from ..models.gcnet.model import GCResNet
from ..models.gcnet.network import GCBottleNeck, GlobalContext2d

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 13


class TestNetwork:
    @pytest.mark.parametrize("input_channel,reduction_ratio", [[256, 16], [64, 4]])
    def test_global_context_2d_forward_shape(
        self, input_channel: int, reduction_ratio: int
    ):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = GlobalContext2d(input_channel, reduction_ratio)
        y = model(x)

        assert y.shape == x.shape

    @pytest.mark.parametrize("input_channel,reduction_ratio", [[256, 16], [64, 4]])
    @pytest.mark.parametrize("output_attention", [True, False])
    def test_global_context_2d_get_attention_output_shape(
        self,
        input_channel: int,
        reduction_ratio: int,
        output_attention: bool,
    ):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = GlobalContext2d(input_channel, reduction_ratio)
        y = model.get_attention_output(x, output_attention=output_attention)
        if output_attention:
            y, a = y

        assert y.shape == (BATCH_SIZE, input_channel, 1, 1)
        if output_attention:
            assert a.shape == (BATCH_SIZE, 1, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)

    @pytest.mark.parametrize(
        "input_channel,hidden_dim,stride",
        [
            [256, 128, 2],
            [512, 128, 1],
        ],
    )
    @pytest.mark.parametrize("pre_activation", [False, True])
    def test_gc_bottleneck_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int,
        pre_activation: bool,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = GCBottleNeck(
            input_channel,
            hidden_dim,
            stride=stride,
            pre_activation=pre_activation,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, hidden_dim * 4, output_map_size, output_map_size)
        )


class TestModel:
    @pytest.mark.parametrize("key", [50, 101])
    def test_gc_resnet_forward_shape(self, key: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = GCResNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
