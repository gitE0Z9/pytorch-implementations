from math import ceil

import pytest
import torch

from ..models.aacn.model import AAResNet
from ..models.aacn.network import AABottleNeck

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 13


class TestNetwork:
    @pytest.mark.parametrize(
        "input_channel,hidden_dim,stride,downsample",
        [
            [256, 128, 2, False],
            [512, 128, 1, False],
            [256, 128, 2, True],
            [512, 128, 1, True],
        ],
    )
    def test_aa_bottleneck_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int,
        downsample: bool,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = AABottleNeck(
            input_channel,
            hidden_dim,
            (output_map_size, output_map_size),
            stride=stride,
            downsample=downsample,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, hidden_dim * 4, output_map_size, output_map_size)
        )


class TestModel:
    @pytest.mark.parametrize("key", [50, 101])
    @pytest.mark.parametrize("image_size", [224, 96])
    @pytest.mark.parametrize("key_ratio,value_ratio", [[0.2, 0.1], [0.25, 0.25]])
    @pytest.mark.parametrize("downsample", [True, False])
    def test_aa_resnet_forward_shape(
        self,
        key: int,
        image_size: int,
        key_ratio: float,
        value_ratio: float,
        downsample: bool,
    ):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, image_size, image_size)
        model = AAResNet(
            INPUT_CHANNEL,
            OUTPUT_SIZE,
            image_size=image_size,
            key=key,
            key_ratio=key_ratio,
            value_ratio=value_ratio,
            downsample=downsample,
        )
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize(
        "downsample,expected_map_sizes",
        [
            [True, [(14, 14), (14, 14), (7, 7)]],
            [False, [(28, 28), (14, 14), (7, 7)]],
        ],
    )
    def test_aa_resnet_attention_feature_map_size(
        self,
        downsample: bool,
        expected_map_sizes: list[tuple[int, int]],
    ):
        model = AAResNet(INPUT_CHANNEL, OUTPUT_SIZE, downsample=downsample)

        assert [
            stage[0].block.layers[1].conv.attention.feature_map_size
            for stage in model.blocks[1:]
        ] == expected_map_sizes
