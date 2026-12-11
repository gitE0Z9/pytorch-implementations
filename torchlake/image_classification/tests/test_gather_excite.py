from math import ceil

import pytest
import torch

from ..models.gather_excite.model import GEResNet
from ..models.gather_excite.network import GatherExcite2d, GEBottleNeck

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 13
HIDDEN_DIM = 64


class TestNetwork:
    @pytest.mark.parametrize("extent_ratio", [None, 2, 4, 8])
    @pytest.mark.parametrize(
        "parametrized_gather,parametrized_excite",
        [
            [False, False],
            [True, False],
            [True, True],
        ],
    )
    def test_gather_excite_forward_shape(
        self,
        extent_ratio: int | None,
        parametrized_gather: bool,
        parametrized_excite: bool,
    ):
        x = torch.randn(BATCH_SIZE, HIDDEN_DIM, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = GatherExcite2d(
            HIDDEN_DIM,
            extent_ratio,
            parametrized_gather,
            parametrized_excite,
            feature_map_size=(FEATURE_MAP_SIZE, FEATURE_MAP_SIZE),
        )
        y = model(x)

        assert y.shape == x.shape

    @pytest.mark.parametrize(
        "extent_ratio,parametrized_gather,parametrized_excite",
        [
            [None, False, 1],
            [None, True, 1],
            [2, False, 7],
            [4, False, 4],
            [8, False, 2],
            [2, True, 7],
            [4, True, 4],
            [8, True, 2],
        ],
    )
    def test_gather_excite_gather_shape(
        self,
        extent_ratio: int | None,
        parametrized_gather: bool,
        parametrized_excite: int,
    ):
        x = torch.randn(BATCH_SIZE, HIDDEN_DIM, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = GatherExcite2d(
            HIDDEN_DIM,
            extent_ratio,
            parametrized_gather,
            feature_map_size=(FEATURE_MAP_SIZE, FEATURE_MAP_SIZE),
        )
        y = model.gather(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, HIDDEN_DIM, parametrized_excite, parametrized_excite)
        )

    @pytest.mark.parametrize(
        "input_channel,hidden_dim,stride",
        [
            [256, 128, 2],
            [512, 128, 1],
        ],
    )
    @pytest.mark.parametrize("extent_ratio", [None, 8])
    def test_ge_bottleneck_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int,
        extent_ratio: int | None,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = GEBottleNeck(
            input_channel,
            hidden_dim,
            stride=stride,
            extent_ratio=extent_ratio,
            feature_map_size=(output_map_size, output_map_size),
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, hidden_dim * 4, output_map_size, output_map_size)
        )


class TestModel:
    @pytest.mark.parametrize("key", [50, 101])
    @pytest.mark.parametrize(
        "extent_ratio,parametrized_gather,parametrized_excite",
        [
            [None, False, False],
            [None, True, False],
            [None, True, True],
            [8, True, False],
        ],
    )
    def test_ge_resnet_forward_shape(
        self,
        key: int,
        extent_ratio: int | None,
        parametrized_gather: bool,
        parametrized_excite: bool,
    ):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = GEResNet(
            INPUT_CHANNEL,
            OUTPUT_SIZE,
            key=key,
            extent_ratio=extent_ratio,
            parametrized_gather=parametrized_gather,
            parametrized_excite=parametrized_excite,
        )
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize(
        "stage_idx,expected_kernel",
        [
            [0, 56],
            [1, 28],
            [2, 14],
            [3, 7],
        ],
    )
    def test_ge_resnet_global_kernel(self, stage_idx: int, expected_kernel: int):
        model = GEResNet(INPUT_CHANNEL, OUTPUT_SIZE)
        conv = model.blocks[stage_idx][0].block.se.gather.conv

        assert conv.kernel_size == (expected_kernel, expected_kernel)
