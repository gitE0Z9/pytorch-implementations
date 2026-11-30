from math import ceil

import pytest
import torch
from torch.testing import assert_close

from ..models.mobilenext.model import MobileNeXt
from ..models.mobilenext.network import SandglassBlock

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 7


class TestNetwork:
    @pytest.mark.parametrize(
        "input_channel,output_channel,stride,head_depthwise,tail_depthwise",
        [
            [96, 96, 1, True, True],
            [96, 144, 1, True, True],
            [144, 192, 2, False, True],
            [288, 384, 1, False, False],
        ],
    )
    def test_sandglass_block_forward_shape(
        self,
        input_channel: int,
        output_channel: int,
        stride: int,
        head_depthwise: bool,
        tail_depthwise: bool,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = SandglassBlock(
            input_channel,
            output_channel,
            stride,
            head_depthwise=head_depthwise,
            tail_depthwise=tail_depthwise,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, output_channel, output_map_size, output_map_size)
        )

    @pytest.mark.parametrize("identity_multiplier,num_identity_channel", [[1, 96], [0.5, 48]])
    def test_sandglass_block_identity_multiplier(
        self,
        identity_multiplier: float,
        num_identity_channel: int,
    ):
        x = torch.randn(BATCH_SIZE, 96, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = SandglassBlock(96, 96, identity_multiplier=identity_multiplier).eval()
        y = model(x)
        residual = model.layers(x)

        assert_close(y[:, :num_identity_channel], residual[:, :num_identity_channel] + x[:, :num_identity_channel])
        assert_close(y[:, num_identity_channel:], residual[:, num_identity_channel:])


class TestModel:
    @pytest.mark.parametrize("width_multiplier", [1.4, 1, 0.75, 0.5, 0.35])
    @pytest.mark.parametrize("identity_multiplier", [1, 0.5])
    def test_mobilenext_forward_shape(
        self,
        width_multiplier: float,
        identity_multiplier: float,
    ):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = MobileNeXt(
            INPUT_CHANNEL,
            OUTPUT_SIZE,
            width_multiplier=width_multiplier,
            identity_multiplier=identity_multiplier,
        )
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
