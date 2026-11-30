import pytest
import torch

from ..models.hardnet.model import HarDNet
from ..models.hardnet.network import CombConv, HarDBlock

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 7


class TestNetwork:
    @pytest.mark.parametrize("stride", [1, 2])
    def test_comb_conv_forward_shape(self, stride: int):
        OUTPUT_SHAPE = (
            (FEATURE_MAP_SIZE + 1) // stride if stride > 1 else FEATURE_MAP_SIZE
        )

        x = torch.randn(BATCH_SIZE, 16, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = CombConv(16, 32, stride)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, 32, OUTPUT_SHAPE, OUTPUT_SHAPE))

    @pytest.mark.parametrize(
        "layer_idx,expected_link,expected_channel",
        [
            # official arch 85 first block, growth rate 24, multiplier 1.7
            [1, [0], 24],
            [2, [1, 0], 40],
            [3, [2], 24],
            [4, [3, 2, 0], 70],
            [6, [5, 4], 40],
            [8, [7, 6, 4, 0], 118],
        ],
    )
    def test_hard_block_link(
        self,
        layer_idx: int,
        expected_link: list[int],
        expected_channel: int,
    ):
        model = HarDBlock(96, 24, 1.7, 8)

        assert model.links[layer_idx - 1] == expected_link
        assert model.layers[layer_idx - 1][0].out_channels == expected_channel

    @pytest.mark.parametrize("depthwise", [True, False])
    def test_hard_block_forward_shape(self, depthwise: bool):
        x = torch.randn(BATCH_SIZE, 96, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = HarDBlock(96, 24, 1.7, 8, depthwise)
        y = model(x)

        assert y.shape == (BATCH_SIZE, 214, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)


class TestModel:
    @pytest.mark.parametrize("key", ["39ds", "68", "68ds", "85"])
    def test_hardnet_forward_shape(self, key: str):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = HarDNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
