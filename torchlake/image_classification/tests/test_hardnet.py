import pytest
import torch

from torch import nn

from ..models.hardnet.model import DenseHarDNet, HarDNet
from ..models.hardnet.network import (
    CombConv,
    DenseHarDBlock,
    HarDBlock,
    InvertedTransition,
)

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

    @pytest.mark.parametrize(
        "layer_idx,expected_channels",
        [
            # no bottleneck, input channel is the sum of linked layers
            [1, [(96, 24)]],
            [3, [(40, 24)]],
            # bottleneck sqrt(c_in * c_out)
            [4, [(160, 105), (105, 70)]],
            [8, [(230, 164), (164, 118)]],
        ],
    )
    def test_dense_hard_block_bottleneck(
        self,
        layer_idx: int,
        expected_channels: list[tuple[int, int]],
    ):
        model = DenseHarDBlock(96, 24, 1.7, 8)
        channels = [
            (m.in_channels, m.out_channels)
            for m in model.layers[layer_idx - 1].modules()
            if isinstance(m, nn.Conv2d)
        ]

        assert channels == expected_channels

    def test_dense_hard_block_forward_shape(self):
        x = torch.randn(BATCH_SIZE, 96, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = DenseHarDBlock(96, 24, 1.7, 8)
        y = model(x)

        # input 96 + odd layers 24 * 4 + last layer 118
        assert y.shape == (BATCH_SIZE, 310, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)

    def test_inverted_transition_forward_shape(self):
        x = torch.randn(BATCH_SIZE, 96, 8, 8)
        model = InvertedTransition(96, 81)
        y = model(x)

        assert y.shape == (BATCH_SIZE, 81, 4, 4)


class TestModel:
    @pytest.mark.parametrize("key", ["39ds", "68", "68ds", "85"])
    def test_hardnet_forward_shape(self, key: str):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = HarDNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize("key", ["96s", "96l", "117s", "117l", "138s", "138l"])
    def test_dense_hardnet_forward_shape(self, key: str):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = DenseHarDNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize(
        "key,expected_depth",
        [
            ["96s", 96],
            ["96l", 96],
            ["117s", 117],
            ["117l", 117],
            ["138s", 138],
            ["138l", 138],
        ],
    )
    def test_dense_hardnet_depth(self, key: str, expected_depth: int):
        model = DenseHarDNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        depth = sum(isinstance(m, (nn.Conv2d, nn.Linear)) for m in model.modules())

        assert depth == expected_depth
