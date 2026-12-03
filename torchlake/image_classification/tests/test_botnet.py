from math import ceil

import pytest
import torch
from torch.testing import assert_close

from ..models.botnet.model import BoTNet
from ..models.botnet.network import BoTBottleNeck, MHSA2d

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 7
HIDDEN_DIM = 16
NUM_HEAD = 4


class TestNetwork:
    @pytest.mark.parametrize("input_channel,output_channel", [[16, 16], [16, 32]])
    def test_mhsa_2d_forward_shape(self, input_channel: int, output_channel: int):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = MHSA2d(
            input_channel,
            output_channel,
            (FEATURE_MAP_SIZE, FEATURE_MAP_SIZE),
            NUM_HEAD,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, output_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        )

    @pytest.mark.parametrize("i,j", [[0, 0], [3, 4], [6, 1]])
    def test_mhsa_2d_value(self, i: int, j: int):
        """compare with softmax(q^T k + q^T r) v computed at a single query"""
        h, w = FEATURE_MAP_SIZE, FEATURE_MAP_SIZE - 2
        x = torch.randn(1, HIDDEN_DIM, h, w)
        model = MHSA2d(HIDDEN_DIM, HIDDEN_DIM, (h, w), NUM_HEAD)
        y = model(x)

        head_dim = HIDDEN_DIM // NUM_HEAD
        q = model.wq(x)[0].view(NUM_HEAD, head_dim, h, w) * head_dim**-0.5
        k = model.wk(x)[0].view(NUM_HEAD, head_dim, h, w)
        v = model.wv(x)[0].view(NUM_HEAD, head_dim, h, w)

        logits = torch.stack(
            [
                (
                    q[:, :, i, j]
                    * (
                        k[:, :, a, b]
                        + model.rel_h[a - i + h - 1]
                        + model.rel_w[b - j + w - 1]
                    )
                ).sum(-1)
                for a in range(h)
                for b in range(w)
            ]
        )
        values = torch.stack([v[:, :, a, b] for a in range(h) for b in range(w)])
        expected = (logits.softmax(0).unsqueeze(-1) * values).sum(0).view(-1)

        assert_close(y[0, :, i, j], expected)

    @pytest.mark.parametrize(
        "input_channel,hidden_dim,stride",
        [
            [1024, 512, 2],
            [2048, 512, 1],
        ],
    )
    def test_bot_bottleneck_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = BoTBottleNeck(
            input_channel,
            hidden_dim,
            (FEATURE_MAP_SIZE, FEATURE_MAP_SIZE),
            stride=stride,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, hidden_dim * 4, output_map_size, output_map_size)
        )


class TestModel:
    @pytest.mark.parametrize("key", [50, "s1-50"])
    @pytest.mark.parametrize("image_size", [IMAGE_SIZE, 32, 30])
    def test_botnet_forward_shape(self, key: int | str, image_size: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, image_size, image_size)
        model = BoTNet(INPUT_CHANNEL, OUTPUT_SIZE, image_size=image_size, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize(
        "key,expected_map_sizes",
        [
            [50, [(14, 14), (7, 7), (7, 7)]],
            ["s1-50", [(14, 14), (14, 14), (14, 14)]],
        ],
    )
    def test_botnet_mhsa_feature_map_size(
        self,
        key: int | str,
        expected_map_sizes: list[tuple[int, int]],
    ):
        model = BoTNet(INPUT_CHANNEL, OUTPUT_SIZE, image_size=IMAGE_SIZE, key=key)

        assert [
            block.block.layers[1].feature_map_size for block in model.blocks[-1]
        ] == expected_map_sizes
