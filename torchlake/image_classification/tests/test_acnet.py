from math import ceil

import pytest
import torch
from torch import nn
from torch.testing import assert_close

from ..models.acnet.model import ACNet
from ..models.acnet.network import ACB, ACBasicBlock

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 7


class TestNetwork:
    @pytest.mark.parametrize(
        "input_channel,output_channel,kernel,stride,padding,groups,output_map_size",
        [
            [16, 32, 3, 1, None, 1, 7],
            [16, 32, 3, 2, None, 1, 4],
            [16, 16, 5, 1, None, 1, 7],
            [16, 16, 3, 2, None, 16, 4],
            [16, 32, 3, 1, 0, 1, 5],
            [16, 32, 5, 1, 0, 1, 3],
            [16, 32, 5, 1, 1, 1, 5],
            [16, 32, 5, 2, 0, 1, 2],
            [16, 32, 3, 1, 2, 1, 9],
        ],
    )
    def test_acb_forward_shape(
        self,
        input_channel: int,
        output_channel: int,
        kernel: int,
        stride: int,
        padding: int | None,
        groups: int,
        output_map_size: int,
    ):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = ACB(input_channel, output_channel, kernel, stride, padding, groups)
        y = model(x)

        assert y.shape == (BATCH_SIZE, output_channel, output_map_size, output_map_size)

    @pytest.mark.parametrize(
        "input_channel,output_channel,stride",
        [
            [16, 16, 1],
            [16, 32, 2],
        ],
    )
    def test_ac_basic_block_forward_shape(
        self,
        input_channel: int,
        output_channel: int,
        stride: int,
    ):
        output_map_size = ceil(FEATURE_MAP_SIZE / stride)
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = ACBasicBlock(input_channel, output_channel, stride)
        y = model(x)

        assert y.shape == (BATCH_SIZE, output_channel, output_map_size, output_map_size)


class TestModel:
    @pytest.mark.parametrize("key,image_size", [[18, 224], [56, 32]])
    def test_acnet_forward_shape(self, key: int, image_size: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, image_size, image_size)
        model = ACNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))


class TestReparametrize:
    @pytest.mark.parametrize(
        "input_channel,output_channel,kernel,stride,padding,groups,output_map_size",
        [
            [16, 32, 3, 1, None, 1, 7],
            [16, 32, 3, 2, None, 1, 4],
            [16, 16, 5, 1, None, 1, 7],
            [16, 16, 3, 2, None, 16, 4],
            [16, 32, 3, 1, 0, 1, 5],
            [16, 32, 5, 1, 0, 1, 3],
            [16, 32, 5, 1, 1, 1, 5],
            [16, 32, 5, 2, 0, 1, 2],
            [16, 32, 3, 1, 2, 1, 9],
        ],
    )
    def test_acb(
        self,
        input_channel: int,
        output_channel: int,
        kernel: int,
        stride: int,
        padding: int | None,
        groups: int,
        output_map_size: int,
    ):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = ACB(input_channel, output_channel, kernel, stride, padding, groups)
        # non-trivial bn statistics
        model.train()
        model(x)
        model.eval()
        dest = model.reparameterize()

        assert isinstance(dest, nn.Conv2d)
        assert dest(x).shape[-1] == output_map_size
        assert_close(model(x), dest(x))

    @pytest.mark.parametrize("key,image_size", [[18, 224], [56, 32]])
    def test_acnet(self, key: int, image_size: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, image_size, image_size)
        model = ACNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key).eval()
        dest = model.reparameterize()

        assert_close(model(x), dest(x))

    @pytest.mark.parametrize("key", [18, 56])
    def test_acnet_no_acb_after_reparameterize(self, key: int):
        model = ACNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key).eval()
        dest = model.reparameterize()

        assert not any(isinstance(m, ACB) for m in dest.modules())
