from math import ceil

import pytest
import torch

from ..models.dilated_resnet.model import DilatedResNet
from ..models.dilated_resnet.network import DilatedBottleNeck, DilatedConvBlock

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 28
KEYS = ["c26", "c42", "c58", "d22", "d24", "d38", "d40", "d54", "d56", "d105", "d107"]


class TestNetwork:
    @pytest.mark.parametrize("stride,dilation", [[2, 1], [1, 2], [1, 4]])
    def test_dilated_conv_block_forward_shape(self, stride: int, dilation: int):
        OUTPUT_SHAPE = ceil(FEATURE_MAP_SIZE / stride)

        x = torch.randn(BATCH_SIZE, 16, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = DilatedConvBlock(16, 32, stride, dilation)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, 32, OUTPUT_SHAPE, OUTPUT_SHAPE))

    @pytest.mark.parametrize("stride,dilation", [[2, 1], [1, 2], [1, 4]])
    def test_dilated_bottleneck_forward_shape(self, stride: int, dilation: int):
        OUTPUT_SHAPE = ceil(FEATURE_MAP_SIZE / stride)

        x = torch.randn(BATCH_SIZE, 16, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = DilatedBottleNeck(16, 8, stride, dilation)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, 32, OUTPUT_SHAPE, OUTPUT_SHAPE))


class TestModel:
    @pytest.mark.parametrize("key", KEYS)
    def test_dilated_resnet_forward_shape(self, key: str):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = DilatedResNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    def test_dilated_resnet_output_stride(self):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = DilatedResNet(INPUT_CHANNEL, OUTPUT_SIZE)
        y = model.blocks(model.foot(x))

        assert y.shape == torch.Size(
            (BATCH_SIZE, model.feature_dim, IMAGE_SIZE // 8, IMAGE_SIZE // 8)
        )
