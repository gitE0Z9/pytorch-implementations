import pytest
import torch

from ..models.coord_conv.model import CoordConvResNet

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5


class TestModel:
    @pytest.mark.parametrize("key", [18, 50])
    def test_coordconv_resnet_forward_shape(self, key: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = CoordConvResNet(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
