import pytest
import torch
from torch.testing import assert_close

from ..models.darknet19.feature_extractor import DarkNet19FeatureExtractor
from ..models.darknet19.model import DarkNet19
from ..models.darknet19.network import BottleNeck

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 256
OUTPUT_SIZE = 1000


class TestNetwork:
    def test_bottleneck_forward_shape(self):
        """input: 4
        block: 8 -> 4 -> 8
        """
        model = BottleNeck(8, 3)
        test_x = torch.rand(BATCH_SIZE, 4, 16, 16)

        y = model(test_x)

        assert y.shape == (BATCH_SIZE, 8, 16, 16)


class TestModel:
    def test_darknet19_forward_shape(self):
        model = DarkNet19(output_size=OUTPUT_SIZE)
        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)

        y = model(x)

        assert y.shape == (BATCH_SIZE, OUTPUT_SIZE)


class TestFeatureExtractor:
    def setup_method(self):
        self.x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)

    @pytest.mark.parametrize(
        "layer_type,expected_scales",
        [
            ("block", [64, 32, 16, 8, 8]),
            ("last_conv", [128, 64, 32, 16, 8]),
        ],
    )
    def test_darknet19_feature_extractor_forward_shape(
        self, layer_type: str, expected_scales: list[int]
    ):
        model = DarkNet19FeatureExtractor(layer_type)

        y: list[torch.Tensor] = model.forward(
            self.x,
            ["0_1", "1_1", "2_1", "3_1", "4_1"],
        )
        for dim, scale in zip(model.feature_dims, expected_scales):
            assert y.pop(0).shape == torch.Size((BATCH_SIZE, dim, scale, scale))

    def test_darknet19_feature_extractor_output(self):
        model = DarkNet19FeatureExtractor("block")

        y: list[torch.Tensor] = model.forward(self.x, ["output"])

        assert y.pop().shape == torch.Size((BATCH_SIZE, 1024))
