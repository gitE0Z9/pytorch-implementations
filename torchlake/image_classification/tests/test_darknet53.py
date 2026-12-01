import torch

from ..models.darknet53.feature_extractor import DarkNet53FeatureExtractor
from ..models.darknet53.model import DarkNet53
from ..models.darknet53.network import DarkNetBlock

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 256
OUTPUT_SIZE = 1000


class TestNetwork:
    def test_darknet_block_forward_shape(self):
        x = torch.rand(BATCH_SIZE, 4, 16, 16)

        model = DarkNetBlock(4, 8)

        y = model(x)

        assert y.shape == (BATCH_SIZE, 16, 16, 16)


class TestModel:
    def test_darknet53_forward_shape(self):
        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)

        model = DarkNet53(output_size=OUTPUT_SIZE)

        y = model(x)

        assert y.shape == (BATCH_SIZE, OUTPUT_SIZE)


class TestFeatureExtractor:
    def setup_method(self):
        self.x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)

    def test_darknet53_feature_extractor_forward_shape(self):
        model = DarkNet53FeatureExtractor("block")

        y: list[torch.Tensor] = model.forward(
            self.x,
            ["0_1", "1_1", "2_1", "3_1", "4_1", "output"],
        )
        for dim, scale in zip(
            model.feature_dims,
            [128, 64, 32, 16, 8],
        ):
            assert y.pop(0).shape == torch.Size((BATCH_SIZE, dim, scale, scale))

        assert y.pop().shape == torch.Size((BATCH_SIZE, 1024))
