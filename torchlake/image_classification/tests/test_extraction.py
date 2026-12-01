import torch
from torch.testing import assert_close

from ..models.extraction import Extraction, ExtractionFeatureExtractor

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 1000


class TestModel:
    def test_extraction_forward_shape(self):
        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)

        model = Extraction(output_size=OUTPUT_SIZE)

        y = model(x)

        assert y.shape == (BATCH_SIZE, OUTPUT_SIZE)


class TestFeatureExtractor:
    def setup_method(self):
        self.x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)

    def test_extraction_feature_extractor_forward_shape(self):
        model = ExtractionFeatureExtractor("block")

        y: list[torch.Tensor] = model.forward(
            self.x,
            ["0_1", "1_1", "2_1", "3_1"],
        )
        for dim, scale in zip(
            [192, 512, 1024, 1024],
            [28, 14, 7, 7],
        ):
            assert y.pop(0).shape == (BATCH_SIZE, dim, scale, scale)
