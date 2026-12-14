import torch

from ..models.c3d import C3D

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_SIZE = 5
IMAGE_SIZE = 224
CLIP_SIZE = 16


class TestModel:
    def test_c3d_forward_shape(self):
        x = torch.rand((BATCH_SIZE, INPUT_CHANNEL, CLIP_SIZE, IMAGE_SIZE, IMAGE_SIZE))

        model = C3D(INPUT_CHANNEL, OUTPUT_SIZE)

        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
