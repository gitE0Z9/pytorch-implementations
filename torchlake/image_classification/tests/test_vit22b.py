import pytest
import torch

from ..models.vit22b.model import ViT22B
from ..models.vit22b.network import ViT22BLayer

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_SIZE = 10
IMAGE_SIZE = 32
PATCH_SIZE = 16
EMBED_DIM = 64
HIDDEN_DIM = EMBED_DIM * 4
NUM_HEAD = 4
SEQ_LEN = (IMAGE_SIZE // PATCH_SIZE) ** 2


class TestNetwork:
    def test_vit22b_layer_forward_shape(self):
        x = torch.rand((BATCH_SIZE, SEQ_LEN, EMBED_DIM))

        model = ViT22BLayer(EMBED_DIM, NUM_HEAD, HIDDEN_DIM)

        y = model(x)

        assert y.shape == x.shape


class TestModel:
    @pytest.mark.parametrize("is_training", (True, False))
    def test_vit22b_forward_shape(self, is_training: bool):
        x = torch.rand((BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE))

        model = ViT22B(
            INPUT_CHANNEL,
            OUTPUT_SIZE,
            image_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            embed_dim=EMBED_DIM,
            hidden_dim=HIDDEN_DIM,
            num_head=NUM_HEAD,
            num_encoder_layers=2,
        )
        model.train(is_training)

        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
