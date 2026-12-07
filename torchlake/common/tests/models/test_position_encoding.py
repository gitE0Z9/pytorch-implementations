import pytest
import torch

from ...models.position_encoding import (
    PositionEncoding1d,
    PositionEncoding2d,
    fourier_encoding_1d,
)

BATCH_SIZE = 2
SEQ_LEN = 32
EMBED_DIM = 16
FEATURE_MAP_SIZE = 14


class TestNetwork:
    def test_fourier_encoding_1d_forward_shape(self):
        y = fourier_encoding_1d(SEQ_LEN, EMBED_DIM)

        assert y.shape == torch.Size((SEQ_LEN, EMBED_DIM))

    @pytest.mark.parametrize("trainable", [True, False])
    def test_position_encoding_1d_forward_shape(self, trainable: bool):
        x = torch.rand(BATCH_SIZE, SEQ_LEN, EMBED_DIM)

        model = PositionEncoding1d(SEQ_LEN, EMBED_DIM, trainable=trainable)

        y = model(x)

        assert y.shape == torch.Size((1, SEQ_LEN, EMBED_DIM))

    def test_position_encoding_2d_forward_shape(self):
        x = torch.rand(BATCH_SIZE, EMBED_DIM, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)

        model = PositionEncoding2d(EMBED_DIM, FEATURE_MAP_SIZE // 2)

        y = model(x)

        assert y.shape == torch.Size((1, EMBED_DIM, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE))
