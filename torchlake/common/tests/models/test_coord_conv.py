import pytest
import torch
from torch.testing import assert_close

from ...models.coord_conv.network import AddCoords2d, CoordConv2d

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_CHANNEL = 8
HEIGHT = 5
WIDTH = 7


class TestAddCoords:
    @pytest.mark.parametrize("with_r,num_coord_channel", [[False, 2], [True, 3]])
    def test_forward_shape(self, with_r: bool, num_coord_channel: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, HEIGHT, WIDTH)
        model = AddCoords2d(with_r)
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, INPUT_CHANNEL + num_coord_channel, HEIGHT, WIDTH)
        )

    def test_coords_value(self):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, HEIGHT, WIDTH)
        model = AddCoords2d(True)
        y = model(x)

        i, j, r = y[0, INPUT_CHANNEL:]
        assert_close(y[:, :INPUT_CHANNEL], x)
        assert_close(i[:, 0], torch.linspace(-1, 1, HEIGHT))
        assert_close(j[0], torch.linspace(-1, 1, WIDTH))
        # center pixel
        assert_close(r[HEIGHT // 2, WIDTH // 2], torch.tensor(0.0))
        assert_close(r[0, 0], torch.tensor(2.0).sqrt())


class TestCoordConv2d:
    @pytest.mark.parametrize("with_r", [False, True])
    @pytest.mark.parametrize(
        "kernel,stride,padding,output_height,output_width",
        [
            [1, 1, 0, HEIGHT, WIDTH],
            [3, 2, 1, 3, 4],
        ],
    )
    def test_forward_shape(
        self,
        with_r: bool,
        kernel: int,
        stride: int,
        padding: int,
        output_height: int,
        output_width: int,
    ):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, HEIGHT, WIDTH)
        model = CoordConv2d(
            INPUT_CHANNEL,
            OUTPUT_CHANNEL,
            kernel,
            stride=stride,
            padding=padding,
            with_r=with_r,
        )
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, OUTPUT_CHANNEL, output_height, output_width)
        )
