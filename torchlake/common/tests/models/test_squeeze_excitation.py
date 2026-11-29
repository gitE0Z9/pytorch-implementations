import pytest
import torch

from ...models import SqueezeExcitation


class TestSqueezeExcitation:
    @pytest.mark.parametrize(
        "dimension,input_shape",
        [
            ("1d", (8, 16, 7)),
            ("2d", (8, 16, 7, 7)),
            ("3d", (8, 16, 7, 7, 7)),
        ],
    )
    def test_output_shape(self, dimension: str, input_shape: tuple[int]):
        x = torch.randn(input_shape)

        model = SqueezeExcitation(16, 4, dimension=dimension)

        y = model(x)

        assert y.shape == torch.Size(input_shape)
