import pytest
import torch

from ...models.layer_scale.network import LayerScale

BATCH_SIZE = 2
HIDDEN_DIM = 16


class TestLayerScale:
    @pytest.mark.parametrize(
        "name,shape,channel_dim",
        [
            ["tokens", (BATCH_SIZE, 5, HIDDEN_DIM), -1],
            ["feature_map", (BATCH_SIZE, HIDDEN_DIM, 7, 7), 1],
        ],
    )
    def test_forward_shape(self, name: str, shape: tuple[int], channel_dim: int):
        x = torch.rand(shape)

        model = LayerScale(HIDDEN_DIM, channel_dim=channel_dim)

        y = model(x)

        assert y.shape == x.shape

    @pytest.mark.parametrize(
        "name,shape,channel_dim",
        [
            ["tokens", (BATCH_SIZE, 5, HIDDEN_DIM), -1],
            ["feature_map", (BATCH_SIZE, HIDDEN_DIM, 7, 7), 1],
        ],
    )
    def test_scale_per_channel(self, name: str, shape: tuple[int], channel_dim: int):
        x = torch.ones(shape)

        model = LayerScale(HIDDEN_DIM, channel_dim=channel_dim)
        with torch.no_grad():
            model.gamma.copy_(torch.arange(HIDDEN_DIM))

        y = model(x)

        # every position along channel_dim is scaled by its own gamma
        # n, c
        y = y.movedim(channel_dim, -1).flatten(0, -2)
        assert torch.equal(y, model.gamma.detach().expand_as(y))
