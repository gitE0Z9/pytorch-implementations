import pytest
import torch
from torch import nn

from ..models.stn.model import SpatialTransformNetwork
from ..models.stn.network import SpatialTransform2d, SpatialTransform3d
from torchvision.models.resnet import resnet18

BATCH_SIZE = 2
INPUT_CHANNEL = 3
OUTPUT_SIZE = 5


class TestNetwork:
    @pytest.mark.parametrize("input_channel", [64, 32])
    @pytest.mark.parametrize("hidden_dim", [32])
    @pytest.mark.parametrize("num_transformer", [1, 2])
    @pytest.mark.parametrize("image_size", [64, 32])
    def test_spatial_transform_2d_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        num_transformer: int,
        image_size: int,
    ):
        x = torch.randn(BATCH_SIZE, input_channel, image_size, image_size)
        model = SpatialTransform2d(
            nn.Sequential(
                nn.Conv2d(input_channel, hidden_dim, 3, padding=1),
                nn.ReLU(True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.ReLU(True),
                nn.MaxPool2d(2, 2),
            ),
            hidden_dim,
            num_transformer,
        )
        y = model(x)

        assert len(y) == num_transformer
        for transformed in y:
            assert transformed.shape == x.shape

    @pytest.mark.parametrize("input_channel", [64, 32])
    @pytest.mark.parametrize("hidden_dim", [32])
    @pytest.mark.parametrize("num_transformer", [1, 2])
    @pytest.mark.parametrize("grid_size", [64, 32])
    def test_spatial_transform_3d_forward_shape(
        self,
        input_channel: int,
        hidden_dim: int,
        num_transformer: int,
        grid_size: int,
    ):
        x = torch.randn(BATCH_SIZE, input_channel, grid_size, grid_size, grid_size)
        model = SpatialTransform3d(input_channel, hidden_dim, num_transformer)
        y = model(x)

        assert len(y) == num_transformer
        for transformed in y:
            assert transformed.shape == x.shape


class TestModel:
    @pytest.mark.parametrize("hidden_dim", [32])
    @pytest.mark.parametrize("image_size", [64, 32])
    @pytest.mark.parametrize("num_transformer", [1, 2])
    def test_spatial_transform_network_forward_shape(
        self,
        hidden_dim: int,
        image_size: int,
        num_transformer: int,
    ):
        x = torch.randn(BATCH_SIZE, 3, image_size, image_size)
        backbone = resnet18()
        model = SpatialTransformNetwork(
            backbone=nn.Sequential(
                backbone.conv1,
                backbone.bn1,
                backbone.relu,
                backbone.maxpool,
                backbone.layer1,
                backbone.layer2,
                backbone.layer3,
                backbone.layer4,
            ),
            input_channel=INPUT_CHANNEL,
            feature_dim=512,
            hidden_dim=hidden_dim,
            output_size=OUTPUT_SIZE,
            num_transformer=num_transformer,
        )
        y = model(x)

        assert y.shape == (BATCH_SIZE, OUTPUT_SIZE)
