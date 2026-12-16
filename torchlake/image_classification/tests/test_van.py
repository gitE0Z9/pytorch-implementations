import pytest
import torch

from ..models.van.model import VAN
from ..models.van.network import LargeKernelAttention, VANBlock

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 14


class TestNetwork:
    @pytest.mark.parametrize("dim", [32, 64])
    def test_large_kernel_attention_forward_shape(self, dim: int):
        x = torch.randn(BATCH_SIZE, dim, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = LargeKernelAttention(dim)
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, dim, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        )

    @pytest.mark.parametrize("dim,expansion_factor", [[32, 8], [64, 4]])
    def test_van_block_forward_shape(self, dim: int, expansion_factor: float):
        x = torch.randn(BATCH_SIZE, dim, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = VANBlock(dim, expansion_factor=expansion_factor, drop_path=0.1)
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, dim, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        )


class TestModel:
    @pytest.mark.parametrize("key", ["b0", "b1", "b2"])
    def test_van_forward_shape(self, key: str):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = VAN(INPUT_CHANNEL, OUTPUT_SIZE, key=key, drop_path=0.1)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
