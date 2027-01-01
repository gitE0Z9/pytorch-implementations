import pytest
import torch

from torchlake.common.models import ResBlock

from ..models.a2net.model import A2Net
from ..models.a2net.network import DoubleAttention2d

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
OUTPUT_SIZE = 5
FEATURE_MAP_SIZE = 13


class TestNetwork:
    @pytest.mark.parametrize(
        "input_channel,attention_dim,num_vector",
        [
            [512, 128, 128],
            [256, 32, 64],
        ],
    )
    def test_double_attention_2d_forward_shape(
        self,
        input_channel: int,
        attention_dim: int,
        num_vector: int,
    ):
        x = torch.randn(BATCH_SIZE, input_channel, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = DoubleAttention2d(input_channel, attention_dim, num_vector)
        y = model(x)

        assert y.shape == x.shape

    def test_double_attention_2d_block_init_identity(self):
        x = torch.randn(BATCH_SIZE, 256, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)
        model = ResBlock(256, 256, DoubleAttention2d(256, 64, 64), activation=None)
        y = model(x)

        torch.testing.assert_close(y, x)


class TestModel:
    @pytest.mark.parametrize("key", [50, 101])
    def test_a2net_forward_shape(self, key: int):
        x = torch.randn(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        model = A2Net(INPUT_CHANNEL, OUTPUT_SIZE, key=key)
        y = model(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))

    @pytest.mark.parametrize(
        "positions,expected_num_blocks",
        [
            [None, (3, 6, 9, 3)],
            [{0: (0,), 3: (0, 2)}, (4, 4, 6, 5)],
        ],
    )
    def test_a2net_insert_positions(
        self,
        positions: dict[int, tuple[int]] | None,
        expected_num_blocks: tuple[int],
    ):
        model = A2Net(INPUT_CHANNEL, OUTPUT_SIZE, positions=positions)

        assert tuple(len(stage) for stage in model.blocks) == expected_num_blocks
