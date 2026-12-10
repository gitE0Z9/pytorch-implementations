import pytest
import torch

from ..models.hourglass.model import StackedHourglass
from ..models.hourglass.network import AuxiliaryHead, Hourglass2d

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 224
JOINT_SIZE = 8
OUTPUT_SIZE = JOINT_SIZE * 2
HIDDEN_DIM = 8
FEATURE_MAP_SIZE = 7


class TestNetwork:
    def test_hourglass_2d_forward_shape(self):
        x = torch.rand(BATCH_SIZE, HIDDEN_DIM, IMAGE_SIZE // 4, IMAGE_SIZE // 4)

        model = Hourglass2d(HIDDEN_DIM, 4)

        y = model(x)

        assert y.shape == x.shape

    @pytest.mark.parametrize("output_neck", [True, False])
    def test_auxiliary_head_forward_shape(self, output_neck):
        x = torch.rand(BATCH_SIZE, HIDDEN_DIM, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)

        model = AuxiliaryHead(HIDDEN_DIM, OUTPUT_SIZE)

        y = model(x, output_neck=output_neck)

        if output_neck:
            y, neck = y
            assert neck.shape == x.shape

        assert y.shape == (BATCH_SIZE, OUTPUT_SIZE, FEATURE_MAP_SIZE, FEATURE_MAP_SIZE)


class TestModel:
    @pytest.mark.parametrize("num_stack", [1, 2, 4, 8])
    @pytest.mark.parametrize("num_resblock", [1, 2])
    def test_stacked_hourglass_forward_shape(self, num_stack, num_resblock):
        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)

        model = StackedHourglass(
            output_size=OUTPUT_SIZE,
            num_stack=num_stack,
            num_resblock=num_resblock,
        )

        y = model(x)

        assert y.shape == (
            BATCH_SIZE,
            num_stack,
            OUTPUT_SIZE,
            IMAGE_SIZE // 4,
            IMAGE_SIZE // 4,
        )
