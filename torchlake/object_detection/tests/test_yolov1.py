import random

import pytest
import torch

from torchlake.image_classification.models.extraction import ExtractionFeatureExtractor

from ..constants.schema import DetectorContext
from ..models.yolov1.loss import YOLOv1Loss
from ..models.yolov1.model import YOLOV1

BATCH_SIZE = 2
INPUT_CHANNEL = 3
IMAGE_SIZE = 448
GRID_SIZE = 7
MAX_OBJECT_SIZE = 10
NUM_CLASS = 20

CONTEXT = DetectorContext(
    detector_name="yolov1",
    dataset="voc",
    device="cpu",
    num_classes=NUM_CLASS,
    num_anchors=2,
    anchors_path="",
)

OUTPUT_SIZE = CONTEXT.num_classes + CONTEXT.num_anchors * 5


class TestModel:
    @pytest.mark.parametrize("head_type", ["fc", "conv"])
    def test_yolov1_forward_shape(self, head_type: str):
        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        backbone = ExtractionFeatureExtractor("block", trainable=False)
        backbone.fix_target_layers(["3_1"])

        model = YOLOV1(backbone, CONTEXT, head_type=head_type)

        output: torch.Tensor = model(x)
        assert output.shape == (BATCH_SIZE, OUTPUT_SIZE, GRID_SIZE, GRID_SIZE)


class TestLoss:
    def setup_method(self):
        self.x = torch.rand(
            BATCH_SIZE,
            OUTPUT_SIZE,
            GRID_SIZE,
            GRID_SIZE,
        ).requires_grad_()
        self.y = [
            [
                [
                    random.random(),
                    random.random(),
                    random.random(),
                    random.random(),
                    random.randrange(0, NUM_CLASS),
                ]
                for _ in range(random.randint(1, MAX_OBJECT_SIZE))
            ]
            for _ in range(BATCH_SIZE)
        ]

    def test_yolo_v1_loss_forward(self):
        criterion = YOLOv1Loss(CONTEXT)

        loss = criterion(self.x, self.y)
        assert not torch.isnan(loss)

    def test_yolo_v1_loss_backward(self):
        criterion = YOLOv1Loss(CONTEXT)

        loss = criterion(self.x, self.y)
        loss.backward()
