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
        backbone = ExtractionFeatureExtractor("stage", trainable=False)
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

    @pytest.mark.parametrize(
        "boxes,expected",
        [
            # no overlap, the second is closer
            [[[4.0, 4.0, 0.1, 0.1], [2.0, 0.5, 0.1, 0.1]], 1],
            # no overlap, same distance, the second has closer size
            [[[3.0, 0.5, 0.1, 0.1], [3.0, 0.5, 0.2, 0.2]], 1],
            # the first overlaps, though the second has lower rmse
            [[[0.5, 0.5, 0.9, 0.9], [2.0, 0.5, 0.2, 0.2]], 0],
            # both overlap, the second has higher iou
            [[[0.5, 0.5, 0.9, 0.9], [0.5, 0.5, 0.2, 0.2]], 1],
        ],
    )
    def test_yolo_v1_loss_match(self, boxes: list[list[float]], expected: int):
        # xy is offset in cell unit, wh is in image unit
        pred = torch.zeros(1, 2, 5, GRID_SIZE, GRID_SIZE)
        pred[0, :, :4, 3, 3] = torch.tensor(boxes)
        gt = torch.zeros(1, 1, 5 + NUM_CLASS, GRID_SIZE, GRID_SIZE)
        gt[0, 0, :5, 3, 3] = torch.tensor([0.5, 0.5, 0.2, 0.2, 1])

        _, best_box = YOLOv1Loss(CONTEXT).match(pred, gt)

        assert best_box[0, :, 0, 3, 3].nonzero().flatten().tolist() == [expected]

    def test_yolo_v1_loss_backward(self):
        criterion = YOLOv1Loss(CONTEXT)

        loss = criterion(self.x, self.y)
        loss.backward()
