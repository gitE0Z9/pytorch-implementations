import pytest
import torch

from ..constants.schema import DetectorContext
from ..metrics.map import MeanAveragePrecision

CLASS_NAMES = ["a", "b", "c"]


def build_metric(detector_name: str) -> MeanAveragePrecision:
    context = DetectorContext(
        detector_name=detector_name,
        dataset="VOC",
        device="cpu",
        num_classes=3,
        num_anchors=5,
    )
    return MeanAveragePrecision(context, CLASS_NAMES)


class TestMeanAveragePrecision:
    @pytest.mark.parametrize(
        "detector_name,box_dim,class_index,expected",
        [
            ("yolov2", 5, 0, ["a"]),
            ("yolov2", 5, 1, ["b"]),
            ("yolov2", 5, 2, ["c"]),
            ("ssd", 4, 0, ["a"]),
            ("ssd", 4, 1, ["b"]),
            ("ssd", 4, 2, ["c"]),
        ],
    )
    def test_update_class(
        self, detector_name: str, box_dim: int, class_index: int, expected: list[str]
    ):
        detection = torch.zeros(1, box_dim + 3)
        detection[0, 2:4] = 10
        detection[0, box_dim + class_index] = 0.9
        label = torch.tensor([[0, 0, 10, 10, float(class_index)]])

        metric = build_metric(detector_name)
        metric.update([detection], [label])

        # classes without boxes are not recorded
        assert list(metric.ap_table) == expected
        iou, score, num_gt = metric.ap_table[expected[0]][0]
        assert iou.tolist() == pytest.approx([1])
        assert score.tolist() == pytest.approx([0.9])
        assert num_gt == 1

    def test_update_missed_and_false_positive(self):
        # gt of class a is missed, detection of class c is false positive
        detection = torch.tensor([[0, 0, 10, 10, 1, 0, 0, 0.8]])
        label = torch.tensor([[0, 0, 10, 10, 0.0]])

        metric = build_metric("yolov2")
        metric.update([detection], [label])

        assert metric.ap_table["a"] == [(None, None, 1)]
        assert "b" not in metric.ap_table
        assert metric.ap_table["c"][0][2] == 0
