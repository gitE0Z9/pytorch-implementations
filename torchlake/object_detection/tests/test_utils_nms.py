import math

import pytest
import torch
from torch.testing import assert_close

from ..configs.schema import InferenceCfg, PostProcessParameter
from ..constants.schema import DetectorContext
from ..mixins.decode_yolo import YOLODecodeMixin
from ..utils.nms import select_best_index


class TestNMS:
    def test_overlap(self):
        x = torch.Tensor([[0.25, 0.25, 0.5, 0.5, 1], [0.25, 0.25, 0.5, 0.5, 0.9]])
        cfg = InferenceCfg(method="torchvision", conf_threshold=0.3, nms_threshold=0.5)

        indices = select_best_index(x[:, :4], x[:, 4], cfg)

        assert len(indices) == 1
        assert_close(indices, torch.LongTensor([0]))

    def test_non_overlap(self):
        x = torch.Tensor([[0.25, 0.25, 0.5, 0.5, 1], [0.75, 0.75, 0.5, 0.5, 0.9]])
        cfg = InferenceCfg(method="torchvision", conf_threshold=0.3, nms_threshold=0.5)

        indices = select_best_index(x[:, :4], x[:, 4], cfg)

        assert len(indices) == 2
        assert_close(indices, torch.LongTensor([0, 1]))

    def test_conf_lower(self):
        x = torch.Tensor([[0.25, 0.25, 0.5, 0.5, 1], [0.75, 0.75, 0.5, 0.5, 0.1]])
        cfg = InferenceCfg(method="torchvision", conf_threshold=0.3, nms_threshold=0.5)

        indices = select_best_index(x[:, :4], x[:, 4], cfg)

        assert len(indices) == 1
        assert_close(indices, torch.LongTensor([0]))

    def test_iou_half(self):
        x = torch.Tensor([[0.25, 0.25, 0.5, 0.5, 1], [0.4, 0.25, 0.5, 0.5, 0.9]])
        cfg = InferenceCfg(method="torchvision", conf_threshold=0.3, nms_threshold=0.5)

        indices = select_best_index(x[:, :4], x[:, 4], cfg)

        assert len(indices) == 1
        assert_close(indices, torch.LongTensor([0]))

    @pytest.mark.parametrize(
        "method,boxes,scores,expected",
        [
            [method, boxes, scores, expected]
            for method in [
                "greedy",
                "diou",
                "confluence_nms",
                "confluence",
                "fast",
                "torchvision",
            ]
            for boxes, scores, expected in [
                # [[], [], []],
                [[[50, 50, 10, 10]], [0.9], [0]],
                [[[50, 50, 10, 10], [200, 200, 10, 10]], [0.8, 0.9], [1, 0]],
                [[[50, 50, 10, 10], [50, 50, 10, 10]], [0.9, 0.8], [0]],
                [[[50, 50, 10, 10], [50, 50, 10, 10]], [0.8, 0.9], [1]],
                [[[50, 50, 10, 10], [200, 200, 10, 10]], [0.9, 0.1], [0]],
            ]
        ],
    )
    def test_select_best_index(self, method, boxes, scores, expected):
        cfg = InferenceCfg(method=method, conf_threshold=0.3, nms_threshold=0.5)

        indices = select_best_index(
            torch.tensor(boxes).float().view(-1, 4), torch.tensor(scores), cfg
        )

        assert_close(indices, torch.LongTensor(expected))

    def test_diou_nms_concentric(self):
        # same center, so diou equals iou 0.25, the corners are 35 pixels apart
        boxes = torch.Tensor([[0, 0, 100, 100], [25, 25, 50, 50]])
        scores = torch.tensor([0.9, 0.8])
        cfg = InferenceCfg(method="diou", conf_threshold=0.1, nms_threshold=0.22)

        indices = select_best_index(boxes, scores, cfg)

        assert_close(indices, torch.LongTensor([0]))

    @pytest.mark.parametrize(
        "method,expected",
        [
            # the highest score
            ["confluence_nms", [0, 3]],
            # the middle of the cluster, a box without neighbors goes first
            ["confluence", [3, 1]],
        ],
    )
    def test_confluence_selection(self, method: str, expected: list[int]):
        boxes = torch.Tensor(
            [[0, 0, 100, 100], [10, 0, 100, 100], [20, 0, 100, 100], [500, 0, 50, 50]]
        )
        scores = torch.tensor([0.82, 0.8, 0.78, 0.5])
        cfg = InferenceCfg(method=method, conf_threshold=0.1, nms_threshold=0.5)

        indices = select_best_index(boxes, scores, cfg)

        assert_close(indices, torch.LongTensor(expected))

    @pytest.mark.parametrize("method", ["confluence_nms", "confluence"])
    def test_confluence_gaussian_score(self, method: str):
        # proximity of the first two boxes is 2 * 10 / 110, the last one is far away
        boxes = torch.Tensor([[0, 0, 100, 100], [10, 0, 100, 100], [500, 0, 50, 50]])
        scores = torch.tensor([0.9, 0.8, 0.7])
        cfg = InferenceCfg(
            method=method,
            conf_threshold=0.05,
            nms_threshold=0.5,
            postprocess_parameter=PostProcessParameter(gaussian=True, sigma=0.5),
        )

        indices, decayed_scores = select_best_index(boxes, scores, cfg)

        decay = math.exp(-((1 - 20 / 110) ** 2) / 0.5)
        expected = torch.tensor([0.9, 0.8 * decay, 0.7])
        assert_close(indices.sort().values, torch.LongTensor([0, 1, 2]))
        assert_close(decayed_scores, expected[indices])

    def test_soft_nms_score(self):
        # the second box is the same as the first one
        boxes = torch.Tensor([[50, 50, 10, 10], [50, 50, 10, 10], [200, 200, 10, 10]])
        scores = torch.tensor([0.9, 0.8, 0.7])
        cfg = InferenceCfg(method="soft", conf_threshold=0.05, nms_threshold=0.5)

        indices, soft_scores = select_best_index(boxes, scores, cfg)

        assert_close(indices, torch.LongTensor([0, 2, 1]))
        assert_close(soft_scores, torch.tensor([0.9, 0.7, 0.8 * math.exp(-2)]))


class TestPostProcess:
    def test_yolo_soft_nms_keep_class(self):
        # x, y, w, h, objectness, class probs, the decayed box still predicts class 0
        decoded = torch.tensor(
            [[[50, 50, 10, 10, 1, 0.9, 0.1], [50, 50, 10, 10, 1, 0.8, 0.6]]]
        )
        cfg = InferenceCfg(method="soft", conf_threshold=0.05, nms_threshold=0.5)

        decoder = YOLODecodeMixin()
        decoder.context = DetectorContext(
            detector_name="yolov2",
            dataset="VOC",
            device="cpu",
            num_classes=2,
            num_anchors=1,
        )

        detections = decoder.post_process(decoded, cfg)[0]

        decay = math.exp(-2)
        assert_close(
            detections[:, 5:], torch.tensor([[0.9, 0.1], [0.8 * decay, 0.6 * decay]])
        )
