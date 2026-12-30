import torch
from torch.testing import assert_close

from ..configs.schema import InferenceCfg
from ..constants.schema import DetectorContext
from ..models.yolov1.decode import YOLOv1Decoder

NUM_CLASS = 2
NUM_ANCHOR = 2
INFERENCE_CFG = InferenceCfg(
    method="torchvision", conf_threshold=0.3, nms_threshold=0.5
)
DETECTOR_CONTEXT = DetectorContext(
    detector_name="yolov1",
    dataset="voc",
    device="cpu",
    num_classes=NUM_CLASS,
    num_anchors=NUM_ANCHOR,
)


class TestDecode:
    def test_yolov1_decoder_decode(self):
        decoder = YOLOv1Decoder(DETECTOR_CONTEXT)

        # 1 x 2 grid, every box at the cell center with half image size
        # channels: (x, y, w, h, conf) * 2 boxes + 2 classes
        feature_map = (
            torch.Tensor([0.5, 0.5, 0.5, 0.5, 0.8, 0.5, 0.5, 0.5, 0.5, 0.6, 0.2, 0.8])
            .view(1, 12, 1, 1)
            .repeat(1, 1, 1, 2)
        )

        output = decoder.decode(feature_map, (224, 224))

        # order is (box, grid_y, grid_x), in format of (x, y, w, h, conf, class prob)
        expected = torch.Tensor(
            [
                [
                    [0, 56, 112, 112, 0.8, 0.2, 0.8],
                    [112, 56, 112, 112, 0.8, 0.2, 0.8],
                    [0, 56, 112, 112, 0.6, 0.2, 0.8],
                    [112, 56, 112, 112, 0.6, 0.2, 0.8],
                ]
            ]
        )

        assert_close(output, expected)

    def test_yolov1_decoder_post_process(self):
        decoder = YOLOv1Decoder(DETECTOR_CONTEXT)

        decoded = torch.Tensor(
            [
                # this batch has same position and same class
                [
                    [0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 0.7],
                    [0.5, 0.5, 0.5, 0.5, 0.8, 0.2, 0.8],
                ],
                # this batch has same position and diff class
                [
                    [0.5, 0.5, 0.5, 0.5, 0.5, 0.7, 0.3],
                    [0.5, 0.5, 0.5, 0.5, 0.8, 0.2, 0.8],
                ],
            ],
        )

        output = decoder.post_process(decoded, INFERENCE_CFG)

        # class prob is multiplied by conf
        expected = [
            torch.Tensor(
                [
                    [0.5, 0.5, 0.5, 0.5, 0.8, 0.16, 0.64],
                ]
            ),
            torch.Tensor(
                [
                    [0.5, 0.5, 0.5, 0.5, 0.5, 0.35, 0.15],
                    [0.5, 0.5, 0.5, 0.5, 0.8, 0.16, 0.64],
                ]
            ),
        ]

        assert_close(output, expected)
