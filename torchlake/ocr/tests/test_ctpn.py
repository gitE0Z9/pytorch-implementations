import torch

from ..models.ctpn.model import CTPN
from ..models.ctpn.loss import CTPNLoss
from torchlake.object_detection.constants.schema import DetectorContext
from torchlake.common.models import VGGFeatureExtractor

BATCH_SIZE = 1
INPUT_CHANNEL = 3
IMAGE_SIZE = 224

CONTEXT = DetectorContext(
    detector_name="ctpn",
    dataset="coco-text",
    device="cpu",
    num_classes=1,
    num_anchors=10,
)

OUTPUT_SIZE = CONTEXT.num_anchors * (1 + 2 + 1)


class TestModel:
    def test_ctpn_forward_shape(self):
        backbone = VGGFeatureExtractor("vgg16", "relu", trainable=False)
        backbone.fix_target_layers(["5_3"])
        model = CTPN(
            backbone,
            hidden_dim_16x=backbone.hidden_dim_16x,
            context=CONTEXT,
        )

        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        y = model(x)

        assert y.shape == torch.Size(
            (BATCH_SIZE, OUTPUT_SIZE, IMAGE_SIZE // 16, IMAGE_SIZE // 16)
        )


class TestLoss:
    def test_ctpn_loss_forward_shape(self):
        backbone = VGGFeatureExtractor("vgg16", "relu", trainable=False)
        backbone.fix_target_layers(["5_3"])
        model = CTPN(
            backbone,
            hidden_dim_16x=backbone.hidden_dim_16x,
            context=CONTEXT,
        )

        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        y = torch.randint()
        output = model(x)

        criterion = CTPNLoss()
        loss = criterion(output, y)

        assert loss.isnan().any()
