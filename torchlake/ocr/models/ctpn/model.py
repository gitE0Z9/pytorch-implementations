import torch
import torch.nn.functional as F
from torch import nn

from torchlake.common.models.feature_extractor_base import ExtractorBase
from torchlake.common.models.model_base import ModelBase
from torchlake.common.schemas.nlp import NLPContext
from torchlake.object_detection.constants.schema import DetectorContext
from torchlake.sequence_data.models.lstm.model import LSTMDiscriminator


class CTPN(ModelBase):
    def __init__(
        self,
        backbone: ExtractorBase,
        hidden_dim_16x: int,
        context: DetectorContext,
    ):
        self.hidden_dim_16x = hidden_dim_16x
        self.context = context
        super().__init__(
            3,
            # 1 is logit, 2 is top and bottom coord, 1 is side refinement
            self.context.num_anchors * (1 + 2 + 1),
            foot_kwargs={
                "backbone": backbone,
            },
        )

    def build_foot(self, _, **kwargs):
        self.foot = kwargs.pop("backbone")

    def build_blocks(self, **kwargs):
        self.blocks = nn.Sequential(
            LSTMDiscriminator(
                0,
                self.hidden_dim_16x * 9,
                128,
                512,
                num_layers=1,
                bidirectional=True,
                enable_embed=False,
                output_sequence=True,
                context=NLPContext(
                    device=self.context.device,
                    padding_idx=None,
                ),
            ),
        )

    def build_head(self, output_size, **kwargs):
        self.head = nn.Sequential(
            nn.ReLU(),
            nn.Linear(512, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y: torch.Tensor

        y = self.foot(x).pop()
        b, c, h, w = y.shape
        y = (
            # b, 9*c, h*w
            F.unfold(y, 3, padding=1)
            .transpose(1, 2)
            .view(b, h, w, 9 * c)
            # b*h, w, 9*c
            .view(-1, w, 9 * c)
        )
        # b*h, w, h
        y = self.blocks(y)
        # b*h, w, o
        y = self.head(y)
        _, w, c = y.shape

        return y.view(b, h, w, c).permute(0, 3, 1, 2)
