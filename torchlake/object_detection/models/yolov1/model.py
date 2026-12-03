from typing import Literal

import torch
import torch.nn as nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.models.feature_extractor_base import ExtractorBase
from torchlake.common.models.flatten import FlattenFeature
from torchlake.common.models.model_base import ModelBase

from ...constants.schema import DetectorContext


class YOLOV1(ModelBase):
    def __init__(
        self,
        backbone: ExtractorBase,
        context: DetectorContext,
        dropout_prob: float = 0.5,
        head_type: Literal["fc", "conv"] = "fc",
    ):
        """mimic original design of YOLOV1 in paper [1506.02640]

        Args:
            backbone (ExtractorBase): feature extractor, last feature map is expected to be 14x14, e.g. 448x448 input with stride 32
            context (DetectorContext): detector context, num_anchors is number of boxes per cell since yolov1 is anchor free
            dropout_prob (float, optional): dropout prob before the head. Defaults to 0.5.
            head_type (Literal["fc", "conv"], optional): "fc" is the paper's fully connected head, "conv" is a lighter 1x1 convolution head. Defaults to "fc".
        """
        self.dropout_prob = dropout_prob
        self.head_type = head_type
        self.context = context
        super().__init__(
            3,
            context.num_anchors * 5 + context.num_classes,
            foot_kwargs={
                "backbone": backbone,
            },
        )
        self.init_weight()

    @property
    def feature_dim(self) -> int:
        if self.head_type == "fc":
            return 256 * 7 * 7
        elif self.head_type == "conv":
            return 256
        else:
            raise ValueError(f"unknown head_type: {self.head_type}")

    def init_weight(self):
        # paper only says the added layers use "randomly initialized weights", follow darknet instead
        # convolutional layer: N(0, 2 / fan_in), no bias due to batchnorm
        # https://github.com/pjreddie/darknet/blob/f6afaabcdf85f77e7aff2ec55c020c0e297c77f9/src/convolutional_layer.c#L205-L209
        for layer in self.neck[:4]:
            nn.init.kaiming_normal_(layer[0].weight, nonlinearity="relu")

        # local layer and connected layer: U(-sqrt(2 / fan_in), sqrt(2 / fan_in)), zero bias
        # https://github.com/pjreddie/darknet/blob/f6afaabcdf85f77e7aff2ec55c020c0e297c77f9/src/local_layer.c#L57-L58
        # https://github.com/pjreddie/darknet/blob/f6afaabcdf85f77e7aff2ec55c020c0e297c77f9/src/connected_layer.c#L46-L53
        for layer in (self.neck[4][0], *self.head.modules()):
            if isinstance(layer, (nn.Conv2d, nn.Linear)):
                bound = (2 / layer.weight[0].numel()) ** 0.5
                nn.init.uniform_(layer.weight, -bound, bound)
                nn.init.zeros_(layer.bias)

    def build_foot(self, _, **kwargs):
        self.foot: ExtractorBase = kwargs.pop("backbone")

    def build_neck(self):
        self.neck = nn.Sequential(
            Conv2dNormActivation(
                self.foot.feature_dims[-1],
                1024,
                3,
                activation_layer=lambda: nn.LeakyReLU(0.1),
                inplace=None,
            ),
            Conv2dNormActivation(
                1024,
                1024,
                3,
                stride=2,
                activation_layer=lambda: nn.LeakyReLU(0.1),
                inplace=None,
            ),
            Conv2dNormActivation(
                1024,
                1024,
                3,
                activation_layer=lambda: nn.LeakyReLU(0.1),
                inplace=None,
            ),
            Conv2dNormActivation(
                1024,
                1024,
                3,
                activation_layer=lambda: nn.LeakyReLU(0.1),
                inplace=None,
            ),
            # darknet's [local] layer (unshared weights, no batchnorm)
            # the paper's first fc layer (4096)
            # https://github.com/pjreddie/darknet/blob/f6afaabcdf85f77e7aff2ec55c020c0e297c77f9/cfg/yolov1.cfg#L233-L241
            Conv2dNormActivation(
                1024,
                256,
                3,
                norm_layer=None,
                activation_layer=lambda: nn.LeakyReLU(0.1),
                inplace=None,
            ),
            nn.Dropout(self.dropout_prob),
        )

    def build_head(self, output_size: int, **kwargs):
        if self.head_type == "fc":
            # the paper's second fc layer, linear activation
            self.head = nn.Sequential(
                FlattenFeature(reduction=None),
                nn.Linear(self.feature_dim, output_size * 7 * 7),
                nn.Unflatten(-1, (output_size, 7, 7)),
            )
        elif self.head_type == "conv":
            self.head = nn.Conv2d(self.feature_dim, output_size, 1)
        else:
            raise ValueError(f"unknown head_type: {self.head_type}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.foot(x).pop()
        y = self.neck(y)

        return self.head(y)
