import torch
import torch.nn.functional as F
from torch import nn
from torchlake.common.models import ResBlock
from torchlake.image_classification.models.resnet import BottleNeck


class Hourglass2d(nn.Module):

    def __init__(
        self,
        hidden_dim: int,
        num_nested: int,
        num_resblock: int = 1,
    ):
        super().__init__()
        self.layers = nn.Sequential(
            nn.MaxPool2d(2, 2),
            *[
                ResBlock(
                    hidden_dim,
                    hidden_dim,
                    block=BottleNeck(hidden_dim, hidden_dim // 2, expansion_factor=2),
                )
                for _ in range(2 * num_resblock + (num_nested <= 1))
            ],
        )
        if num_nested > 1:
            self.layers.insert(
                1 + num_resblock,
                Hourglass2d(hidden_dim, num_nested - 1),
            )

        self.shortcut = nn.Sequential(
            *[
                ResBlock(
                    hidden_dim,
                    hidden_dim,
                    block=BottleNeck(hidden_dim, hidden_dim // 2, expansion_factor=2),
                )
                for _ in range(num_resblock)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.layers(x)
        y = F.interpolate(y, size=x.shape[-2:], mode="nearest")

        return y + self.shortcut(x)


class AuxiliaryHead(nn.Module):
    def __init__(
        self,
        input_channel: int = 256,
        output_size: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv2d(input_channel, input_channel, 1)
        self.output = nn.Conv2d(input_channel, output_size, 1)

        self.conv_neck = nn.Conv2d(input_channel, input_channel, 1)
        self.output_neck = nn.Conv2d(output_size, input_channel, 1)

    def forward(
        self,
        x: torch.Tensor,
        output_neck: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | torch.Tensor:
        z = self.conv(x)
        y = self.output(z)

        if output_neck:
            return y, self.conv_neck(z) + self.output_neck(y)

        return y
