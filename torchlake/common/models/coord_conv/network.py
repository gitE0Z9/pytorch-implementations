import torch
from torch import nn


class AddCoords2d(nn.Module):
    def __init__(self, with_r: bool = False):
        """concatenate coordinate channels in paper [1807.03247]
        i and j are normalized to [-1, 1], r is the distance to the center

        Args:
            with_r (bool, optional): add radius channel. Defaults to False.
        """
        super().__init__()
        self.with_r = with_r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape

        # h, w
        i, j = torch.meshgrid(
            torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype),
            torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        # 2 x (h, w)
        coords = [i, j]
        if self.with_r:
            # 3 x (h, w)
            coords.append(torch.hypot(i, j))

        # b, 2 or 3, h, w
        coords = torch.stack(coords).expand(b, -1, -1, -1)

        # b, c + (2 or 3), h, w
        return torch.cat((x, coords), 1)


class CoordConv2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        kernel: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
        with_r: bool = False,
    ):
        """CoordConv layer in paper [1807.03247]

        Args:
            input_channel (int): input channel size, without coordinate channels
            output_channel (int): output channel size
            kernel (int): kernel size
            stride (int, optional): stride. Defaults to 1.
            padding (int, optional): padding. Defaults to 0.
            bias (bool, optional): enable bias. Defaults to True.
            with_r (bool, optional): add radius channel. Defaults to False.
        """
        super().__init__()
        self.layers = nn.Sequential(
            AddCoords2d(with_r),
            nn.Conv2d(
                input_channel + (3 if with_r else 2),
                output_channel,
                kernel,
                stride=stride,
                padding=padding,
                bias=bias,
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
