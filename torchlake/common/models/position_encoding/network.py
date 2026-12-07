import torch
import torch.nn.functional as F
from torch import nn

from ...utils.numerical import generate_grid


def fourier_encoding_1d(seq_len: int, hidden_dim: int) -> torch.Tensor:
    grid_x, grid_y = generate_grid(hidden_dim, seq_len)

    # (s, h/2): one angle per frequency
    angle = grid_y[:, 0::2] / 10000 ** (grid_x[:, 0::2] / hidden_dim)
    # phases (0, π/2) give (sin θ, cos θ) for each frequency
    y = (angle.unsqueeze(-1) + torch.tensor([0, torch.pi / 2])).sin().flatten(-2)

    # s, h
    return y


class PositionEncoding1d(nn.Module):

    def __init__(
        self,
        seq_len: int | None = None,
        embed_dim: int | None = None,
        trainable: bool = False,
        mode: str = "bilinear",
    ):
        """Position encoding for 1d sequence

        Args:
            seq_len (int | None, optional): sequence length. Defaults to None.
            embed_dim (int | None, optional): embedded dimension. Defaults to None.
            trainable (bool, optional): is encoding parameters fixed size and trainable. Defaults to False.
            mode (str, optional): interpolation mode. Defaults to "bilinear".
        """
        super().__init__()
        self.trainable = trainable
        self.mode = mode

        # 1, s, h
        theta = fourier_encoding_1d(seq_len, embed_dim)[None, ...]
        if trainable:
            self.encoding = nn.Parameter(theta)
        else:
            self.register_buffer("encoding", theta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """generate position encoding

        Args:
            x (torch.Tensor): input tensor, shape is (b, s, d)

        Returns:
            torch.Tensor: position encoding, shape is (1, s, d)
        """
        _, seq_len, _ = x.shape

        if self.encoding.size(1) == seq_len:
            # 1, s, d
            return self.encoding

        # 1, ?, d
        return F.interpolate(
            self.encoding.transpose(-1, -2),
            size=seq_len,
            mode=self.mode,
        ).transpose(-1, -2)


class PositionEncoding2d(nn.Module):

    def __init__(
        self,
        embed_dim: int,
        grid_size: int | tuple[int, int],
        mode: str = "bilinear",
    ):
        """Learnable position encoding on a 2d grid, interpolated when the grid changes

        Args:
            embed_dim (int): embedded dimension.
            grid_size (int | tuple[int, int]): grid size at training resolution.
            mode (str, optional): interpolation mode. Defaults to "bilinear".
        """
        super().__init__()
        h, w = (grid_size, grid_size) if isinstance(grid_size, int) else grid_size
        self.mode = mode
        # 1, d, h, w
        self.encoding = nn.Parameter(torch.empty(1, embed_dim, h, w))
        nn.init.trunc_normal_(self.encoding, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """generate position encoding

        Args:
            x (torch.Tensor): input feature map, shape is (b, d, h, w)

        Returns:
            torch.Tensor: position encoding, shape is (1, d, h, w)
        """
        size = x.shape[-2:]
        if size == self.encoding.shape[-2:]:
            # 1, d, h, w
            return self.encoding

        # 1, d, ?, ?
        return F.interpolate(
            self.encoding,
            size=size,
            mode=self.mode,
            align_corners=False,
        )
