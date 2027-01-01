import torch
from torch import nn

from torchlake.common.models import ConvBNReLU


class DoubleAttention2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        num_vector: int,
    ):
        """double attention block in paper [1810.11579], the residual branch, wrap with an identity ResBlock
        gather: global descriptors G = A softmax(B)^T, softmax of B over space
        distribute: Z = G softmax(V), softmax of V over descriptors
        then 1x1 conv back to input channel

        Args:
            input_channel (int): input channel size
            hidden_dim (int): channel m of features A and global descriptors
            num_vector (int): number n of attention maps B and attention vectors V
        """
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_vector = num_vector
        self.qkv = nn.Conv2d(input_channel, hidden_dim + 2 * num_vector, 1)
        # paper: conv only before the residual add, bn with zero gamma added here so the block starts as identity,
        # like the residual branch of the other units
        # A trick from "training imagenet in 1 hour" and used by non-local network too, opus probably takes this as an inheritance
        self.o = ConvBNReLU(hidden_dim, input_channel, 1, activation=None)
        nn.init.zeros_(self.o.bn.weight)
        nn.init.zeros_(self.o.bn.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        # b, d1, h*w # b, d2, h*w # b, d2, h*w
        q, k, v = (
            self.qkv(x)
            .flatten(2)
            .split((self.hidden_dim, self.num_vector, self.num_vector), 1)
        )

        # b, d1, d2
        y = torch.einsum("bml,bnl->bmn", q, k.softmax(-1))
        # b, d1, h*w
        y = torch.einsum("bmn,bnl->bml", y, v.softmax(1))

        return self.o(y.unflatten(-1, (h, w)))
