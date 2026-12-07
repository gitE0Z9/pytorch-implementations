import torch
import torch.nn.functional as F
from torch import nn


class ViT22BLayer(nn.Module):

    def __init__(self, embed_dim: int, num_head: int, hidden_dim: int):
        """Encoder layer of ViT-22B [2302.05442]

        Args:
            embed_dim (int): embedding dimension.
            num_head (int): number of attention heads.
            hidden_dim (int): hidden dimension of the MLP.
        """
        super().__init__()
        assert embed_dim % num_head == 0, "embed_dim must be divisible by num_head"
        self.embed_dim = embed_dim
        self.num_head = num_head
        self.hidden_dim = hidden_dim
        head_dim = embed_dim // num_head

        # layernorm without bias and centering, i.e. rmsnorm
        self.norm = nn.RMSNorm(embed_dim)
        self.in_proj = nn.Linear(embed_dim, hidden_dim)
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=False)
        self.norm_q = nn.RMSNorm(head_dim)
        self.norm_k = nn.RMSNorm(head_dim)
        # fused attention-out and mlp-out projection
        self.out_proj = nn.Linear(embed_dim + hidden_dim, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x)
        # b, s, h
        h = self.in_proj(y)
        # 3 x (b, s, d)
        q, k, v = self.qkv(y).chunk(3, dim=-1)

        # b, s, nh, d // nh
        q = q.unflatten(-1, (self.num_head, -1))
        k = k.unflatten(-1, (self.num_head, -1))
        v = v.unflatten(-1, (self.num_head, -1))
        q, k = self.norm_q(q), self.norm_k(k)

        # b, s, d
        a = (
            # scaled_dot_product_attention requires (..., s, d)
            F.scaled_dot_product_attention(
                q.transpose(1, 2),
                k.transpose(1, 2),
                v.transpose(1, 2),
            )
            .transpose(1, 2)
            .flatten(2)
        )

        # parallel attention and mlp
        return x + self.out_proj(torch.cat([a, F.gelu(h)], -1))
