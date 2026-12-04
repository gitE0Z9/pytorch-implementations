import torch
from torch import nn

from torchlake.common.utils.numerical import make_divisible

from ..resnet.network import BottleNeck


class AttentionAugmentedConv2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        kernel: int,
        feature_map_size: tuple[int, int],
        stride: int = 1,
        key_ratio: float = 0.2,
        value_ratio: float = 0.1,
        num_head: int = 8,
    ):
        """attention augmented convolution in paper [1904.09925]
        concat conv feature maps with multi-head self-attention feature maps using 2d relative position logits

        Args:
            input_channel (int): input channel size
            output_channel (int): output channel size, F_out
            kernel (int): kernel size of the conv branch
            feature_map_size (tuple[int, int]): height and width of the attention input, relative embeddings are sized by it
            stride (int, optional): stride, attention input is downsampled by average pooling. Defaults to 1.
            key_ratio (float, optional): kappa, depth of keys d_k = kappa * F_out. Defaults to 0.2.
            value_ratio (float, optional): upsilon, depth of values d_v = upsilon * F_out, i.e. attentional channels. Defaults to 0.1.
            num_head (int, optional): number of heads. Defaults to 8.
        """
        super().__init__()
        self.feature_map_size = tuple(feature_map_size)
        self.num_head = num_head
        # paper doesn't say how d_k and d_v are rounded to be divisible by heads
        self.key_dim = make_divisible(key_ratio * output_channel, num_head)
        self.value_dim = make_divisible(value_ratio * output_channel, num_head)
        assert (
            self.value_dim < output_channel
        ), "attentional channels must be fewer than output channels"
        h, w = self.feature_map_size
        head_key_dim = self.key_dim // num_head

        self.conv = nn.Conv2d(
            input_channel,
            output_channel - self.value_dim,
            kernel,
            stride,
            padding=kernel // 2,
            bias=False,
        )
        self.pool = (
            nn.AvgPool2d(stride, stride, ceil_mode=True)
            if stride > 1
            else nn.Identity()
        )
        self.qkv = nn.Conv2d(input_channel, 2 * self.key_dim + self.value_dim, 1)
        # W^O, mixes heads
        self.proj = nn.Conv2d(self.value_dim, self.value_dim, 1)

        # learned embeddings of relative distance from -(L-1) to L-1, shared across heads
        # paper: appendix code uses random_normal_initializer(dkh**-0.5), which sets the mean, stddev is meant
        self.rel_h = nn.Parameter(
            torch.randn(2 * h - 1, head_key_dim) * head_key_dim**-0.5
        )
        self.rel_w = nn.Parameter(
            torch.randn(2 * w - 1, head_key_dim) * head_key_dim**-0.5
        )
        # index of key position - query position, shifted to non-negative
        self.register_buffer(
            "index_h",
            torch.arange(h)[None, :] - torch.arange(h)[:, None] + h - 1,
            persistent=False,
        )
        self.register_buffer(
            "index_w",
            torch.arange(w)[None, :] - torch.arange(w)[:, None] + w - 1,
            persistent=False,
        )

    def get_attention_output(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(x)
        b, _, h, w = x.shape
        assert (
            h,
            w,
        ) == self.feature_map_size, (
            f"expect feature map size {self.feature_map_size}, got {(h, w)}"
        )

        q, k, v = self.qkv(x).split([self.key_dim, self.key_dim, self.value_dim], 1)
        # b, head, d, h, w
        q = q.view(b, self.num_head, -1, h, w)
        k = k.view(b, self.num_head, -1, h, w)
        v = v.view(b, self.num_head, -1, h * w)
        q = q * q.size(2) ** -0.5

        # b, head, h, w, h, w
        logits = torch.einsum("bndyx,bndYX->bnyxYX", q, k)
        # S_H^rel + S_W^rel, q^T r^H and q^T r^W
        logits = (
            logits
            + torch.einsum("bndyx,yYd->bnyxY", q, self.rel_h[self.index_h])[..., None]
            + torch.einsum("bndyx,xXd->bnyxX", q, self.rel_w[self.index_w])[
                ..., None, :
            ]
        )
        a = logits.view(b, self.num_head, h, w, h * w).softmax(-1)

        # b, head, d, h, w
        y = torch.einsum("bnyxj,bndj->bndyx", a, v)

        return self.proj(y.reshape(b, -1, h, w))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.conv(x), self.get_attention_output(x)], 1)


class AABottleNeck(BottleNeck):
    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        feature_map_size: tuple[int, int],
        stride: int = 1,
        expansion_factor: int = 4,
        pre_activation: bool = False,
        key_ratio: float = 0.2,
        value_ratio: float = 0.1,
        num_head: int = 8,
    ):
        """bottleneck block with the 3x3 conv augmented by attention in paper [1904.09925]
        kernel: 1x1 -> aa 3x3 -> 1x1
        channel: input_channel -> hidden_dim -> expansion_factor * hidden_dim

        Args:
            input_channel (int): input channel size
            hidden_dim (int): hidden dimension
            feature_map_size (tuple[int, int]): height and width of the output, attention runs at this size
            stride (int, optional): stride of block. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
            pre_activation (bool, optional): put activation before convolution layer in paper[1603.05027v3]. Defaults to False.
            key_ratio (float, optional): kappa, ratio of key depth to output filters. Defaults to 0.2.
            value_ratio (float, optional): upsilon, ratio of attentional channels to output filters. Defaults to 0.1.
            num_head (int, optional): number of heads. Defaults to 8.
        """
        super().__init__(
            input_channel,
            hidden_dim,
            stride,
            expansion_factor,
            pre_activation,
        )
        # paper: stride on 3x3 conv, attention input is downsampled by average pooling in the first augmented stage
        # here stride is on the first 1x1 conv, so attention always runs at the output resolution
        self.layers[1].conv = AttentionAugmentedConv2d(
            hidden_dim,
            hidden_dim,
            3,
            feature_map_size,
            key_ratio=key_ratio,
            value_ratio=value_ratio,
            num_head=num_head,
        )
