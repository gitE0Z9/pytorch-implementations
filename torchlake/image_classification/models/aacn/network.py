from math import ceil

import torch
import torch.nn.functional as F
from torch import nn
from torchlake.common.utils.numerical import make_divisible

from ..resnet.network import BottleNeck


class RelativePositionAttention2d(nn.Module):
    def __init__(
        self,
        num_head: int,
        head_key_dim: int,
        feature_map_size: tuple[int, int],
    ):
        """multi-head self attention with 2d relative position logits in paper [1904.09925]
        softmax(q^T k + q^T r^H + q^T r^W) v, q, k, v are projected by the caller

        Args:
            num_head (int): number of heads
            head_key_dim (int): depth of query and key per head, d_k^h
            feature_map_size (tuple[int, int]): height and width of input, relative embeddings are sized by it
        """
        super().__init__()
        self.num_head = num_head
        self.feature_map_size = tuple(feature_map_size)
        h, w = self.feature_map_size

        # learned embeddings of relative distance from -(L-1) to L-1, shared across heads
        # unclipped unlike [1803.02155], so only feature_map_size is accepted
        # paper appendix and botnet official repo pass head_key_dim**-0.5 as mean by mistake, std is used here
        # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L113-L121
        self.rel_h = nn.Parameter(
            torch.randn(2 * h - 1, head_key_dim) * head_key_dim**-0.5
        )
        self.rel_w = nn.Parameter(
            torch.randn(2 * w - 1, head_key_dim) * head_key_dim**-0.5
        )
        # index: key pos - query pos + L - 1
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

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        b, _, h, w = q.shape
        assert (
            h,
            w,
        ) == self.feature_map_size, (
            f"expect feature map size {self.feature_map_size}, got {(h, w)}"
        )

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

        return y.reshape(b, -1, h, w)


class AttentionAugmentedConv2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        kernel: int,
        feature_map_size: tuple[int, int],
        key_ratio: float = 0.2,
        value_ratio: float = 0.1,
        num_head: int = 8,
        downsample: bool = False,
    ):
        """attention augmented convolution in paper [1904.09925]
        concat conv feature maps with multi-head self-attention feature maps using 2d relative position logits

        Args:
            input_channel (int): input channel size
            output_channel (int): output channel size, F_out
            kernel (int): kernel size of the conv branch
            feature_map_size (tuple[int, int]): height and width of input
            key_ratio (float, optional): kappa, depth of keys d_k = kappa * F_out. Defaults to 0.2.
            value_ratio (float, optional): upsilon, depth of values d_v = upsilon * F_out, i.e. attentional channels. Defaults to 0.1.
            num_head (int, optional): number of heads. Defaults to 8.
            downsample (bool, optional): run attention at half resolution, 3x3 average pooling with stride 2 before it and bilinear upsampling after it. Defaults to False.
        """
        super().__init__()
        # paper doesn't say how d_k and d_v are rounded to be divisible by heads
        self.key_dim = make_divisible(key_ratio * output_channel, num_head)
        self.value_dim = make_divisible(value_ratio * output_channel, num_head)
        assert (
            self.value_dim < output_channel
        ), "attentional channels must be fewer than output channels"

        self.conv = nn.Conv2d(
            input_channel,
            output_channel - self.value_dim,
            kernel,
            padding=kernel // 2,
            bias=False,
        )
        self.qkv = nn.Conv2d(input_channel, 2 * self.key_dim + self.value_dim, 1)
        self.attention = RelativePositionAttention2d(
            num_head,
            self.key_dim // num_head,
            (
                tuple(ceil(s / 2) for s in feature_map_size)
                if downsample
                else feature_map_size
            ),
        )
        self.proj = nn.Conv2d(self.value_dim, self.value_dim, 1)
        # paper: padding not stated, SAME inferred from 28x28 stage at H=W=14 in Table 9
        # count_include_pad=False matches tf SAME avg pool
        self.downsample = (
            nn.AvgPool2d(3, 2, padding=1, count_include_pad=False)
            if downsample
            else None
        )

    def get_attention_output(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        if self.downsample is not None:
            x = self.downsample(x)

        q, k, v = self.qkv(x).split([self.key_dim, self.key_dim, self.value_dim], 1)
        y = self.proj(self.attention(q, k, v))

        if self.downsample is not None:
            y = F.interpolate(y, size=size, mode="bilinear", align_corners=False)

        return y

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
        downsample: bool = False,
    ):
        """bottleneck block with the 3x3 conv augmented by attention in paper [1904.09925]
        kernel: 1x1 -> aa 3x3 -> 1x1
        channel: input_channel -> hidden_dim -> expansion_factor * hidden_dim

        Args:
            input_channel (int): input channel size
            hidden_dim (int): hidden dimension
            feature_map_size (tuple[int, int]): height and width of the output
            stride (int, optional): stride of block. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
            pre_activation (bool, optional): put activation before convolution layer in paper[1603.05027v3]. Defaults to False.
            key_ratio (float, optional): kappa, ratio of key depth to output filters. Defaults to 0.2.
            value_ratio (float, optional): upsilon, ratio of attentional channels to output filters. Defaults to 0.1.
            num_head (int, optional): number of heads. Defaults to 8.
            downsample (bool, optional): run attention at half resolution. Defaults to False.
        """
        super().__init__(
            input_channel,
            hidden_dim,
            stride,
            expansion_factor,
            pre_activation,
        )
        self.layers[1].conv = AttentionAugmentedConv2d(
            hidden_dim,
            hidden_dim,
            3,
            feature_map_size,
            key_ratio=key_ratio,
            value_ratio=value_ratio,
            num_head=num_head,
            downsample=downsample,
        )
