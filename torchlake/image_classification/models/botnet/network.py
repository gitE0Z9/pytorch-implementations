import torch
from torch import nn

from torchlake.common.models import ConvBNReLU


class MHSA2d(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        feature_map_size: tuple[int, int],
        num_head: int = 4,
    ):
        """global multi-head self attention with 2d relative position logits in paper [2101.11605]

        Args:
            input_channel (int): input channel size
            output_channel (int): output channel size
            feature_map_size (tuple[int, int]): height and width of input
            num_head (int, optional): number of heads. Defaults to 4.
        """
        super().__init__()
        assert (
            output_channel % num_head == 0
        ), "output channel must be divisible by number of heads"
        self.feature_map_size = tuple(feature_map_size)
        self.num_head = num_head
        h, w = self.feature_map_size
        head_dim = output_channel // num_head

        self.wq = nn.Conv2d(input_channel, output_channel, 1, bias=False)
        self.wk = nn.Conv2d(input_channel, output_channel, 1, bias=False)
        self.wv = nn.Conv2d(input_channel, output_channel, 1, bias=False)
        # relative offsets -(L-1)..L-1, unclipped unlike [1803.02155], so only feature_map_size is accepted
        # official repo: head_dim**-0.5 is passed as mean by mistake, std is used here
        # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L113-L121
        self.rel_h = nn.Parameter(torch.randn(2 * h - 1, head_dim) * head_dim**-0.5)
        self.rel_w = nn.Parameter(torch.randn(2 * w - 1, head_dim) * head_dim**-0.5)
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

        # official repo: qkv init std 0.01
        # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L201-L205
        for layer in (self.wq, self.wk, self.wv):
            nn.init.normal_(layer.weight, std=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        assert (
            h,
            w,
        ) == self.feature_map_size, (
            f"expect feature map size {self.feature_map_size}, got {(h, w)}"
        )

        # b, head, d, h, w
        q = self.wq(x).view(b, self.num_head, -1, h, w)
        k = self.wk(x).view(b, self.num_head, -1, h, w)
        v = self.wv(x).view(b, self.num_head, -1, h * w)
        q = q * q.size(2) ** -0.5

        # b, head, h, w, h, w
        logits = torch.einsum("bndyx,bndYX->bnyxYX", q, k)
        # content-position logits q r^T, r = r_h + r_w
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


class BoTBottleNeck(nn.Module):
    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        feature_map_size: tuple[int, int],
        stride: int = 1,
        expansion_factor: int = 4,
        num_head: int = 4,
    ):
        """bottleneck transformer block, resnet bottleneck with 3x3 conv replaced by MHSA in paper [2101.11605]
        kernel: 1x1 -> MHSA -> 1x1
        channel: input_channel -> hidden_dim -> expansion_factor * hidden_dim

        Args:
            input_channel (int): input channel size
            hidden_dim (int): hidden dimension
            feature_map_size (tuple[int, int]): height and width of input
            stride (int, optional): stride of block, downsample by 2x2 average pooling after MHSA. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
            num_head (int, optional): number of heads. Defaults to 4.
        """
        super().__init__()
        self.layers = nn.Sequential(
            ConvBNReLU(input_channel, hidden_dim, 1),
            MHSA2d(hidden_dim, hidden_dim, feature_map_size, num_head),
            # strided: avg pool here
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(True),
            ConvBNReLU(
                hidden_dim,
                hidden_dim * expansion_factor,
                1,
                activation=None,
            ),
        )

        if stride > 1:
            # ceil mode: tf padding same, matches strided 1x1 conv shortcut
            # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L257-L258
            self.layers.insert(2, nn.AvgPool2d(2, 2, ceil_mode=True))

        # official repo: last bn gamma init zero
        # https://gist.github.com/aravindsrinivas/56359b79f0ce4449bcb04ab4b56a57a2/dfc008b53732196a64d90993b5b5c8fd82fa78bd#file-botnet-py-L265-L266
        nn.init.zeros_(self.layers[-1].bn.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
