import torch
from torch import nn

from torchlake.common.mixins.network import SEMixin

from ..resnet.network import BottleNeckB


class GlobalContext2d(nn.Module):
    def __init__(self, input_channel: int, reduction_ratio: int = 16):
        """global context block in paper [1904.11492]
        attention pooling (context modeling) -> 1x1 conv -> layer norm -> relu -> 1x1 conv (bottleneck transform) -> broadcast add (fusion)

        Args:
            input_channel (int): input channel size
            reduction_ratio (int, optional): reduction ratio r of the bottleneck transform. Defaults to 16.
        """
        super().__init__()
        hidden_dim = int(input_channel / reduction_ratio)

        # W_k, one attention map shared by all channels
        self.wk = nn.Conv2d(input_channel, 1, 1)
        self.wv = nn.Sequential(
            nn.Conv2d(input_channel, hidden_dim, 1),
            nn.LayerNorm([hidden_dim, 1, 1]),
            nn.ReLU(True),
            nn.Conv2d(hidden_dim, input_channel, 1),
        )

        # official: kaiming fan_in for the wk conv, zero init of the last conv so the wv starts as identity
        # https://github.com/xvjiarui/GCNet/blob/029db5407dc27147eb1d41f62b09dfed8ec88837/mmdet/ops/gcb/context_block.py#L54-L62
        nn.init.kaiming_normal_(self.wk.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.wk.bias)
        nn.init.zeros_(self.wv[-1].weight)
        nn.init.zeros_(self.wv[-1].bias)

    def get_attention_output(
        self,
        x: torch.Tensor,
        output_attention: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor]:
        b, _, h, w = x.shape

        # b, h*w
        a = self.wk(x).flatten(1).softmax(-1)

        # b, c, 1, 1
        y = torch.einsum("bcn,bn->bc", x.flatten(2), a)[:, :, None, None]
        # b, c, 1, 1
        y = self.wv(y)

        if output_attention:
            return y, a.view(b, 1, h, w)

        return y

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.get_attention_output(x)


class GCBottleNeck(SEMixin, BottleNeckB):
    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        stride: int = 1,
        expansion_factor: int = 4,
        pre_activation: bool = False,
        reduction_ratio: int = 16,
    ):
        """bottleneck block in gcnet [1904.11492], resnet-b bottleneck followed by global context block after the last 1x1 conv
        kernel: 1x1 -> 3x3 -> 1x1 -> gc
        channel: input_channel -> hidden_dim -> expansion_factor * hidden_dim

        Args:
            input_channel (int): input channel size
            hidden_dim (int): hidden dimension
            stride (int, optional): stride of block. Defaults to 1.
            expansion_factor (int, optional): output channel size = expansion factor x hidden dimension. Defaults to 4.
            pre_activation (bool, optional): put activation before convolution layer in paper[1603.05027v3]. Defaults to False.
            reduction_ratio (int, optional): reduction ratio r of the bottleneck transform. Defaults to 16.
        """
        super().__init__(
            input_channel,
            hidden_dim,
            stride,
            expansion_factor,
            pre_activation,
        )
        self.se = GlobalContext2d(hidden_dim * expansion_factor, reduction_ratio)
