from copy import deepcopy

import torch
from torch import nn
from torchvision.ops import Conv2dNormActivation

from torchlake.common.helpers.fuser import fuse_conv_bn, fuse_sum_parallel_convs


class ACB(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        kernel: int = 3,
        stride: int = 1,
        padding: int | None = None,
        groups: int = 1,
    ):
        """asymmetric convolution block of ACNet [1908.03930]
        kxk conv-bn, 1xk conv-bn and kx1 conv-bn branches summed together,
        fused into a single kxk conv at inference by adding the asymmetric kernels to the skeleton of the square kernel.

        Args:
            input_channel (int): input channel size.
            output_channel (int): output channel size.
            kernel (int, optional): kernel size. Defaults to 3.
            stride (int, optional): stride. Defaults to 1.
            padding (int | None, optional): padding of the kxk branch, None means kernel // 2. Defaults to None.
            groups (int, optional): number of groups. Defaults to 1.
        """
        super().__init__()
        self.input_channel = input_channel
        self.output_channel = output_channel
        self.kernel = kernel
        self.stride = stride
        self.padding = kernel // 2 if padding is None else padding
        self.groups = groups

        # 1xk kernel must slide on the center row of each kxk window, row i - p + k // 2, so its row padding is p - k // 2 (kx1 likewise for columns)
        # nn.Conv2d rejects negative padding, so a negative value crops the input instead
        # https://github.com/DingXiaoH/ACNet/blob/748fb0c734b41c48eacaacf7fc5e851e33a63ce8/acnet/acb.py#L22-L32
        offset = self.padding - kernel // 2
        self.crop = max(-offset, 0)
        side_padding = max(offset, 0)

        self.square_branch = Conv2dNormActivation(
            input_channel,
            output_channel,
            kernel,
            stride,
            padding=self.padding,
            groups=groups,
            activation_layer=None,
        )
        self.horizontal_branch = Conv2dNormActivation(
            input_channel,
            output_channel,
            (1, kernel),
            stride,
            padding=(side_padding, self.padding),
            groups=groups,
            activation_layer=None,
        )
        self.vertical_branch = Conv2dNormActivation(
            input_channel,
            output_channel,
            (kernel, 1),
            stride,
            padding=(self.padding, side_padding),
            groups=groups,
            activation_layer=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = self.crop
        x_h, x_v = (x[:, :, c:-c, :], x[:, :, :, c:-c]) if c > 0 else (x, x)

        return (
            self.square_branch(x)
            + self.horizontal_branch(x_h)
            + self.vertical_branch(x_v)
        )

    def reparameterize(self) -> nn.Conv2d:
        """fuse the three branches into a single conv, for inference only

        Returns:
            nn.Conv2d: fused conv
        """
        device = self.square_branch[0].weight.data.device
        dest = nn.Conv2d(
            self.input_channel,
            self.output_channel,
            self.kernel,
            self.stride,
            padding=self.padding,
            groups=self.groups,
            device=device,
        )

        placeholder = []
        for branch in (
            self.square_branch,
            self.horizontal_branch,
            self.vertical_branch,
        ):
            # conv of the branch with bias, since bn is fused into it
            temp = deepcopy(branch[0])
            temp.bias = nn.Parameter(torch.zeros(self.output_channel, device=device))
            fuse_conv_bn(branch[0], branch[1], temp)
            placeholder.append(temp)

        fuse_sum_parallel_convs(*placeholder, dest=dest)

        return dest


class ACConvBlock(nn.Module):
    def __init__(
        self,
        input_channel: int,
        output_channel: int,
        stride: int = 1,
        pre_activation: bool = False,
    ):
        """resnet convolution block with ACB of ACNet [1908.03930]
        kernel: acb 3x3 -> acb 3x3
        channel: input_channel -> output_channel -> output_channel

        Args:
            input_channel (int): input channel size
            output_channel (int): output channel size
            stride (int, optional): stride of block. Defaults to 1.
            pre_activation (bool, optional): not supported, kept for ResNet.build_blocks. Defaults to False.
        """
        super().__init__()
        assert (
            not pre_activation
        ), "ACB has bn in each branch, pre-activation is not supported"

        self.layers = nn.Sequential(
            ACB(input_channel, output_channel, 3, stride),
            nn.ReLU(True),
            ACB(output_channel, output_channel, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
