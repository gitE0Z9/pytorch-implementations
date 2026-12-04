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
            groups (int, optional): number of groups. Defaults to 1.
        """
        super().__init__()
        self.input_channel = input_channel
        self.output_channel = output_channel
        self.kernel = kernel
        self.stride = stride
        self.groups = groups

        # official repo: supports padding smaller than k // 2 by cropping the input of asymmetric branches, here padding is always k // 2
        self.square_branch = Conv2dNormActivation(
            input_channel,
            output_channel,
            kernel,
            stride,
            groups=groups,
            activation_layer=None,
        )
        self.horizontal_branch = Conv2dNormActivation(
            input_channel,
            output_channel,
            (1, kernel),
            stride,
            padding=(0, kernel // 2),
            groups=groups,
            activation_layer=None,
        )
        self.vertical_branch = Conv2dNormActivation(
            input_channel,
            output_channel,
            (kernel, 1),
            stride,
            padding=(kernel // 2, 0),
            groups=groups,
            activation_layer=None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.square_branch(x) + self.horizontal_branch(x) + self.vertical_branch(x)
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
            padding=self.kernel // 2,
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
