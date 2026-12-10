import torch
from torch import nn

from torchlake.common.models.residual import ResBlock


class MixerBlock(nn.Module):
    def __init__(
        self,
        input_channel: int,
        num_patch: int,
        token_mixer_dim: int,
        channel_mixer_dim: int,
    ):
        super().__init__()
        self.num_patch = num_patch
        self.input_channel = input_channel
        self.token_mixer_dim = token_mixer_dim
        self.channel_mixer_dim = channel_mixer_dim
        self.layers = nn.Sequential(
            ResBlock(
                input_channel,
                input_channel,
                block=nn.Sequential(
                    nn.GroupNorm(1, input_channel),
                    nn.Linear(num_patch, token_mixer_dim),
                    nn.GELU(),
                    nn.Linear(token_mixer_dim, num_patch),
                ),
            ),
            ResBlock(
                input_channel,
                input_channel,
                block=nn.Sequential(
                    nn.GroupNorm(1, input_channel),
                    nn.Conv1d(input_channel, channel_mixer_dim, 1),
                    nn.GELU(),
                    nn.Conv1d(channel_mixer_dim, input_channel, 1),
                ),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
