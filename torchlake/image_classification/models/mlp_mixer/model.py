from torch import nn

from torchlake.common.models.flatten import FlattenFeature
from torchlake.common.models.model_base import ModelBase

from .network import MixerBlock


class MLPMixer(ModelBase):

    def __init__(
        self,
        input_channel: int = 3,
        output_size: int = 1,
        image_size: int = 224,
        patch_size: int = 16,
        hidden_dim: int = 1,
        token_mixer_dim: int = 1,
        channel_mixer_dim: int = 1,
        num_blocks: int = 8,
    ):
        self.image_size = image_size
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.token_mixer_dim = token_mixer_dim
        self.channel_mixer_dim = channel_mixer_dim
        self.num_blocks = num_blocks
        super().__init__(input_channel, output_size)

    @property
    def feature_dim(self) -> int:
        return self.hidden_dim

    @property
    def config(self) -> dict[str, tuple[int, int, int, int]]:
        # hidden_dim, token_mixer_dim, channel_mixer_dim, num_blocks
        return {
            "t": (192, 128, 768, 12),
            "s": (384, 256, 1536, 12),
            "b": (768, 384, 3072, 12),
            "l": (1024, 512, 4096, 24),
            "h": (1280, 512, 5120, 24),
        }

    def build_foot(self, input_channel, **kwargs):
        self.foot = nn.Sequential(
            nn.Conv2d(
                input_channel,
                self.hidden_dim,
                self.patch_size,
                stride=self.patch_size,
            ),
            nn.Flatten(2, -1),
        )

    def build_blocks(self, **kwargs):
        self.blocks = nn.Sequential(
            *[
                MixerBlock(
                    self.hidden_dim,
                    num_patch=(self.image_size // self.patch_size) ** 2,
                    token_mixer_dim=self.token_mixer_dim,
                    channel_mixer_dim=self.channel_mixer_dim,
                )
                for _ in range(self.num_blocks)
            ]
        )

    def build_neck(self, **kwargs):
        self.neck = nn.GroupNorm(1, self.hidden_dim)

    def build_head(self, output_size: int, **kwargs):
        self.head = nn.Sequential(
            FlattenFeature(dimension="1d"),
            nn.Linear(self.feature_dim, output_size),
        )


def mlp_mixer_b(
    input_channel: int = 3,
    output_size: int = 1,
    image_size: int = 224,
    patch_size: int = 16,
) -> MLPMixer:
    return MLPMixer(
        input_channel,
        output_size,
        image_size,
        patch_size,
        hidden_dim=768,
        token_mixer_dim=384,
        channel_mixer_dim=3072,
        num_blocks=12,
    )


def mlp_mixer_l(
    input_channel: int = 3,
    output_size: int = 1,
    image_size: int = 224,
    patch_size: int = 16,
) -> MLPMixer:
    return MLPMixer(
        input_channel,
        output_size,
        image_size,
        patch_size,
        hidden_dim=1024,
        token_mixer_dim=512,
        channel_mixer_dim=4096,
        num_blocks=24,
    )
