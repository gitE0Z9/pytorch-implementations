import torch

from ..models.mlp_mixer.model import MLPMixer
from ..models.mlp_mixer.network import MixerBlock

BATCH_SIZE = 2
INPUT_CHANNEL = 3
HIDDEN_DIM = 8
IMAGE_SIZE = 224
PATCH_SIZE = 16
NUM_PATCH = 14**2
OUTPUT_SIZE = 10


class TestNetwork:
    def test_mixer_block_forward_shape(self):
        x = torch.rand(BATCH_SIZE, HIDDEN_DIM, NUM_PATCH)
        m = MixerBlock(
            HIDDEN_DIM,
            num_patch=NUM_PATCH,
            token_mixer_dim=HIDDEN_DIM,
            channel_mixer_dim=HIDDEN_DIM,
        )

        y = m(x)

        assert y.shape == torch.Size((BATCH_SIZE, HIDDEN_DIM, NUM_PATCH))


class TestModel:
    def test_mlp_mixer_forward_shape(self):
        x = torch.rand(BATCH_SIZE, INPUT_CHANNEL, IMAGE_SIZE, IMAGE_SIZE)
        m = MLPMixer(
            INPUT_CHANNEL,
            OUTPUT_SIZE,
            image_size=IMAGE_SIZE,
            patch_size=PATCH_SIZE,
            hidden_dim=HIDDEN_DIM,
            token_mixer_dim=HIDDEN_DIM,
            channel_mixer_dim=HIDDEN_DIM,
        )

        y = m(x)

        assert y.shape == torch.Size((BATCH_SIZE, OUTPUT_SIZE))
