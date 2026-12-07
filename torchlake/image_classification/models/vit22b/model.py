from torch import nn

from ..vit.model import ViT
from .network import ViT22BLayer


class ViT22B(ViT):
    """ViT-22B [2302.05442]"""

    def __init__(self, *args, enable_map_head: bool = True, **kwargs):
        # paper: pooled by MAP head
        super().__init__(*args, enable_map_head=enable_map_head, **kwargs)

    def build_blocks(self):
        self.blocks = nn.Sequential(
            *[
                ViT22BLayer(self.embed_dim, self.num_head, self.hidden_dim)
                for _ in range(self.num_encoder_layers)
            ],
            nn.RMSNorm(self.embed_dim),
        )


def vit_22b(
    input_channel: int,
    output_size: int,
    image_size: int,
    patch_size: int = 14,
):
    return ViT22B(
        input_channel,
        output_size,
        image_size,
        patch_size,
        num_head=48,
        num_encoder_layers=48,
        embed_dim=6144,
        hidden_dim=24576,
    )
