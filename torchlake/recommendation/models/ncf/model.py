import torch
from torch import nn


class GMF(nn.Module):
    def __init__(self, num_user: int, num_item: int, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.user_embed = nn.Embedding(num_user, embed_dim)
        self.item_embed = nn.Embedding(num_item, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(embed_dim, 1),
        )

    def forward(self, user_id: torch.Tensor, item_id: torch.Tensor) -> torch.Tensor:
        user_embed = self.user_embed(user_id)
        item_embed = self.item_embed(item_id)
        return self.fc(user_embed * item_embed)


class MLP(nn.Module):
    def __init__(self, num_user: int, num_item: int, embed_dim: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.user_embed = nn.Embedding(num_user, embed_dim)
        self.item_embed = nn.Embedding(num_item, embed_dim)
        self.fc = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 2, embed_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim // 4, 1),
        )

    def forward(self, user_id: torch.Tensor, item_id: torch.Tensor) -> torch.Tensor:
        user_embed = self.user_embed(user_id)
        item_embed = self.item_embed(item_id)
        embed = torch.cat([user_embed, item_embed], dim=-1)
        return self.fc(embed)


class NeuMF(nn.Module):
    def __init__(
        self,
        num_user: int,
        num_item: int,
        mlp_embed_dim: int,
        gmf_embed_dim: int,
        mix_factor: float = 0.5,
    ):
        super().__init__()
        self.mix_factor = mix_factor

        self.gmf_user_embed = nn.Embedding(num_user, gmf_embed_dim)
        self.gmf_item_embed = nn.Embedding(num_item, gmf_embed_dim)

        self.mlp_user_embed = nn.Embedding(num_user, mlp_embed_dim)
        self.mlp_item_embed = nn.Embedding(num_item, mlp_embed_dim)
        self.mlp_fc = nn.Sequential(
            nn.Linear(2 * mlp_embed_dim, mlp_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_embed_dim, mlp_embed_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(mlp_embed_dim // 2, mlp_embed_dim // 4),
        )

        self.fc = nn.Sequential(
            nn.Linear(mlp_embed_dim // 4 + gmf_embed_dim, 1),
        )

    def forward(self, user_id: torch.Tensor, item_id: torch.Tensor) -> torch.Tensor:
        mlp_user_embed = self.mlp_user_embed(user_id)
        mlp_item_embed = self.mlp_item_embed(item_id)
        mlp_embed = torch.cat([mlp_user_embed, mlp_item_embed], dim=-1)
        mlp_latent = self.mlp_fc(mlp_embed)

        gmf_user_embed = self.gmf_user_embed(user_id)
        gmf_item_embed = self.gmf_item_embed(item_id)
        gmf_latent = gmf_user_embed * gmf_item_embed

        latent = torch.cat(
            [self.mix_factor * gmf_latent, (1 - self.mix_factor) * mlp_latent],
            dim=-1,
        )
        return self.fc(latent)
