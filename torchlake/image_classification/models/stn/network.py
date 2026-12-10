from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from torchlake.common.models.flatten import FlattenFeature


class SpatialTransform2d(nn.Module):

    def __init__(
        self,
        localization_network: nn.Module,
        hidden_dim: int,
        num_transformer: int = 1,
        num_transform_parameter: int = 0,
        transform: Literal["affine", "projective", "tps"] | None = "affine",
        tps_grid_size: int = 3,
    ):
        super().__init__()
        self.transform = transform
        self.tps_grid_size = tps_grid_size
        if transform == "tps":
            self._build_tps(tps_grid_size)

        self.localization = localization_network

        branches = []
        for _ in range(num_transformer):
            branch = nn.Sequential(
                FlattenFeature(),
            )
            l = nn.Linear(
                hidden_dim,
                self.get_num_transform_parameter(
                    transform,
                    default=num_transform_parameter,
                ),
            )
            self.init_transform_regressor(l.weight, l.bias)
            branch.append(l)

            branches.append(branch)

        self.branches = nn.ModuleList(branches)

    @staticmethod
    def _tps_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # U(r) = r^2 log r^2, a: (N, 2), b: (M, 2) -> (N, M)
        d2 = (a[:, None] - b[None]).pow(2).sum(-1)
        return d2 * torch.log(d2 + 1e-9)  # 0 * log(eps) = 0 on the diagonal

    def _build_tps(self, grid_size: int):
        lin = torch.linspace(-1, 1, grid_size)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        pts = torch.stack([gx.flatten(), gy.flatten()], dim=-1)  # (K, 2)
        K = pts.size(0)

        P = torch.cat([torch.ones(K, 1), pts], dim=1)  # (K, 3)
        L = torch.zeros(K + 3, K + 3)
        L[:K, :K] = self._tps_kernel(pts, pts)
        L[:K, K:] = P
        L[K:, :K] = P.T

        self.register_buffer("tps_target_points", pts)
        self.register_buffer("tps_inv_kernel", torch.linalg.inv(L))

    def get_num_transform_parameter(
        self,
        transform: Literal["affine", "projective", "tps"] | None,
        default: int = 0,
    ) -> int:
        return {
            "affine": 6,
            "projective": 8,
            "tps": 2 * self.tps_grid_size**2,
        }.get(transform, default)

    def init_transform_regressor(self, weight: torch.Tensor, bias: torch.Tensor):
        nn.init.zeros_(weight)

        if self.transform == "affine":
            # [1, 0, 0
            #  0, 1, 0]
            bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
        elif self.transform == "projective":
            # [1, 0, 0
            #  0, 1, 0
            #  0, 0, 1(fixed)]
            bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0, 0, 0], dtype=torch.float))
        elif self.transform == "tps":
            # source control points = target control points -> identity warp
            bias.data.copy_(self.tps_target_points.flatten())
        else:
            raise NotImplementedError(
                "please implement the initialization method of custom transformation"
            )

    def grid_transform(
        self,
        x: torch.Tensor,
        theta: torch.Tensor,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """transform input with grid transformation

        Args:
            x (torch.Tensor): input, shape is (B, C, H, W)
            theta (torch.Tensor): transformation matrix, shape is (B, num_transform_parameter)

        Returns:
            torch.Tensor: transformed input
        """
        B, _, H, W = x.shape
        if self.transform == "affine":
            grid = F.affine_grid(theta.view(-1, 2, 3), x.shape, align_corners=False)
        elif self.transform == "projective":
            eye = torch.eye(2, 3, device=x.device, dtype=x.dtype).expand(B, -1, -1)
            # (B, H, W, 2)
            base = F.affine_grid(eye, x.shape, align_corners=False)
            # (B, H, W, 3)
            homo = torch.cat([base, torch.ones_like(base[..., :1])], dim=-1)
            h = torch.cat([theta, torch.ones_like(theta[:, :1])], dim=1).view(B, 3, 3)
            out = torch.einsum("bhwk,bjk->bhwj", homo, h)
            grid = out[..., :2] / out[..., 2:].clamp(min=1e-3)
        elif self.transform == "tps":
            eye = torch.eye(2, 3, device=x.device, dtype=x.dtype).unsqueeze(0)
            # (HW, 2)
            base = F.affine_grid(eye, (1, 1, H, W), align_corners=False).view(-1, 2)
            # (HW, K)
            U = self._tps_kernel(base, self.tps_target_points)
            # (HW, 3)
            P = torch.cat([torch.ones_like(base[:, :1]), base], dim=1)

            K = self.tps_target_points.size(0)
            # (B, K+3, 2)
            src = F.pad(theta.view(B, K, 2), (0, 0, 0, 3))
            # (B, K+3, 2)
            coeff = self.tps_inv_kernel @ src
            grid = (torch.cat([U, P], dim=1) @ coeff).view(B, H, W, 2)
        else:
            raise NotImplementedError(
                "please implement the grid transformation method of custom transformation"
            )

        return F.grid_sample(x, grid, align_corners=False)

    def forward(
        self,
        x: torch.Tensor,
        output_theta: bool = False,
    ) -> list[torch.Tensor]:
        # b, c, h // 4, w // 4
        y = self.localization(x)

        transforms = []
        if output_theta:
            thetas = []
        for branch in self.branches:
            # b, 6
            theta = branch(y)
            # b, h, w, 2
            z = self.grid_transform(x, theta)
            transforms.append(z)

            if output_theta:
                thetas.append(theta)

        if output_theta:
            return transforms, thetas

        return transforms


class SpatialTransform3d(nn.Module):

    def __init__(
        self,
        input_channel: int,
        hidden_dim: int,
        num_transformer: int = 1,
    ):
        super().__init__()
        self.localization = nn.Sequential(
            nn.Conv3d(input_channel, hidden_dim, 3, padding=1),
            nn.ReLU(True),
            nn.MaxPool3d(2, 2),
            nn.Conv3d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(True),
            nn.MaxPool3d(2, 2),
        )

        branches = []
        for _ in range(num_transformer):
            branch = nn.Sequential(
                nn.Conv3d(hidden_dim, hidden_dim, 3, padding=1),
                nn.ReLU(True),
                FlattenFeature(dimension="3d"),
            )
            # affine transformation(3x3+3)
            l = nn.Linear(hidden_dim, 12)
            # Initialize the weights/bias with identity transformation
            nn.init.zeros_(l.weight)
            # [1, 0, 0, 0
            #  0, 1, 0, 0
            #  0, 0, 1, 0]
            l.bias.data.copy_(
                torch.tensor([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], dtype=torch.float)
            )
            branch.append(l)

            branches.append(branch)

        self.branches = nn.ModuleList(branches)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        # b, c, z // 4, y // 4, x // 4
        y = self.localization(x)

        transforms = []
        for transform in self.branches:
            # b, 12
            z = transform(y)
            # b, h, w, 3
            z = F.affine_grid(z.view(-1, 3, 4), x.shape)
            z = F.grid_sample(x, z)
            transforms.append(z)

        return transforms
