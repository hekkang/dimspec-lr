from __future__ import annotations
import math
import torch
from torch import nn
from dimensionwise_12case.model import FixedFeatureDictionary


class Sobolev1DBasisDictionary(nn.Module):
    """Pure 1D basis dictionary with Sobolev derivative-norm equilibration and optional multiscale RBFs."""

    def __init__(
        self,
        lower: float,
        upper: float,
        max_mode: int,
        variant: str = "sobolev_multiscale",
        k_ref: float = 6.0,
        power: float = 0.85,
    ):
        super().__init__()
        self.lower = float(lower)
        self.upper = float(upper)
        self.variant = variant
        self.base_dict = FixedFeatureDictionary("hybrid", max_mode, lower, upper)

        # Multi-scale 1D Gaussian RBF centers and widths on [0, 1]
        c1 = torch.linspace(0.05, 0.95, 12)
        c2 = torch.linspace(0.04, 0.96, 20)
        c3 = torch.linspace(0.03, 0.97, 28)
        self.register_buffer("c1", c1)
        self.register_buffer("c2", c2)
        self.register_buffer("c3", c3)
        self.register_buffer(
            "bl_scales", torch.tensor([0.015, 0.035, 0.08, 0.16], dtype=torch.float32)
        )
        self.register_buffer("cheb_deg", torch.arange(4, 21, dtype=torch.float32))

        with torch.enable_grad():
            grid = torch.linspace(self.lower, self.upper, 1024, requires_grad=True)
            u_unit = (grid - self.lower) / (self.upper - self.lower)
            env = 4.0 * u_unit * (1.0 - u_unit)
            raw = self._raw(grid)
            enveloped = env[:, None] * raw
            d1_list, d2_list = [], []
            for j in range(enveloped.shape[1]):
                g1 = torch.autograd.grad(enveloped[:, j].sum(), grid, create_graph=True)[0]
                g2 = torch.autograd.grad(g1.sum(), grid, retain_graph=True)[0]
                d1_list.append(g1.detach())
                d2_list.append(g2.detach())
            d1 = torch.stack(d1_list, dim=1)
            d2 = torch.stack(d2_list, dim=1)
            enveloped = enveloped.detach()

        l2 = enveloped.square().mean(dim=0).sqrt().clamp_min(1e-6)
        h1 = d1.square().mean(dim=0).sqrt()
        h2 = d2.square().mean(dim=0).sqrt()
        k1 = h1 / l2
        k2 = (h2 / l2).sqrt()
        scale = 1.0 / (l2 * (1.0 + (k1 / k_ref) ** 2 + (k2 / k_ref) ** 4) ** (0.5 * power))
        self.register_buffer("col_scale", scale.float())
        self.size = int(scale.numel())

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        base = self.base_dict(x)
        if self.variant == "sobolev_hybrid":
            return base
        u = (x - self.lower) / (self.upper - self.lower)
        u_safe = 0.98 * (2.0 * u - 1.0)
        cheb = torch.cos(torch.acos(u_safe)[:, None] * self.cheb_deg[None, :])
        rbf1 = torch.exp(-0.5 * ((u[:, None] - self.c1[None, :]) / 0.12) ** 2)
        rbf2 = torch.exp(-0.5 * ((u[:, None] - self.c2[None, :]) / 0.055) ** 2)
        rbf3 = torch.exp(-0.5 * ((u[:, None] - self.c3[None, :]) / 0.025) ** 2)
        bl_left = torch.exp(-u[:, None] / self.bl_scales[None, :])
        bl_right = torch.exp(-(1.0 - u[:, None]) / self.bl_scales[None, :])
        return torch.cat([base, cheb, rbf1, rbf2, rbf3, bl_left, bl_right], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._raw(x) * self.col_scale[None, :]


class PureBasisAxis2D(nn.Module):
    def __init__(
        self, dictionary: Sobolev1DBasisDictionary, rank: int, generator: torch.Generator
    ):
        super().__init__()
        self.dictionary = dictionary
        init = (
            torch.randn(dictionary.size, rank, generator=generator)
            / math.sqrt(dictionary.size)
            * 0.05
        )
        self.coefficient = nn.Parameter(init)

    def forward(self, coord: torch.Tensor) -> torch.Tensor:
        return self.dictionary(coord) @ self.coefficient


class PureBasis2DCP(nn.Module):
    """Pure 1D-basis low-rank CP model: sum_r (Phi_x(x) W_x)_r (Phi_y(y) W_y)_r / sqrt(R)."""

    def __init__(
        self,
        case,
        rank: int = 16,
        variant: str = "sobolev_multiscale",
        max_modes: tuple[int, int] | None = None,
        k_ref: float = 6.0,
        power: float = 0.85,
        seed: int = 42,
    ):
        super().__init__()
        self.rank = int(rank)
        modes = max_modes or case.max_modes
        gen = torch.Generator().manual_seed(seed)
        self.branches = nn.ModuleList(
            [
                PureBasisAxis2D(
                    Sobolev1DBasisDictionary(
                        case.bounds[0][0], case.bounds[0][1], modes[0], variant, k_ref, power
                    ),
                    self.rank,
                    gen,
                ),
                PureBasisAxis2D(
                    Sobolev1DBasisDictionary(
                        case.bounds[1][0], case.bounds[1][1], modes[1], variant, k_ref, power
                    ),
                    self.rank,
                    gen,
                ),
            ]
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        prod = self.branches[0](points[:, 0]) * self.branches[1](points[:, 1])
        return prod.sum(dim=1) / math.sqrt(self.rank)
