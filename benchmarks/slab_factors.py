from __future__ import annotations
import math
import torch
from torch import nn
from dimensionwise_12case.model import FixedFeatureDictionary
from stationary_transport.cases import TransportCase


class SobolevScaledSpatialBasis(nn.Module):
    """Fully vectorized 1D spatial basis dictionary with Sobolev H1/H2 scaling."""

    def __init__(self, case: TransportCase, variant: str = "sobolev_p15"):
        super().__init__()
        self.case = case
        self.variant = variant
        max_m = 24 if variant == "sobolev_p15" else case.max_modes[0]
        self.base_dict = FixedFeatureDictionary(
            case.feature_kinds[0], max_m, case.bounds[0][0], case.bounds[0][1]
        )
        self.register_buffer("nu", torch.tensor([0.15, 0.35, 0.75, 1.5], dtype=torch.float32))
        if case.material_edges:
            edges = (0.0, *case.material_edges, 1.0)
            self.register_buffer("reg_a", torch.tensor(edges[:-1], dtype=torch.float32))
            self.register_buffer("reg_b", torch.tensor(edges[1:], dtype=torch.float32))
        else:
            self.reg_a = None

        with torch.enable_grad():
            grid = torch.linspace(0.0, 1.0, 1024, requires_grad=True)
            feats = self._raw(grid)
            d1_list, d2_list = [], []
            for j in range(feats.shape[1]):
                g1 = torch.autograd.grad(feats[:, j].sum(), grid, create_graph=True)[0]
                g2 = torch.autograd.grad(g1.sum(), grid, retain_graph=True)[0]
                d1_list.append(g1.detach())
                d2_list.append(g2.detach())
            d1 = torch.stack(d1_list, dim=1)
            d2 = torch.stack(d2_list, dim=1)
            feats = feats.detach()

        l2 = feats.square().mean(dim=0).sqrt().clamp_min(1e-6)
        h1 = d1.square().mean(dim=0).sqrt()
        h2 = d2.square().mean(dim=0).sqrt()
        k_eff = h1 / l2
        k_curv = (h2 / l2).sqrt()
        if variant == "sobolev_p15":
            scale = 1.0 / (l2 * (1.0 + (k_eff / 4.5) ** 2 + 0.08 * (k_curv / 4.5) ** 4) ** 0.80)
        else:
            scale = 1.0 / (l2 * (1.0 + (k_eff / 6.0) ** 2) ** 0.65)
        self.register_buffer("col_scale", scale.float())
        self.size = int(scale.numel())

    def _raw(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1)
        base = self.base_dict(x)
        tau_left = self.case.optical_depth_torch(x, from_left=True)
        tau_right = self.case.optical_depth_torch(x, from_left=False)
        tau_total = (tau_left + tau_right).clamp_min(1e-6)
        tau_norm = tau_left / tau_total
        u_tau = 2.0 * tau_norm - 1.0

        polys = torch.stack(
            [
                u_tau,
                2.0 * u_tau.square() - 1.0,
                4.0 * u_tau.pow(3) - 3.0 * u_tau,
            ],
            dim=1,
        )
        exp_l = torch.exp(-tau_left[:, None] / self.nu[None, :])
        exp_r = torch.exp(-tau_right[:, None] / self.nu[None, :])
        parts = [base, polys, exp_l, exp_r]

        if self.reg_a is not None:
            xi = (
                (x[:, None] - self.reg_a[None, :]) / (self.reg_b - self.reg_a)[None, :]
            ).clamp(0.0, 1.0)
            bubble = 4.0 * xi * (1.0 - xi)
            xi_sym = 2.0 * xi - 1.0
            reg_feats = torch.cat(
                [
                    bubble,
                    bubble * xi_sym,
                    bubble * (2.0 * xi_sym.square() - 1.0),
                    bubble * (4.0 * xi_sym.pow(3) - 3.0 * xi_sym),
                ],
                dim=1,
            )
            parts.append(reg_feats)

        return torch.cat(parts, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._raw(x) * self.col_scale[None, :]


class SobolevScaledAngularBasis(nn.Module):
    """Vectorized 1D angular basis dictionary combining Legendre + half-range Chebyshev with Sobolev scaling."""

    def __init__(self, max_mode: int = 32, variant: str = "sobolev_p15"):
        super().__init__()
        self.leg_dict = FixedFeatureDictionary("collision_eigen", max_mode, -1.0, 1.0)
        self.hr_dict = FixedFeatureDictionary("half_range_chebyshev", 10, -1.0, 1.0)
        ell = torch.arange(0, max_mode + 1, dtype=torch.float32)
        leg_scale = (1.0 + (ell / 3.0) ** 2) ** (-0.85)
        hr_deg = torch.arange(0, 11, dtype=torch.float32).repeat(2)
        hr_scale = 0.25 * (1.0 + (hr_deg / 2.5) ** 2) ** (-0.90)
        scale = torch.cat([leg_scale, hr_scale], dim=0)
        self.register_buffer("col_scale", scale)
        self.size = int(scale.numel())

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        raw = torch.cat([self.leg_dict(mu), self.hr_dict(mu)], dim=1)
        return raw * self.col_scale[None, :]


class PureBasisTransportCP(nn.Module):
    def __init__(self, case: TransportCase, rank: int = 16, variant: str = "sobolev_p15"):
        super().__init__()
        self.rank = int(rank)
        self.spatial_dict = SobolevScaledSpatialBasis(case, variant)
        self.angular_dict = SobolevScaledAngularBasis(case.max_modes[1], variant)
        self.coeff_x = nn.Parameter(0.02 * torch.randn(self.spatial_dict.size, self.rank))
        self.coeff_mu = nn.Parameter(0.02 * torch.randn(self.angular_dict.size, self.rank))
        self.register_buffer("active_rank_mask", torch.ones(self.rank))

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        left = self.spatial_dict(points[:, 0]) @ self.coeff_x
        right = self.angular_dict(points[:, 1]) @ self.coeff_mu
        return (left * right * self.active_rank_mask[None]).sum(dim=1) / math.sqrt(self.rank)

    def separable_factors(self, x: torch.Tensor, mu: torch.Tensor):
        left = (self.spatial_dict(x) @ self.coeff_x) * self.active_rank_mask[None]
        right = self.angular_dict(mu) @ self.coeff_mu
        return left, right

    @property
    def trainable_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
