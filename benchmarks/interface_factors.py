from __future__ import annotations
import math
import torch
from torch import nn
from dimensionwise_12case.model import FixedFeatureDictionary
from stationary_transport.cases import TransportCase


class SobolevScaledSpatialBasis(nn.Module):
    """Pure 1D spatial basis dictionary with Sobolev derivative-norm scaling."""

    def __init__(self, case: TransportCase, variant: str = "sobolev_transport"):
        super().__init__()
        self.case = case
        self.variant = variant
        self.base_dict = FixedFeatureDictionary(
            case.feature_kinds[0], case.max_modes[0], case.bounds[0][0], case.bounds[0][1]
        )
        # Compute exact 1D Sobolev H^1/H^2 norm of each basis atom on [0, 1]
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
        # Relative wavenumber k_eff = ||f'|| / ||f||
        k_eff = h1 / l2
        k_curv = (h2 / l2).sqrt()
        if variant == "sobolev_p1":
            scale = 1.0 / (l2 * (1.0 + (k_eff / 6.0) ** 2) ** 0.65)
        elif variant == "sobolev_p15":
            scale = 1.0 / (l2 * (1.0 + (k_eff / 5.0) ** 2 + 0.05 * (k_curv / 5.0) ** 4) ** 0.75)
        elif variant == "sobolev_interface":
            scale = 1.0 / (l2 * (1.0 + (k_eff / 6.0) ** 2) ** 0.60)
        else:
            scale = 1.0 / l2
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

        # Add optical-depth polynomials & exponential attenuation basis
        polys = [u_tau, 2.0 * u_tau.square() - 1.0, 4.0 * u_tau.pow(3) - 3.0 * u_tau]
        exps = []
        for nu in (0.15, 0.35, 0.75, 1.5):
            exps.append(torch.exp(-tau_left / nu))
            exps.append(torch.exp(-tau_right / nu))
        extras = [torch.stack(polys + exps, dim=1)]

        if self.case.material_edges:
            edges = (0.0, *self.case.material_edges, 1.0)
            reg_feats = []
            for a, b in zip(edges[:-1], edges[1:]):
                xi = ((x - a) / (b - a)).clamp(0.0, 1.0)
                bubble = 4.0 * xi * (1.0 - xi)
                xi_sym = 2.0 * xi - 1.0
                reg_feats.extend(
                    [
                        bubble,
                        bubble * xi_sym,
                        bubble * (2.0 * xi_sym.square() - 1.0),
                        bubble * (4.0 * xi_sym.pow(3) - 3.0 * xi_sym),
                    ]
                )
            extras.append(torch.stack(reg_feats, dim=1))

        return torch.cat([base, *extras], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._raw(x) * self.col_scale[None, :]


class SobolevScaledAngularBasis(nn.Module):
    """Pure 1D angular basis dictionary with Legendre spectral scaling."""

    def __init__(self, max_mode: int = 32, variant: str = "sobolev_p1"):
        super().__init__()
        self.base_dict = FixedFeatureDictionary("collision_eigen", max_mode, -1.0, 1.0)
        ell = torch.arange(0, max_mode + 1, dtype=torch.float32)
        if variant == "sobolev_p1":
            scale = (1.0 + (ell / 3.5) ** 2) ** (-0.65)
        elif variant == "sobolev_p15":
            scale = (1.0 + (ell / 3.0) ** 2) ** (-0.85)
        else:
            scale = (1.0 + (ell / 4.0) ** 2) ** (-0.55)
        self.register_buffer("col_scale", scale)
        self.size = int(scale.numel())

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        return self.base_dict(mu) * self.col_scale[None, :]


class PureBasisTransportCP(nn.Module):
    """Pure basis-function coefficient-learning CP model (NO MLP)."""

    def __init__(self, case: TransportCase, rank: int = 16, variant: str = "sobolev_p1"):
        super().__init__()
        self.rank = int(rank)
        spatial_dict = SobolevScaledSpatialBasis(case, variant)
        angular_dict = SobolevScaledAngularBasis(case.max_modes[1], variant)
        self.branches = nn.ModuleList([nn.Module(), nn.Module()])
        self.spatial_dict = spatial_dict
        self.angular_dict = angular_dict
        self.coeff_x = nn.Parameter(0.02 * torch.randn(spatial_dict.size, self.rank))
        self.coeff_mu = nn.Parameter(0.02 * torch.randn(angular_dict.size, self.rank))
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
