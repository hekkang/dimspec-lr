"""Branch selection and two-level capacity routing for static A/S PDEs."""

from __future__ import annotations

import math
from dataclasses import replace

import torch


from .two_level_capacity_routing import RoutedDimensionWiseCP
from .model import DimensionWiseCP
from .cdr_cases import get_case as get_anisotropic_case
from .cdr import (
    boundary_loss,
    build_inverse_symbol_target,
    inverse_symbol_loss,
    physics_loss as anisotropic_physics_loss,
    operator as anisotropic_operator,
    reference_metric,
    sample as sample_anisotropic,
)
from .slab_cases import get_case as get_transport_case
from .slab import (
    inflow_loss,
    quadrature,
    reference_metrics,
    sample_x,
    transport_residual,
)


PROFILES = ("compact", "aligned", "rich")


def profile_case(case, profile):
    factor = {"compact": 0.5, "aligned": 1.0, "rich": 1.5}[profile]
    modes = tuple(max(2, int(math.ceil(value * factor))) for value in case.max_modes)
    return replace(case, max_modes=modes)


def candidate_cases(case, args):
    """Return physics-routed capacity/basis candidates for the probe stage."""
    if args.family != "transport" or not args.transport_branch_search:
        return {profile: profile_case(case, profile) for profile in PROFILES}
    candidates = {}
    for profile in ("compact", "aligned"):
        sized = profile_case(case, profile)
        for angular in ("collision_eigen", "half_range_chebyshev"):
            label = f"{profile}_{angular}"
            candidates[label] = replace(
                sized,
                feature_kinds=(sized.feature_kinds[0], angular),
            )
    return candidates


def build(
    case, seed, routed=False, gate_initial=3.0, base_scale=0.01, capacity_routing="two_level"
):
    base = DimensionWiseCP(case, "trainable_coefficients", 1.0, seed)
    with torch.no_grad():
        for branch in base.branches:
            branch.base.mul_(base_scale)
            branch.coefficient.copy_(branch.base)
    route_atoms = capacity_routing in {"atom", "two_level"}
    route_ranks = capacity_routing in {"rank", "two_level"}
    return (
        RoutedDimensionWiseCP(base, gate_initial, route_atoms, route_ranks) if routed else base
    )


def physics_projected_cp_initialization(
    case, model, points_per_axis: int, ridge: float
) -> dict:
    """Initialize A3 factors from a PDE-only tensor-product Galerkin solve.

    The linear PDE is applied to every product of fixed one-dimensional
    dictionary atoms.  A regularized least-squares solve against the known
    forcing produces a coefficient matrix, whose truncated SVD initializes
    the CP factors.  No exact/reference solution enters this calculation.
    """
    if case.name != "A3" or len(model.branches) != 2:
        raise ValueError("physics-projected initialization is currently for A3")
    device = next(model.parameters()).device
    q = int(points_per_axis)
    coordinate = (
        (torch.arange(q, device=device, dtype=torch.float32) + 0.5) / q
    ).requires_grad_(True)

    def frame(branch):
        values = branch.dictionary(coordinate)
        first = []
        for atom in range(values.shape[1]):
            first.append(
                torch.autograd.grad(values[:, atom].sum(), coordinate, retain_graph=True)[0]
            )
        return (
            values.detach(),
            torch.stack(first, dim=1).detach(),
            branch.dictionary.second_derivative(coordinate).detach(),
        )

    x0, x1, x2 = frame(model.branches[0])
    y0, y1, y2 = frame(model.branches[1])
    probe = torch.zeros((1, 2), device=device)
    diffusion = case.diffusion(probe)[0]
    convection = case.convection(probe)[0]
    reaction = case.reaction(probe)[0]

    def outer(left, right):
        return torch.einsum("ia,jb->ijab", left, right)

    design = (
        -diffusion[0, 0] * outer(x2, y0)
        - 2.0 * diffusion[0, 1] * outer(x1, y1)
        - diffusion[1, 1] * outer(x0, y2)
        + convection[0] * outer(x1, y0)
        + convection[1] * outer(x0, y1)
        + reaction * outer(x0, y0)
    ).reshape(q * q, -1)
    xx, yy = torch.meshgrid(coordinate.detach(), coordinate.detach(), indexing="ij")
    grid = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
    forcing = case.forcing(grid).detach()
    gram = design.T @ design
    regularizer = float(ridge) * gram.diagonal().mean().clamp_min(1e-12)
    solution = torch.linalg.solve(
        gram + regularizer * torch.eye(gram.shape[0], device=device),
        design.T @ forcing,
    )
    coefficient = solution.reshape(x0.shape[1], y0.shape[1])
    u, singular, vh = torch.linalg.svd(coefficient, full_matrices=False)
    retained = min(model.rank, singular.numel())
    factor_scale = (singular[:retained] * math.sqrt(model.rank)).sqrt()
    with torch.no_grad():
        for branch in model.branches:
            branch.coefficient.zero_()
        model.branches[0].coefficient[:, :retained].copy_(u[:, :retained] * factor_scale[None])
        model.branches[1].coefficient[:, :retained].copy_(vh[:retained].T * factor_scale[None])
    residual = design @ coefficient.reshape(-1) - forcing
    return {
        "kind": "PDE_operator_projection_plus_truncated_SVD",
        "points_per_axis": q,
        "ridge": float(ridge),
        "retained_singular_values": retained,
        "projected_relative_residual": float(residual.norm() / forcing.norm().clamp_min(1e-12)),
        "leading_singular_values": singular[:8].detach().cpu().tolist(),
        "reference_used": False,
    }


def transport_projected_cp_initialization(
    case, model, x_count: int, ridge: float, mu, weight, kernel
) -> dict:
    """PDE-only Galerkin/SVD initialization for stationary transport.

    The hard inflow lift is kept fixed.  We assemble the linear transport
    operator applied to every tensor product of the spatial and angular
    dictionaries, solve for the raw correction coefficients, and truncate
    that coefficient matrix to the preallocated CP rank.  No reference
    intensity or scalar flux is read.
    """
    if len(model.branches) != 2:
        raise ValueError("transport projection requires x and mu branches")
    device = next(model.parameters()).device
    x = (
        sample_x(case, int(x_count), device, 0.35, 0.015, seed=2026080101)
        .sort()
        .values.requires_grad_(True)
    )
    spatial = model.branches[0].dictionary(x)
    spatial_first = []
    for atom in range(spatial.shape[1]):
        spatial_first.append(
            torch.autograd.grad(spatial[:, atom].sum(), x, retain_graph=True)[0]
        )
    spatial_first = torch.stack(spatial_first, dim=1)
    angular = model.branches[1].dictionary(mu)

    positive = mu > 0.0
    distance = torch.where(positive[None], x[:, None], 1.0 - x[:, None])
    distance_first = torch.where(
        positive[None], torch.ones_like(distance), -torch.ones_like(distance)
    )
    correction = (
        distance[:, :, None, None] * spatial[:, None, :, None] * angular[None, :, None, :]
    )
    correction_first = (
        distance_first[:, :, None] * spatial[:, None, :]
        + distance[:, :, None] * spatial_first[:, None, :]
    )[:, :, :, None] * angular[None, :, None, :]
    weighted_kernel = kernel * weight[None, :]
    correction_scatter = torch.einsum("xkab,jk->xjab", correction, weighted_kernel)
    scattering, absorption = case.coefficients_torch(x)
    total = scattering + absorption
    design = (
        mu[None, :, None, None] * correction_first
        + total[:, None, None, None] * correction
        - 0.5 * scattering[:, None, None, None] * correction_scatter
    )

    xx = x[:, None].expand(-1, mu.numel())
    mm = mu[None, :].expand(x.numel(), -1)
    safe_mu = mm.abs().clamp_min(1e-6)
    if case.lifting_kind == "linear":
        lifting = torch.where(
            mm > 0.0,
            torch.full_like(xx, case.left_inflow),
            torch.full_like(xx, case.right_inflow),
        )
        lifting_first = torch.zeros_like(lifting)
    elif case.lifting_kind == "uncollided":
        tau_left = case.optical_depth_torch(x, True)[:, None]
        tau_right = case.optical_depth_torch(x, False)[:, None]
        lifting = torch.where(
            mm > 0.0,
            case.left_inflow * torch.exp(-tau_left / safe_mu),
            case.right_inflow * torch.exp(-tau_right / safe_mu),
        )
        lifting_first = torch.where(
            mm > 0.0,
            -total[:, None] * lifting / safe_mu,
            total[:, None] * lifting / safe_mu,
        )
    else:
        raise ValueError(case.lifting_kind)
    lifting_scatter = (lifting * weight[None, :]) @ kernel.T
    lifting_residual = (
        mm * lifting_first
        + total[:, None] * lifting
        - 0.5 * scattering[:, None] * lifting_scatter
    )

    matrix = design.reshape(x.numel() * mu.numel(), -1).detach()
    target = -lifting_residual.reshape(-1).detach()
    gram = matrix.T @ matrix
    regularizer = float(ridge) * gram.diagonal().mean().clamp_min(1e-12)
    coefficient = torch.linalg.solve(
        gram + regularizer * torch.eye(gram.shape[0], device=device),
        matrix.T @ target,
    ).reshape(spatial.shape[1], angular.shape[1])
    left, singular, vh = torch.linalg.svd(coefficient, full_matrices=False)
    retained = min(model.rank, singular.numel())
    factor_scale = (singular[:retained] * math.sqrt(model.rank)).sqrt()
    with torch.no_grad():
        for branch in model.branches:
            branch.coefficient.zero_()
        model.branches[0].coefficient[:, :retained].copy_(
            left[:, :retained] * factor_scale[None]
        )
        model.branches[1].coefficient[:, :retained].copy_(vh[:retained].T * factor_scale[None])
    projected = matrix @ coefficient.reshape(-1) - target
    return {
        "kind": "transport_operator_projection_plus_truncated_SVD",
        "x_points": int(x.numel()),
        "angular_quadrature": int(mu.numel()),
        "ridge": float(ridge),
        "retained_singular_values": retained,
        "projected_relative_residual": float(projected.norm() / target.norm().clamp_min(1e-12)),
        "leading_singular_values": singular[:8].detach().cpu().tolist(),
        "reference_used": False,
    }


class StaticProblem:
    def __init__(self, args, device):
        self.args, self.device = args, device
        if args.family == "anisotropic":
            original = get_anisotropic_case(args.case, args.task_parameter)
            self.case = replace(
                original,
                rank=max(1, int(round(original.rank * args.rank_multiplier))),
            )
            self.validation = sample_anisotropic(args.validation, device, 2026072801)
            self.evaluation = sample_anisotropic(
                args.evaluation, device, 2026072802, requires_grad=False
            )
            self.mu = self.weight = self.kernel = None
            self.inverse_targets = {}
        else:
            original = get_transport_case(args.case, args.task_parameter)
            self.case = replace(
                original,
                rank=max(1, int(round(original.rank * args.rank_multiplier))),
            )
            self.mu, self.weight, self.kernel = quadrature(
                self.case, args.quadrature_order, device
            )
            self.validation = sample_x(
                self.case,
                args.validation_x,
                device,
                args.interface_fraction,
                args.interface_width,
                seed=2026072811,
            )
            self.evaluation = None

    def anisotropic_hminus1_loss(self, case, model):
        """Inverse-symbol weighted residual on a fixed sine test frame.

        This is a negative-Sobolev physics norm, not a solution-data term.
        It prevents large eigenvalues of a rotated anisotropic operator from
        dominating the objective and restores sensitivity to flux/solution
        shape.  The reference solution is never evaluated here.
        """
        q = int(self.args.spectral_points_per_axis)
        key = ("hminus1", q)
        if key not in self.inverse_targets:
            coordinate = (torch.arange(q, device=self.device, dtype=torch.float32) + 0.5) / q
            xx, yy = torch.meshgrid(coordinate, coordinate, indexing="ij")
            grid = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
            modes = torch.arange(1, q + 1, device=self.device, dtype=torch.float32)
            basis = torch.sin(torch.pi * coordinate[:, None] * modes[None])
            diffusion = case.diffusion(grid[:1])[0]
            convection = case.convection(grid[:1])[0]
            reaction = case.reaction(grid[:1])[0]
            kx = torch.pi * modes[:, None]
            ky = torch.pi * modes[None, :]
            # Positive symbol majorant for both signs generated by a sine
            # test frame.  It includes rotated diffusion and convection.
            elliptic = (
                diffusion[0, 0] * kx.square()
                + diffusion[1, 1] * ky.square()
                + 2.0 * diffusion[0, 1].abs() * kx * ky
                + reaction
            )
            symbol = torch.sqrt(
                elliptic.square()
                + (convection[0].abs() * kx + convection[1].abs() * ky).square()
            ).clamp_min(1e-6)
            forcing = case.forcing(grid).reshape(q, q)
            forcing_coeff = basis.T @ forcing @ basis
            scale = (forcing_coeff / symbol).square().sum().clamp_min(1e-12)
            self.inverse_targets[key] = {
                "grid": grid,
                "basis": basis,
                "symbol": symbol,
                "scale": scale.detach(),
            }
        target = self.inverse_targets[key]
        grid = target["grid"].detach().clone().requires_grad_(True)
        _, prediction = anisotropic_operator(case, model, grid)
        residual = (prediction - case.forcing(grid)).reshape(q, q)
        coefficients = target["basis"].T @ residual @ target["basis"]
        return (coefficients / target["symbol"]).square().sum() / target["scale"]

    def sample(self, case, count=None):
        if self.args.family == "anisotropic":
            return sample_anisotropic(count or self.args.batch, self.device)
        return sample_x(
            case,
            count or self.args.batch_x,
            self.device,
            self.args.interface_fraction,
            self.args.interface_width,
        )

    def loss(self, case, model, points, deterministic=False):
        if self.args.family == "anisotropic":
            if case.feature_kinds == ("sine_pi", "sine_pi"):
                key = tuple(case.max_modes)
                if key not in self.inverse_targets:
                    self.inverse_targets[key] = build_inverse_symbol_target(
                        case, self.args.spectral_points_per_axis, self.device
                    )
                target = self.inverse_targets[key]
                if isinstance(model, RoutedDimensionWiseCP):
                    left, right = model.effective_coefficients_by_axis()
                    coefficients = left @ right.T / math.sqrt(model.rank)
                    dx, dy = target["derivative_x"], target["derivative_y"]
                    diffusion = target["diffusion"]
                    operator_coefficients = target["diagonal"] * coefficients
                    operator_coefficients = operator_coefficients - 2.0 * diffusion[0, 1] * (
                        dx @ coefficients @ dy.T
                    )
                    operator_coefficients = (
                        operator_coefficients
                        + target["convection"][0] * (dx @ coefficients)
                        + target["convection"][1] * (coefficients @ dy.T)
                    )
                    spectral_residual = operator_coefficients - target["forcing"]
                    preconditioned = spectral_residual / target["diagonal"]
                    scale = (
                        (target["forcing"] / target["diagonal"]).square().sum().clamp_min(1e-12)
                    )
                    pde = preconditioned.square().sum() / scale
                else:
                    pde, _ = inverse_symbol_loss(model, target)
            elif case.name == "A3" and self.args.anisotropic_loss != "pointwise":
                hminus = self.anisotropic_hminus1_loss(case, model)
                if self.args.anisotropic_loss == "hminus1":
                    pde = hminus
                else:
                    pointwise, _ = anisotropic_physics_loss(case, model, points)
                    pde = hminus + self.args.anisotropic_pointwise_weight * pointwise
            else:
                pde, _ = anisotropic_physics_loss(case, model, points)
            boundary = boundary_loss(
                case,
                model,
                self.args.boundary_batch,
                self.device,
                2026072803 if deterministic else None,
            )
        else:
            pde, _, _ = transport_residual(
                case, model, points, self.mu, self.weight, self.kernel
            )
            boundary = inflow_loss(case, model, self.mu)
        return pde + self.args.boundary_weight * boundary, pde, boundary

    def metric(self, case, model):
        if self.args.family == "anisotropic":
            relative = reference_metric(case, model, self.evaluation)
            return {"relative_l2": relative}
        relative, flux = reference_metrics(case, model, self.args.reference, self.device)
        return {"relative_l2": relative, "scalar_flux_relative_l2": flux}
