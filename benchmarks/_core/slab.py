"""Physics-only separable solver for stationary continuous-angle transport."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss, legvander
import torch


from .model import DimensionWiseCP
from .slab_cases import TransportCase


def quadrature(case: TransportCase, order: int, device: torch.device):
    mu, weight = leggauss(order)
    vandermonde = legvander(mu, len(case.legendre_coefficients) - 1)
    kernel = (vandermonde * np.asarray(case.legendre_coefficients)[None, :]) @ vandermonde.T
    return (
        torch.tensor(mu, device=device, dtype=torch.float32),
        torch.tensor(weight, device=device, dtype=torch.float32),
        torch.tensor(kernel, device=device, dtype=torch.float32),
    )


def sample_x(
    case: TransportCase,
    count: int,
    device: torch.device,
    interface_fraction: float,
    width: float,
    seed: int | None = None,
) -> torch.Tensor:
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    interface_count = int(round(count * interface_fraction)) if case.material_edges else 0
    uniform_count = count - interface_count
    values = [torch.rand(uniform_count, device=device, generator=generator)]
    if interface_count:
        edges = torch.tensor(case.material_edges, device=device)
        selected = torch.randint(
            len(edges), (interface_count,), device=device, generator=generator
        )
        jitter = (
            2.0 * torch.rand(interface_count, device=device, generator=generator) - 1.0
        ) * width
        values.append((edges[selected] + jitter).clamp(0.0, 1.0))
    return torch.cat(values).reshape(-1)


def transport_residual(
    case: TransportCase,
    model: torch.nn.Module,
    x: torch.Tensor,
    mu: torch.Tensor,
    weight: torch.Tensor,
    kernel: torch.Tensor,
):
    if hasattr(model, "separable_factors"):
        return transport_residual_separable(case, model, x, mu, weight, kernel)
    nx, nmu = x.numel(), mu.numel()
    xx = x[:, None].expand(nx, nmu)
    mm = mu[None, :].expand(nx, nmu)
    points = torch.stack((xx, mm), dim=-1).reshape(-1, 2).requires_grad_(True)
    psi = physical_intensity(case, model, points)
    derivative = torch.autograd.grad(psi.sum(), points, create_graph=True)[0][:, 0]
    psi = psi.reshape(nx, nmu)
    derivative = derivative.reshape(nx, nmu)
    scattering, absorption = case.coefficients_torch(x)
    angular_integral = (psi * weight[None, :]) @ kernel.T
    residual = (
        mu[None, :] * derivative
        + (scattering + absorption)[:, None] * psi
        - 0.5 * scattering[:, None] * angular_integral
    )
    scale = (
        (scattering + absorption)[:, None].square() * psi.detach().square()
        + mu[None, :].square() * derivative.detach().square()
    ).mean()
    scale = scale.clamp_min(1.0)
    angular_mean_residual = 0.5 * (residual * weight[None, :]).sum(dim=1)
    # In the near-diffusion regime the isotropic collision eigenvalue is the
    # absorption fraction.  An unweighted least-squares residual therefore
    # under-penalizes precisely the scalar-flux error by this small spectral
    # gap.  The bounded inverse-gap factor is a residual preconditioner, not a
    # data term; it also enforces current conservation in pure-scattering S1.
    total = scattering + absorption
    isotropic_gap = absorption / total.clamp_min(1e-6)
    inverse_gap = 1.0 / (isotropic_gap + 0.05)
    moment_loss = (inverse_gap * angular_mean_residual).square().mean() / scale
    # AP-style micro--macro conditioning.  This is an algebraic decomposition
    # of the same transport residual, not a different output model: the mu
    # branch still supplies every continuous angular low-rank factor.
    macro = angular_mean_residual[:, None]
    macro_losses = [moment_loss]
    if len(case.legendre_coefficients) > 1:
        first_moment = 1.5 * (residual * mu[None, :] * weight[None, :]).sum(dim=1)
        macro = macro + first_moment[:, None] * mu[None, :]
        macro_losses.append(first_moment.square().mean() / scale)
    micro = residual - macro
    micro_scale = (residual.detach().square().mean()).clamp_min(1.0)
    micro_loss = micro.square().mean() / micro_scale
    ap_loss = torch.stack(macro_losses).mean() + 0.25 * micro_loss
    return (
        (residual.square().mean() / scale + case.moment_precondition_weight * ap_loss),
        residual,
        psi,
    )


def transport_residual_separable(
    case: TransportCase,
    model: torch.nn.Module,
    x: torch.Tensor,
    mu: torch.Tensor,
    weight: torch.Tensor,
    kernel: torch.Tensor,
):
    """Equivalent tensor-grid residual without repeated axis evaluations.

    This preserves the continuous-angle CP model and the same dense angular
    scattering matrix.  Only the execution order changes: X(x) and M(mu) are
    evaluated separately, then contracted into the quadrature grid.
    """
    x_unique = x.detach().clone().requires_grad_(True)
    (left, right), (left_x, _) = torch.func.jvp(
        lambda coordinate: model.separable_factors(coordinate, mu),
        (x_unique,),
        (torch.ones_like(x_unique),),
    )
    normalizer = getattr(model, "cp_normalizer", math.sqrt(model.rank))
    raw = (left @ right.T) / normalizer
    raw_x = (left_x @ right.T) / normalizer

    mm = mu[None, :]
    positive = mm > 0.0
    distance = torch.where(positive, x_unique[:, None], 1.0 - x_unique[:, None])
    distance_x = torch.where(positive, torch.ones_like(mm), -torch.ones_like(mm))
    if case.lifting_kind == "linear":
        lifting = torch.where(
            positive,
            torch.full_like(distance, case.left_inflow),
            torch.full_like(distance, case.right_inflow),
        )
        lifting_x = torch.zeros_like(lifting)
    elif case.lifting_kind == "uncollided":
        safe_mu = mm.abs().clamp_min(1e-6)
        tau_left = case.optical_depth_torch(x_unique, from_left=True)[:, None]
        tau_right = case.optical_depth_torch(x_unique, from_left=False)[:, None]
        lifting = torch.where(
            positive,
            case.left_inflow * torch.exp(-tau_left / safe_mu),
            case.right_inflow * torch.exp(-tau_right / safe_mu),
        )
        scattering, absorption = case.coefficients_torch(x_unique)
        total = (scattering + absorption)[:, None]
        lifting_x = torch.where(
            positive,
            -total * lifting / safe_mu,
            total * lifting / safe_mu,
        )
    else:
        raise ValueError(f"unknown transport lifting {case.lifting_kind!r}")

    psi = lifting + distance * raw
    derivative = lifting_x + distance_x * raw + distance * raw_x
    scattering, absorption = case.coefficients_torch(x_unique)
    angular_integral = (psi * weight[None, :]) @ kernel.T
    residual = (
        mm * derivative
        + (scattering + absorption)[:, None] * psi
        - 0.5 * scattering[:, None] * angular_integral
    )
    scale = (
        (
            (scattering + absorption)[:, None].square() * psi.detach().square()
            + mm.square() * derivative.detach().square()
        )
        .mean()
        .clamp_min(1.0)
    )
    angular_mean_residual = 0.5 * (residual * weight[None, :]).sum(dim=1)
    total = scattering + absorption
    isotropic_gap = absorption / total.clamp_min(1e-6)
    inverse_gap = 1.0 / (isotropic_gap + 0.05)
    moment_loss = (inverse_gap * angular_mean_residual).square().mean() / scale
    macro = angular_mean_residual[:, None]
    macro_losses = [moment_loss]
    if len(case.legendre_coefficients) > 1:
        first_moment = 1.5 * (residual * mm * weight[None, :]).sum(dim=1)
        macro = macro + first_moment[:, None] * mm
        macro_losses.append(first_moment.square().mean() / scale)
    micro = residual - macro
    micro_scale = residual.detach().square().mean().clamp_min(1.0)
    micro_loss = micro.square().mean() / micro_scale
    ap_loss = torch.stack(macro_losses).mean() + 0.25 * micro_loss
    loss = residual.square().mean() / scale + case.moment_precondition_weight * ap_loss
    return loss, residual, psi


def inflow_loss(case: TransportCase, model: torch.nn.Module, mu: torch.Tensor) -> torch.Tensor:
    """Diagnostic loss for the analytically hard-constrained inflow traces."""
    positive = mu > 0.0
    left = torch.stack((torch.zeros_like(mu[positive]), mu[positive]), dim=1)
    right = torch.stack((torch.ones_like(mu[~positive]), mu[~positive]), dim=1)
    return 0.5 * (
        (physical_intensity(case, model, left) - case.left_inflow).square().mean()
        + (physical_intensity(case, model, right) - case.right_inflow).square().mean()
    )


def physical_intensity(
    case: TransportCase, model: torch.nn.Module, points: torch.Tensor
) -> torch.Tensor:
    """Lift the raw separable field into an exact half-range inflow solution.

    For positive directions only the left trace is prescribed, hence the
    trainable correction is multiplied by ``x``.  For negative directions
    only the right trace is prescribed and the multiplier is ``1-x``.  This
    removes the thin, under-sampled boundary spikes admitted by a soft loss
    while leaving both outgoing traces free.
    """
    x, mu = points[:, 0], points[:, 1]
    positive = mu > 0.0
    distance = torch.where(positive, x, 1.0 - x)
    if case.lifting_kind == "linear":
        lifting = torch.where(
            positive,
            torch.full_like(x, case.left_inflow),
            torch.full_like(x, case.right_inflow),
        )
    elif case.lifting_kind == "uncollided":
        safe_mu = mu.abs().clamp_min(1e-6)
        tau_left = case.optical_depth_torch(x, from_left=True)
        tau_right = case.optical_depth_torch(x, from_left=False)
        lifting = torch.where(
            positive,
            case.left_inflow * torch.exp(-tau_left / safe_mu),
            case.right_inflow * torch.exp(-tau_right / safe_mu),
        )
    else:
        raise ValueError(f"unknown transport lifting {case.lifting_kind!r}")
    return lifting + distance * model(points)


def configure_mapping(
    model: DimensionWiseCP, path: Path | None, initialization: str, parameter: float
):
    if path is None:
        return None
    bank = torch.load(path, map_location="cpu", weights_only=False)
    for axis, branch in enumerate(model.branches):
        key = f"axis{axis}"
        mapping = bank["mappings"][key]
        if tuple(mapping.shape) != tuple(branch.mapping.shape):
            raise ValueError(f"{key} Mapping shape mismatch")
        branch.mapping.copy_(mapping.to(branch.mapping))
        if initialization == "zero":
            branch.latent.data.zero_()
        elif initialization == "mean":
            branch.latent.data.copy_(bank["initial_latents"][key].to(branch.latent))
        elif initialization == "parameter":
            decoder = bank["parameter_decoders"][key]
            powers = torch.as_tensor(parameter).pow(
                torch.arange(
                    decoder.shape[0],
                    dtype=decoder.dtype,
                )
            )
            branch.latent.data.copy_((powers @ decoder).to(branch.latent))
        elif initialization == "target_krylov":
            coordinates = bank.get("target_krylov_latents", {}).get(key)
            if coordinates is None:
                raise ValueError("mapping bank does not contain target Krylov initialization")
            branch.latent.data.copy_(coordinates.to(branch.latent))
    return bank


def active_count(model: DimensionWiseCP) -> int:
    return sum(branch.active_latent_count for branch in model.branches)


def set_initial_count(model: DimensionWiseCP, count: int) -> None:
    for branch in model.branches:
        active = min(count, branch.latent.numel())
        branch.active_latent_size.fill_(active)
        with torch.no_grad():
            branch.latent[active:].zero_()


def grow(model: DimensionWiseCP, count: int) -> bool:
    changed = False
    for branch in model.branches:
        old = int(branch.active_latent_size)
        new = min(branch.latent.numel(), old + count)
        branch.active_latent_size.fill_(new)
        changed = changed or new > old
    return changed


@torch.no_grad()
def reference_metrics(
    case: TransportCase,
    model: torch.nn.Module,
    path: Path,
    device: torch.device,
    chunk: int = 65536,
):
    data = np.load(path)
    x = torch.tensor(data["x"], device=device, dtype=torch.float32)
    mu = torch.tensor(data["mu"], device=device, dtype=torch.float32)
    weights = torch.tensor(data["weights"], device=device, dtype=torch.float32)
    reference = torch.tensor(data["psi"], device=device, dtype=torch.float32)
    points = torch.stack(torch.meshgrid(x, mu, indexing="ij"), dim=-1).reshape(-1, 2)
    pieces = [
        physical_intensity(case, model, points[start : start + chunk])
        for start in range(0, points.shape[0], chunk)
    ]
    prediction = torch.cat(pieces).reshape_as(reference)
    relative = torch.linalg.vector_norm(prediction - reference) / torch.linalg.vector_norm(
        reference
    ).clamp_min(1e-12)
    predicted_flux = prediction @ weights
    reference_flux = reference @ weights
    flux_relative = torch.linalg.vector_norm(
        predicted_flux - reference_flux
    ) / torch.linalg.vector_norm(reference_flux).clamp_min(1e-12)
    return float(relative), float(flux_relative)


def atomic_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)
