"""Physics-only training on H1 and A1. Numerical references are used only for evaluation."""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import math
from pathlib import Path
import time

import torch
from torch import nn


from .baselines import build_baseline, parameter_counts
from .model import DimensionWiseCP


METHODS = (
    "vanilla_mlp_hardbc",
    "fourier_mlp_hardbc",
    "spinn_style_hardbc",
    "cp_pinn_hardbc",
    "piratenet_hardbc",
    "rfm_hardbc",
    "DimSpec-LR-Fixed",
    "DimSpec-LR-Auto",
)
BASELINE_NAMES = set(METHODS[:6])


class PhysicalField(nn.Module):
    """Apply the common hard boundary lift to an unconstrained backbone."""

    def __init__(self, raw: nn.Module, case):
        super().__init__()
        self.raw = raw
        self.case = case

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.case.boundary_lift(points) + self.case.boundary_envelope(points) * self.raw(
            points
        )


def sample(
    case, count: int, device: torch.device, seed: int | None = None, requires_grad: bool = True
) -> torch.Tensor:
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    unit = torch.rand(count, 2, device=device, generator=generator)
    lower = torch.tensor([item[0] for item in case.bounds], device=device)
    upper = torch.tensor([item[1] for item in case.bounds], device=device)
    return (lower + unit * (upper - lower)).requires_grad_(requires_grad)


def _gradient(
    value: torch.Tensor, points: torch.Tensor, create_graph: bool = True
) -> torch.Tensor:
    return torch.autograd.grad(value.sum(), points, create_graph=create_graph)[0]


def operator(case, model: nn.Module, points: torch.Tensor):
    points = points.requires_grad_(True)
    value = model(points)
    if isinstance(model, LiftOnly) and case.boundary_kind == "homogeneous":
        return value, torch.zeros_like(value)
    gradient = _gradient(value, points)
    if case.family == "helmholtz":
        second = []
        for axis in range(2):
            second.append(_gradient(gradient[:, axis], points)[:, axis])
        prediction = second[0] + second[1] + case.coefficient(points) * value
        return value, prediction
    diffusion = case.diffusion(points)
    flux = torch.einsum("nij,nj->ni", diffusion, gradient)
    divergence = torch.zeros_like(value)
    for axis in range(2):
        divergence = divergence + _gradient(flux[:, axis], points)[:, axis]
    prediction = -divergence
    if case.convection is not None:
        prediction = prediction + (case.convection(points) * gradient).sum(dim=1)
    if case.reaction is not None:
        prediction = prediction + case.reaction(points) * value
    return value, prediction


class LiftOnly(nn.Module):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def forward(self, points):
        return self.case.boundary_lift(points)


def locked_scale(case, points: torch.Tensor) -> torch.Tensor:
    forcing = case.forcing(points)
    if float(forcing.detach().square().mean()) > 1e-12:
        return forcing.square().mean().detach().clamp_min(1e-10)
    _, lift_operator = operator(case, LiftOnly(case), points)
    return lift_operator.square().mean().detach().clamp_min(1e-10)


def physics_loss(case, model, points, scale):
    _, prediction = operator(case, model, points)
    residual = prediction - case.forcing(points)
    value = residual.square().mean() / scale
    return value, residual.square().mean().sqrt()


def helmholtz_weak_loss(case, model, grid_size: int = 48, test_modes: int = 32):
    """Inverse-Laplacian-scaled weak residual for the curved-wave case.

    The test space and its normalization are fixed before training.  This is
    a physics loss: neither its construction nor checkpoint score uses the
    numerical reference field.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    (x0, x1), (y0, y1) = case.bounds
    ux = (torch.arange(grid_size, device=device, dtype=dtype) + 0.5) / grid_size
    uy = (torch.arange(grid_size, device=device, dtype=dtype) + 0.5) / grid_size
    x = x0 + (x1 - x0) * ux
    y = y0 + (y1 - y0) * uy
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    points = torch.stack((xx, yy), dim=-1).reshape(-1, 2).requires_grad_(True)
    value = model(points)
    gradient = _gradient(value, points)
    modes = torch.arange(1, test_modes + 1, device=device, dtype=dtype)
    x_phase = torch.pi * ux[:, None] * modes[None, :]
    y_phase = torch.pi * uy[:, None] * modes[None, :]
    basis_x, basis_y = torch.sin(x_phase), torch.sin(y_phase)
    derivative_x = (torch.pi * modes / (x1 - x0))[None, :] * torch.cos(x_phase)
    derivative_y = (torch.pi * modes / (y1 - y0))[None, :] * torch.cos(y_phase)
    grad_x = gradient[:, 0].reshape(grid_size, grid_size)
    grad_y = gradient[:, 1].reshape(grid_size, grid_size)
    reaction_source = (-case.coefficient(points) * value + case.forcing(points)).reshape(
        grid_size, grid_size
    )
    # Weak form of -(Delta u + q u - s)=0.  A common quadrature factor
    # cancels between residual and source normalization.
    residual_modes = (
        basis_y.T @ grad_x @ derivative_x
        + derivative_y.T @ grad_y @ basis_x
        + basis_y.T @ reaction_source @ basis_x
    ) / float(grid_size * grid_size)
    source_modes = (
        basis_y.T @ case.forcing(points).reshape(grid_size, grid_size) @ basis_x
    ) / float(grid_size * grid_size)
    eig_x = (torch.pi * modes / (x1 - x0)).square()[None, :]
    eig_y = (torch.pi * modes / (y1 - y0)).square()[:, None]
    inverse_scale = 1.0 / (1.0 + eig_x + eig_y)
    residual_scaled = residual_modes * inverse_scale
    source_scaled = source_modes * inverse_scale
    loss = residual_scaled.square().sum() / source_scaled.square().sum().detach().clamp_min(
        1e-12
    )
    return loss, residual_scaled.square().mean().sqrt()


def helmholtz_combined_loss(case, model, points, scale):
    weak, _ = helmholtz_weak_loss(case, model)
    strong, strong_rms = physics_loss(case, model, points, scale)
    return weak + 0.01 * strong, strong_rms


@torch.no_grad()
def relative_error(case, model, points):
    prediction = model(points)
    reference = case.reference(points)
    return float(
        torch.linalg.vector_norm(prediction - reference)
        / torch.linalg.vector_norm(reference).clamp_min(1e-12)
    )


def proxy_case(case, feature_kinds=None, max_modes=None, rank=None):
    # Baseline CaseModule applies an internal box envelope to names beginning
    # with A or family=helmholtz.  The proxy disables it so PhysicalField is
    # the single, identical boundary implementation for every method.
    return replace(
        case,
        name="X" + case.name[1:],
        family="anti_alignment",
        feature_kinds=feature_kinds or case.feature_kinds,
        max_modes=max_modes or case.max_modes,
        rank=rank or case.rank,
    )


def profiles(case):
    return {
        "compact_spectral": {
            "rank": 8,
            "feature_kinds": ("sine_pi", "sine_pi"),
            "max_modes": (24, 24),
        },
        "balanced_mixed": {
            "rank": 16,
            "feature_kinds": ("hybrid", "hybrid"),
            "max_modes": (32, 32),
        },
        "rich_mixed": {
            "rank": case.rank,
            "feature_kinds": case.feature_kinds,
            "max_modes": case.max_modes,
        },
    }


def build_model(
    case, method: str, seed: int, profile_name: str | None = None, cp_rank: int | None = None
):
    if method in BASELINE_NAMES:
        raw = build_baseline(method, proxy_case(case))
        return PhysicalField(raw, case), {"profile": "baseline"}
    if profile_name is None:
        profile_name = "rich_mixed"
    config = dict(profiles(case)[profile_name])
    if cp_rank is not None:
        config["rank"] = int(cp_rank)
    configured = proxy_case(case, **config)
    raw = DimensionWiseCP(
        configured,
        "trainable_coefficients",
        latent_fraction=1.0,
        seed=seed,
    )
    # Avoid an O(1) Helmholtz residual at initialization while retaining
    # nonzero products and gradients for every CP branch.
    with torch.no_grad():
        for branch in raw.branches:
            branch.base.mul_(0.05)
            branch.coefficient.copy_(branch.base)
    return PhysicalField(raw, case), {"profile": profile_name, **config}


def _diffusion_divergence(case, points):
    if case.diffusion is None:
        return None
    query = points.detach().clone().requires_grad_(True)
    matrix = case.diffusion(query)
    if not matrix.requires_grad:
        return torch.zeros(query.shape[0], 2, device=query.device, dtype=query.dtype)
    divergence = torch.zeros(query.shape[0], 2, device=query.device, dtype=query.dtype)
    for j in range(2):
        for i in range(2):
            derivative = torch.autograd.grad(
                matrix[:, i, j].sum(),
                query,
                create_graph=False,
                retain_graph=True,
            )[0][:, i]
            divergence[:, j] += derivative
    return divergence.detach()


def fit_rfm(case, model: PhysicalField, points: torch.Tensor, ridge: float = 1e-7):
    """Physics-only linear collocation for the common hard-lifted RFM."""
    from torch.func import jacfwd, vmap

    raw = model.raw

    def feature_vector(point):
        query = point[None, :]
        return case.boundary_envelope(query)[:, None][0] * raw.linear_features(query)[0]

    values = vmap(feature_vector)(points)
    jacobian = vmap(jacfwd(feature_vector))(points)
    hessian = vmap(jacfwd(jacfwd(feature_vector)))(points)
    if case.family == "helmholtz":
        design = (
            hessian.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            + case.coefficient(points)[:, None] * values
        )
    else:
        diffusion = case.diffusion(points)
        div_diffusion = _diffusion_divergence(case, points)
        design = -(hessian * diffusion[:, None, :, :]).sum(dim=(-2, -1))
        design = design - (jacobian * div_diffusion[:, None, :]).sum(dim=-1)
        if case.convection is not None:
            design = design + (jacobian * case.convection(points)[:, None, :]).sum(dim=-1)
        if case.reaction is not None:
            design = design + case.reaction(points)[:, None] * values
    lift_points = points.detach().clone().requires_grad_(True)
    _, lift_operator = operator(case, LiftOnly(case), lift_points)
    target = case.forcing(points) - lift_operator.detach()
    scale = design.square().mean(dim=0).sqrt().clamp_min(1e-9)
    equilibrated = (design / scale).double()
    target64 = target.double()
    gram = equilibrated.T @ equilibrated
    rhs = equilibrated.T @ target64
    identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    normalized = torch.linalg.solve(
        gram + ridge * gram.diagonal().mean().clamp_min(1e-12) * identity,
        rhs,
    )
    solution = (normalized / scale.double()).to(points.dtype)
    raw.set_linear_solution(solution)
    residual = design @ solution - target
    return {
        "relative_collocation_residual": float(
            torch.linalg.vector_norm(residual.detach())
            / torch.linalg.vector_norm(target.detach()).clamp_min(1e-12)
        ),
        "collocation_points": int(points.shape[0]),
        "ridge": ridge,
    }


def train_once(
    case,
    method,
    seed,
    device,
    steps,
    lr,
    batch,
    validation_points,
    validation_scale,
    evaluation_points,
    eval_every,
    profile_name=None,
    cp_rank=None,
    save_dir: Path | None = None,
    save_checkpoint=True,
    evaluate_reference: bool = True,
    evaluate_reference_trajectory: bool = False,
    initial_checkpoint: Path | None = None,
    lr_schedule: str = "cosine",
    stage_fraction: float = 0.4,
    stage_lr_ratio: float = 0.1,
    helmholtz_loss_kind: str = "combined",
    effective_lr_override: float | None = None,
):
    torch.manual_seed(seed)
    model, profile = build_model(case, method, seed, profile_name, cp_rank)
    model = model.to(device)
    if initial_checkpoint is not None:
        payload = torch.load(initial_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(payload["model"] if "model" in payload else payload)
    trainable, fixed = parameter_counts(model)
    effective_lr = 1.0e-3 if method == "piratenet_hardbc" else lr
    if effective_lr_override is not None:
        effective_lr = effective_lr_override
    optimizer = torch.optim.Adam(model.parameters(), lr=effective_lr)
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, steps),
            eta_min=effective_lr * 0.05,
        )
        first_stage_steps = steps
    elif lr_schedule == "two_stage":
        first_stage_steps = max(1, min(steps - 1, round(steps * stage_fraction)))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=first_stage_steps,
            eta_min=effective_lr * stage_lr_ratio,
        )
    else:
        raise ValueError(f"unknown learning-rate schedule {lr_schedule!r}")
    best_score, best_row, best_state = math.inf, None, None
    history = []
    started = time.perf_counter()
    prefit = None
    actual_steps = steps
    if method == "rfm_hardbc":
        fitting = sample(case, max(4096, batch * 2), device, seed + 700001)
        prefit = fit_rfm(case, model, fitting)
        actual_steps = 0
    for step in range(actual_steps + 1):
        if step:
            if case.family == "helmholtz":
                points = sample(case, batch, device)
                scale = locked_scale(case, points)
                loss, _ = (
                    physics_loss(case, model, points, scale)
                    if helmholtz_loss_kind == "strong"
                    else helmholtz_combined_loss(case, model, points, scale)
                )
            else:
                points = sample(case, batch, device)
                scale = locked_scale(case, points)
                loss, _ = physics_loss(case, model, points, scale)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            optimizer.step()
            scheduler.step()
            if lr_schedule == "two_stage" and step == first_stage_steps:
                second_lr = effective_lr * stage_lr_ratio
                for group in optimizer.param_groups:
                    group["lr"] = second_lr
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, steps - first_stage_steps),
                    eta_min=effective_lr * 0.005,
                )
        if step not in (0, 1, actual_steps) and step % eval_every:
            continue
        if case.family == "helmholtz":
            validation_loss, residual_rms = (
                physics_loss(case, model, validation_points, validation_scale)
                if helmholtz_loss_kind == "strong"
                else helmholtz_combined_loss(
                    case,
                    model,
                    validation_points,
                    validation_scale,
                )
            )
        else:
            validation_loss, residual_rms = physics_loss(
                case,
                model,
                validation_points,
                validation_scale,
            )
        row = {
            "step": step,
            "physics_validation": float(validation_loss.detach()),
            "residual_rms": float(residual_rms.detach()),
            "relative_l2_evaluation_only": None,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "seconds": time.perf_counter() - started,
        }
        if evaluate_reference_trajectory:
            # Evaluation-only diagnostic for multi-budget curves.  It never
            # participates in optimization, scheduling, or checkpoint choice.
            row["relative_l2_evaluation_only"] = relative_error(case, model, evaluation_points)
        history.append(row)
        if row["physics_validation"] < best_score:
            best_score, best_row = row["physics_validation"], row
            if save_checkpoint:
                best_state = copy.deepcopy(model.state_dict())
    if best_row is None:
        raise RuntimeError("no checkpoint was evaluated")
    if evaluate_reference:
        if best_state is not None:
            model.load_state_dict(best_state)
        posthoc_error = relative_error(case, model, evaluation_points)
        best_row["relative_l2_evaluation_only"] = posthoc_error
        for row in history:
            if row["step"] == best_row["step"]:
                row["relative_l2_evaluation_only"] = posthoc_error
                break
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / "history.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in history)
        )
        if best_state is not None:
            torch.save(
                {"model": best_state, "row": best_row, "profile": profile},
                save_dir / "best_physics.pt",
            )
    return {
        "best_row": best_row,
        "history": history,
        "model": model,
        "profile": profile,
        "trainable_parameters": trainable,
        "fixed_parameters": fixed,
        "seconds": time.perf_counter() - started,
        "actual_optimizer_steps": actual_steps,
        "rfm_prefit": prefit,
    }
