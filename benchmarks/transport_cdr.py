#!/usr/bin/env python3
"""Train a locked paper baseline for A and S cases.

The reference is evaluation-only.  Training and checkpoint selection use the
same physical residual and exact boundary/inflow lift as the true-CP runs.
"""

from __future__ import annotations

from types import SimpleNamespace
import copy
import json
import math
import time
from pathlib import Path

import torch


from dimensionwise_12case.baseline_models import (  # noqa: E402
    build_baseline,
    fit_rfm_linear_pde,
    parameter_counts,
)
from steady_anisotropic.cases import get_case as get_a_case  # noqa: E402
from steady_anisotropic.train import (  # noqa: E402
    boundary_loss,
    physics_loss,
    reference_metric,
    sample,
)
from stationary_transport.cases import get_case as get_s_case  # noqa: E402
from stationary_transport.train import (  # noqa: E402
    inflow_loss,
    physical_intensity,
    quadrature,
    reference_metrics,
    sample_x,
    transport_residual,
)


def fit_rfm_transport(model, case, x, mu, weight, kernel, ridge=1e-6):
    """Physics-only linear RFM solve for the stationary transport operator."""
    from torch.func import jacfwd, vmap

    nx, nmu = x.numel(), mu.numel()
    xx = x[:, None].expand(nx, nmu)
    mm = mu[None, :].expand(nx, nmu)
    points = torch.stack((xx, mm), dim=-1).reshape(-1, 2)

    def single_columns(point):
        return model.linear_features(point[None, :])[0]

    columns = vmap(single_columns)(points)
    derivatives = vmap(jacfwd(single_columns))(points)[:, :, 0]
    feature_count = columns.shape[1]
    columns = columns.reshape(nx, nmu, feature_count)
    derivatives = derivatives.reshape(nx, nmu, feature_count)
    distance = torch.where(mm > 0.0, xx, 1.0 - xx)
    psi_columns = distance[:, :, None] * columns
    derivative_columns = (
        torch.where(mm > 0.0, torch.ones_like(mm), -torch.ones_like(mm))[:, :, None] * columns
        + distance[:, :, None] * derivatives
    )
    scattering, absorption = case.coefficients_torch(x)
    total = scattering + absorption
    angular_columns = torch.einsum(
        "xmf,km->xkf",
        psi_columns * weight[None, :, None],
        kernel,
    )
    design = (
        mu[None, :, None] * derivative_columns
        + total[:, None, None] * psi_columns
        - 0.5 * scattering[:, None, None] * angular_columns
    )

    lifting_points = points.detach().clone().requires_grad_(True)

    def zero_model(value):
        return torch.zeros(value.shape[0], device=value.device, dtype=value.dtype)

    lifting = physical_intensity(case, zero_model, lifting_points)
    if lifting.requires_grad:
        lifting_derivative = torch.autograd.grad(
            lifting.sum(),
            lifting_points,
            create_graph=False,
        )[0][:, 0]
    else:
        lifting_derivative = torch.zeros_like(lifting)
    lifting = lifting.reshape(nx, nmu)
    lifting_derivative = lifting_derivative.reshape(nx, nmu)
    angular_lifting = (lifting * weight[None, :]) @ kernel.T
    affine = (
        mu[None, :] * lifting_derivative
        + total[:, None] * lifting
        - 0.5 * scattering[:, None] * angular_lifting
    )
    design = design.reshape(-1, feature_count)
    target = -affine.reshape(-1)
    column_scale = design.square().mean(dim=0).sqrt().clamp_min(1e-8)
    equilibrated = (design / column_scale).double()
    target64 = target.double()
    gram = equilibrated.T @ equilibrated
    rhs = equilibrated.T @ target64
    identity = torch.eye(gram.shape[0], device=gram.device, dtype=gram.dtype)
    normalized = torch.linalg.solve(
        gram + ridge * gram.diagonal().mean().clamp_min(1e-12) * identity,
        rhs,
    )
    solution = (normalized / column_scale.double()).to(x.dtype)
    model.set_linear_solution(solution)
    residual = design @ solution - target
    return {
        "collocation_points": int(design.shape[0]),
        "ridge": float(ridge),
        "relative_collocation_residual": float(
            torch.linalg.vector_norm(residual)
            / torch.linalg.vector_norm(target).clamp_min(1e-12)
        ),
    }


def atomic_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, default=str))
    temporary.replace(path)


def run(args: SimpleNamespace) -> None:
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    family = "steady_anisotropic" if args.case.startswith("A") else "stationary_transport"
    case = get_a_case(args.case) if family == "steady_anisotropic" else get_s_case(args.case)
    model = build_baseline(args.method, case).to(device)
    trainable, fixed = parameter_counts(model)
    effective_lr = 1e-3 if args.method == "piratenet_hardbc" else args.lr
    if getattr(args, "effective_lr", None) is not None:
        effective_lr = args.effective_lr
    optimizer = torch.optim.Adam(model.parameters(), lr=effective_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.steps,
        eta_min=effective_lr * 0.05,
    )
    output_root = args.output
    output = output_root / family / case.name / args.method / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists() and not args.overwrite:
        raise FileExistsError(output)
    history_file = output / "history.jsonl"
    history_file.write_text("")

    if family == "steady_anisotropic":
        validation = sample(args.validation, device, args.seed + 800001)
        evaluation = sample(args.evaluation, device, args.seed + 800002, requires_grad=False)

        def train_objective():
            points = sample(args.batch, device)
            pde, _ = physics_loss(case, model, points)
            boundary = boundary_loss(case, model, args.boundary_batch, device)
            return pde + args.boundary_weight * boundary, pde, boundary

        def validate():
            pde, _ = physics_loss(case, model, validation)
            boundary = boundary_loss(
                case,
                model,
                args.boundary_batch,
                device,
                args.seed + 800003,
            )
            relative = reference_metric(case, model, evaluation)
            return pde + args.boundary_weight * boundary, pde, boundary, relative, None

        reference = None
    else:
        mu, weight, kernel = quadrature(case, args.quadrature_order, device)
        validation_x = sample_x(
            case,
            args.validation_x,
            device,
            args.interface_fraction,
            args.interface_width,
            seed=args.seed + 810001,
        )
        reference = Path(args.reference_file)
        if not reference.exists():
            raise FileNotFoundError(reference)

        def transport_objective(x):
            pde, _, _ = transport_residual(case, model, x, mu, weight, kernel)
            boundary = inflow_loss(case, model, mu)
            return pde + args.boundary_weight * boundary, pde, boundary

        def train_objective():
            x = sample_x(
                case, args.batch_x, device, args.interface_fraction, args.interface_width
            )
            return transport_objective(x)

        def validate():
            locked, pde, boundary = transport_objective(validation_x)
            angular, flux = reference_metrics(case, model, reference, device)
            return locked, pde, boundary, angular, flux

    prefit_started = time.perf_counter()
    rfm_prefit = None
    if family == "steady_anisotropic" and args.method == "rfm_hardbc":
        fitting_points = sample(max(4096, args.batch * 2), device, args.seed + 700011)
        rfm_prefit = fit_rfm_linear_pde(model, case, fitting_points)
    elif family == "stationary_transport" and args.method == "rfm_hardbc":
        fitting_x = sample_x(
            case,
            max(128, args.validation_x),
            device,
            args.interface_fraction,
            args.interface_width,
            seed=args.seed + 700011,
        )
        rfm_prefit = fit_rfm_transport(
            model,
            case,
            fitting_x,
            mu,
            weight,
            kernel,
        )
    prefit_seconds = time.perf_counter() - prefit_started
    configuration = {
        **vars(args),
        "family": family,
        "output": str(output),
        "reference": None if reference is None else str(reference),
        "trainable_parameters": trainable,
        "fixed_parameters": fixed,
        "selection": "physics_only",
        "reference_role": "evaluation_only",
        "dataloss": False,
        "boundary_protocol": "hard",
        "effective_learning_rate": effective_lr,
        "rfm_physics_collocation_prefit": rfm_prefit,
        "rfm_prefit_seconds": prefit_seconds,
        "actual_optimizer_steps": (0 if rfm_prefit else args.steps),
    }
    atomic_json(output / "configuration.json", configuration)

    best_physics, best_row, best_state = math.inf, None, None
    started = time.perf_counter()
    actual_steps = 0 if rfm_prefit is not None else args.steps
    for step in range(actual_steps + 1):
        loss, pde, boundary = train_objective()
        if step:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
        if step not in (0, 1, args.steps) and step % args.eval_every:
            continue
        locked, val_pde, val_boundary, relative, flux = validate()
        row = {
            "step": step,
            "loss": float(loss.detach()),
            "pde": float(pde.detach()),
            "boundary": float(boundary.detach()),
            "physics_validation": float(locked.detach()),
            "validation_pde": float(val_pde.detach()),
            "validation_boundary": float(val_boundary.detach()),
            "relative_l2_evaluation_only": relative,
            "scalar_flux_relative_l2_evaluation_only": flux,
            "seconds": prefit_seconds + time.perf_counter() - started,
        }
        with history_file.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
        if row["physics_validation"] < best_physics:
            best_physics, best_row = row["physics_validation"], row
            best_state = copy.deepcopy(model.state_dict())
            torch.save(
                {"model": best_state, "row": row, "configuration": configuration},
                output / "best_physics.pt",
            )

    if best_row is None:
        raise RuntimeError("no physics-selected checkpoint")
    summary = {
        "family": family,
        "case": case.name,
        "method": args.method,
        "seed": args.seed,
        "best_step": best_row["step"],
        "physics_validation": best_row["physics_validation"],
        "physics_selected_relative_l2": best_row["relative_l2_evaluation_only"],
        "physics_selected_scalar_flux_relative_l2": best_row[
            "scalar_flux_relative_l2_evaluation_only"
        ],
        "trainable_parameters": trainable,
        "fixed_parameters": fixed,
        "seconds": prefit_seconds + time.perf_counter() - started,
        "rfm_physics_collocation_prefit": rfm_prefit,
        "actual_optimizer_steps": actual_steps,
        "reference_role": "evaluation_only",
        "dataloss": False,
        "execution_role": args.execution_role,
        "output": str(output),
    }
    atomic_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)
