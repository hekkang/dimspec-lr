#!/usr/bin/env python3
"""Train matched H/K neural baselines with the locked physics-only protocol."""

from __future__ import annotations

import copy
import json
import math
import time

import torch

from dimensionwise_12case.baseline_models import (
    build_baseline,
    fit_rfm_linear_pde,
    parameter_counts,
)
from dimensionwise_12case.cases import get_case
from dimensionwise_12case.train_manufactured import (
    boundary_initial_loss,
    derivative_unit_test,
    metrics,
    residual,
    sample,
    validation_pde,
)


def run(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    case = get_case(args.case)
    derivative_unit_test(case, device)
    model = build_baseline(args.method, case).to(device)
    trainable, fixed = parameter_counts(model)
    # CP-PINN used 50k updates in its source paper.  Under this paper's common
    # 3k-update budget it uses the same family-tuned learning rate as the other
    # compact PINNs; only PirateNet retains its architecture-specific 1e-3.
    effective_lr = 1e-3 if args.method == "piratenet_hardbc" else args.lr
    if getattr(args, "effective_lr", None) is not None:
        effective_lr = args.effective_lr
    optimizer = torch.optim.Adam(model.parameters(), lr=effective_lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=effective_lr * 0.05
    )
    output_root = args.output
    out = output_root / case.name / args.method / f"seed_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists() and not args.overwrite:
        raise FileExistsError(out)
    configuration = {
        **vars(args),
        "trainable_parameters": trainable,
        "fixed_parameters": fixed,
        "dataloss": False,
        "reference_role": "evaluation_only",
        "output": str(out),
    }
    configuration["effective_learning_rate"] = effective_lr
    (out / "configuration.json").write_text(json.dumps(configuration, indent=2, default=str))
    history = out / "history.jsonl"
    history.write_text("")
    torch.manual_seed(20260725)
    validation_x = sample(case.bounds, args.physics_validation, device, True)
    best_score, best_row, best_state = math.inf, None, None
    prefit_started = time.perf_counter()
    rfm_prefit = None
    if args.method == "rfm_hardbc" and case.family == "helmholtz":
        torch.manual_seed(args.seed + 700001)
        rfm_points = sample(case.bounds, max(4096, args.collocation * 2), device, True)
        rfm_prefit = fit_rfm_linear_pde(model, case, rfm_points)
    prefit_seconds = time.perf_counter() - prefit_started
    configuration["rfm_physics_collocation_prefit"] = rfm_prefit
    configuration["rfm_prefit_seconds"] = prefit_seconds
    configuration["actual_optimizer_steps"] = 0 if rfm_prefit else args.steps
    (out / "configuration.json").write_text(json.dumps(configuration, indent=2, default=str))
    started = time.perf_counter()
    actual_steps = 0 if rfm_prefit is not None else args.steps
    for step in range(actual_steps + 1):
        x = sample(case.bounds, args.collocation, device, True)
        _, equation_residual, operator, forcing = residual(case, model, x)
        scale = (
            operator.detach().square().mean() + forcing.detach().square().mean()
        ).clamp_min(1e-8)
        if args.method == "causal_mlp_hardbc":
            if case.time_axis is None:
                raise ValueError("causal baseline requires a time-dependent case")
            lower, upper = case.bounds[case.time_axis]
            normalized_time = (x[:, case.time_axis] - lower) / (upper - lower)
            bin_index = torch.clamp(
                (normalized_time * args.causal_bins).long(), max=args.causal_bins - 1
            )
            bin_losses = []
            for index in range(args.causal_bins):
                selected = bin_index == index
                if selected.any():
                    bin_losses.append(equation_residual[selected].square().mean() / scale)
                else:
                    bin_losses.append(torch.zeros((), device=device))
            bin_losses = torch.stack(bin_losses)
            previous = torch.cat(
                (torch.zeros(1, device=device), torch.cumsum(bin_losses.detach(), dim=0)[:-1])
            )
            causal_weights = torch.exp(-args.causal_epsilon * previous)
            pde = (causal_weights * bin_losses).mean()
        else:
            pde = equation_residual.square().mean() / scale
        constraint = boundary_initial_loss(case, model, args.boundary, device)
        loss = pde + args.constraint_weight * constraint
        if step:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
        if step == 0 or step % args.eval_every == 0 or step == args.steps:
            evaluation = metrics(case, model, args.evaluation, device)
            heldout = float(validation_pde(case, model, validation_x).detach())
            row = {
                "step": step,
                "loss": float(loss.detach()),
                "pde": float(pde.detach()),
                "constraint": float(constraint.detach()),
                "physics_validation": heldout,
                **evaluation,
                "seconds": prefit_seconds + time.perf_counter() - started,
            }
            with history.open("a") as handle:
                handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            physics_score = heldout + args.constraint_weight * row["constraint"]
            if physics_score < best_score:
                best_score, best_row = physics_score, row
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {"model": best_state, "row": row, "configuration": configuration},
                    out / "best_physics.pt",
                )
    summary = {
        "case": case.name,
        "family": case.family,
        "method": args.method,
        "seed": args.seed,
        "best_step": best_row["step"],
        "relative_l2": best_row["relative_l2"],
        "physics_validation": best_row["physics_validation"],
        "constraint": best_row["constraint"],
        "physics_score": best_score,
        "trainable_parameters": trainable,
        "fixed_parameters": fixed,
        "seconds": prefit_seconds + time.perf_counter() - started,
        "rfm_physics_collocation_prefit": rfm_prefit,
        "actual_optimizer_steps": actual_steps,
        "success": best_row["relative_l2"] < 0.05,
        "dataloss": False,
        "reference_role": "evaluation_only",
        "execution_role": args.execution_role,
        "output": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
