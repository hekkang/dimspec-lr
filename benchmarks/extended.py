"""Extended DimSpec-LR experiments, five cases, physics-selected checkpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from antialignment_benchmarks.cases import a1, h1
from scripts.train_antialignment_replacement import (
    PhysicalField,
    helmholtz_combined_loss,
    locked_scale,
    physics_loss,
    relative_error,
    sample,
)
from .curved_factors import PureBasis2DCP
from .interface_factors import PureBasisTransportCP as PureBasisTransportV1
from .slab_factors import PureBasisTransportCP as PureBasisTransportV2
from stationary_transport.cases import get_case
from stationary_transport.train import (
    inflow_loss,
    quadrature,
    sample_x,
    transport_residual,
)


def run_dimspec_aa(
    case_name: str, seed: int, device_str: str, out_dir: Path, reference_file: Path, smoke=False
):
    out_dir.mkdir(parents=True, exist_ok=False)
    lr, rank, steps = 0.002, 16, (2 if smoke else 10000)
    batch, val_count, eval_count, eval_every = (
        (32, 64, 128, 1) if smoke else (2048, 4096, 16384, 100)
    )
    device = torch.device(device_str)

    if case_name == "H1":
        ref_file = reference_file
        case = h1(5.0, ref_file)
        variant, k_ref, power = "sobolev_hybrid", 8.0, 0.75
    else:
        ref_file = reference_file
        case = a1(0.01, ref_file)
        variant, k_ref, power = "sobolev_multiscale", 10.0, 0.85

    validation_points = sample(case, val_count, device, seed=seed + 10_000)
    evaluation_points = sample(
        case, eval_count, device, seed=seed + 20_000, requires_grad=False
    )
    validation_scale = locked_scale(case, validation_points)

    torch.manual_seed(seed)
    raw = PureBasis2DCP(case, rank=rank, variant=variant, k_ref=k_ref, power=power, seed=seed)
    model = PhysicalField(raw, case).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=lr * 0.05)
        if case_name == "H1"
        else None
    )

    best_physics = math.inf
    best_state = None
    best_row = None
    history = []
    started = time.perf_counter()

    for step in range(steps + 1):
        if step > 0:
            if case_name == "A1":
                if step <= 1200:
                    current_lr = lr
                elif step <= 3000:
                    current_lr = lr * 0.1
                else:
                    prog = (step - 3000) / float(steps - 3000)
                    current_lr = 1e-5 + 0.5 * (lr * 0.1 - 1e-5) * (
                        1.0 + math.cos(math.pi * prog)
                    )
                for g in optimizer.param_groups:
                    g["lr"] = current_lr

            points = sample(case, batch, device)
            loss, _ = (
                helmholtz_combined_loss(case, model, points, validation_scale)
                if case.family == "helmholtz"
                else physics_loss(case, model, points, validation_scale)
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

        if step == 0 or step % eval_every == 0 or step == steps:
            val_loss, val_rms = (
                helmholtz_combined_loss(case, model, validation_points, validation_scale)
                if case.family == "helmholtz"
                else physics_loss(case, model, validation_points, validation_scale)
            )
            val_scalar = float(val_loss.detach())
            rel = relative_error(case, model, evaluation_points)
            row = {
                "step": step,
                "physics_validation": val_scalar,
                "residual_rms": float(val_rms.detach()),
                "relative_l2_evaluation_only": rel,
                "seconds": time.perf_counter() - started,
            }
            history.append(row)
            if val_scalar < best_physics:
                best_physics = val_scalar
                best_row = dict(row)
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

    with (out_dir / "history.jsonl").open("w") as f:
        for r in history:
            f.write(json.dumps(r) + "\n")
    torch.save({"model": best_state, "best_physics": best_physics}, out_dir / "best_physics.pt")

    model.load_state_dict(best_state)
    model.eval()
    ref_npz = np.load(ref_file)
    u_ref = ref_npz["u"]
    ny, nx = u_ref.shape
    (x0, x1), (y0, y1) = case.bounds
    xs = torch.linspace(x0, x1, nx, device=device)
    ys = torch.linspace(y0, y1, ny, device=device)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    grid_pts = torch.stack((xx, yy), dim=-1).reshape(-1, 2)
    with torch.no_grad():
        preds = [
            model(grid_pts[i : i + 16384]).cpu().numpy()
            for i in range(0, grid_pts.shape[0], 16384)
        ]
    u_pred = np.concatenate(preds, axis=0).reshape(ny, nx)
    grid_rel = float(np.linalg.norm(u_pred - u_ref) / np.linalg.norm(u_ref))

    summary = {
        "case": case_name,
        "seed": seed,
        "steps": steps,
        "best_step": int(best_row["step"]),
        "best_physics": float(best_row["physics_validation"]),
        "relative_l2": float(best_row["relative_l2_evaluation_only"]),
        "full_grid_relative_l2": grid_rel,
        "seconds": time.perf_counter() - started,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DimSpec-LR] {case_name} seed={seed} eval_rel={summary['relative_l2']:.4e} grid_rel={grid_rel:.4e} ({summary['seconds']:.1f}s)",
        flush=True,
    )


def run_dimspec_transport(
    case_name: str, seed: int, device_str: str, out_dir: Path, reference_file: Path, smoke=False
):
    out_dir.mkdir(parents=True, exist_ok=False)
    lr, rank, steps = 0.002, 16, (2 if smoke else 10000)
    batch_x, validation_x, quadrature_order = 64, 128, 32
    interface_fraction, interface_width = 0.25, 0.02
    boundary_weight, grad_clip, scheduler_min_factor, eval_every = 10.0, 10.0, 0.05, 100

    ver, variant = ("v1", "sobolev_interface") if case_name == "S4" else ("v2", "sobolev_p15")

    torch.manual_seed(seed)
    device = torch.device(device_str)
    case = get_case(case_name)
    reference = reference_file
    mu, weight, kernel = quadrature(case, quadrature_order, device)
    validation = sample_x(
        case, validation_x, device, interface_fraction, interface_width, seed=2026080201 + seed
    )

    torch.manual_seed(seed + 1009)
    model = (
        PureBasisTransportV2(case, rank=rank, variant=variant).to(device)
        if ver == "v2"
        else PureBasisTransportV1(case, rank=rank, variant=variant).to(device)
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=steps, eta_min=lr * scheduler_min_factor
    )

    ref_npz = np.load(reference)
    rx = torch.tensor(ref_npz["x"], device=device, dtype=torch.float32)
    rmu = torch.tensor(ref_npz["mu"], device=device, dtype=torch.float32)
    rw = torch.tensor(ref_npz["weights"], device=device, dtype=torch.float32)
    rpsi = torch.tensor(ref_npz["psi"], device=device, dtype=torch.float32)
    rpsi_norm = torch.linalg.vector_norm(rpsi).clamp_min(1e-12)
    rphi = rpsi @ rw
    rphi_norm = torch.linalg.vector_norm(rphi).clamp_min(1e-12)

    with torch.no_grad():
        xx, mm = torch.meshgrid(rx, rmu, indexing="ij")
        positive = mm > 0.0
        distance_grid = torch.where(positive, xx, 1.0 - xx)
        if case.lifting_kind == "linear":
            lifting_grid = torch.where(
                positive,
                torch.full_like(xx, case.left_inflow),
                torch.full_like(xx, case.right_inflow),
            )
        else:
            safe_mu = mm.abs().clamp_min(1e-6)
            tau_left = case.optical_depth_torch(rx, from_left=True)[:, None]
            tau_right = case.optical_depth_torch(rx, from_left=False)[:, None]
            lifting_grid = torch.where(
                positive,
                case.left_inflow * torch.exp(-tau_left / safe_mu),
                case.right_inflow * torch.exp(-tau_right / safe_mu),
            )

    best_physics = math.inf
    best_state = None
    best_row = None
    history = []
    started = time.perf_counter()

    for step in range(steps + 1):
        x = sample_x(case, batch_x, device, interface_fraction, interface_width)
        pde, _, _ = transport_residual(case, model, x, mu, weight, kernel)
        boundary = inflow_loss(case, model, mu)
        loss = pde + boundary_weight * boundary
        if step > 0:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()
        if step in (0, 1) or step % eval_every == 0 or step == steps:
            model.eval()
            val_pde, _, _ = transport_residual(case, model, validation, mu, weight, kernel)
            val_bc = inflow_loss(case, model, mu)
            locked = float((val_pde + boundary_weight * val_bc).detach())
            with torch.no_grad():
                left_f, right_f = model.separable_factors(rx, rmu)
                raw_grid = (left_f @ right_f.T) / math.sqrt(model.rank)
                pred_psi = lifting_grid + distance_grid * raw_grid
                relative = float(torch.linalg.vector_norm(pred_psi - rpsi) / rpsi_norm)
                pred_phi = pred_psi @ rw
                flux = float(torch.linalg.vector_norm(pred_phi - rphi) / rphi_norm)
            model.train()
            row = {
                "step": step,
                "physics_validation": locked,
                "relative_l2_evaluation_only": relative,
                "scalar_flux_relative_l2_evaluation_only": flux,
                "seconds": time.perf_counter() - started,
            }
            history.append(row)
            if locked < best_physics:
                best_physics = locked
                best_row = dict(row)
                best_state = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }

    with (out_dir / "history.jsonl").open("w") as f:
        for r in history:
            f.write(json.dumps(r) + "\n")
    torch.save({"model": best_state, "best_physics": best_physics}, out_dir / "best_physics.pt")

    summary = {
        "case": case_name,
        "seed": seed,
        "steps": steps,
        "best_step": int(best_row["step"]),
        "best_physics": float(best_row["physics_validation"]),
        "relative_l2": float(best_row["scalar_flux_relative_l2_evaluation_only"]),
        "full_grid_relative_l2": float(best_row["scalar_flux_relative_l2_evaluation_only"]),
        "seconds": time.perf_counter() - started,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"[DimSpec-LR] {case_name} seed={seed} flux_rel={summary['relative_l2']:.4e} ({summary['seconds']:.1f}s)",
        flush=True,
    )
