"""Casewise comparison protocols. All metrics use the physics-selected checkpoint."""

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import torch

import run_case as primary
from dimensionwise_12case import train_helmholtz_hx_audit as helmholtz
from scripts import train_antialignment_replacement as curved
from . import manufactured, transport_cdr

METHODS = {
    "dimspec": "DimSpec-LR-Fixed",
    "vanilla": "vanilla_mlp_hardbc",
    "ms_fourier": "fourier_mlp_hardbc",
    "spinn": "spinn_style_hardbc",
    "piratenet": "piratenet_hardbc",
    "rfm": "rfm_hardbc",
}


def reference(case, smoke=False):
    """Generate the evaluation grid only when required by the case."""
    path = primary.reference_path(case, smoke)
    if not case.startswith("S") and case not in ("A1", "H1"):
        return None
    if path.exists():
        return path
    if case.startswith("S"):
        from stationary_transport.reference import solve

        nx, nmu = (64, 16) if smoke else (2048, 128)
        grids = solve(case, None, nx, nmu, 1e-11, 20000, 1.0)
        if not grids["metadata"]["converged"]:
            raise RuntimeError("Transport reference failed to converge")
        fields = {k: grids[k] for k in ("x", "mu", "weights", "psi", "scalar_flux")}
    else:
        from scripts.generate_antialignment_references import solve_a1, solve_h1

        solver, parameter = (solve_h1, 5.0) if case == "H1" else (solve_a1, 0.01)
        x, y, u, _ = solver(33 if smoke else 513, parameter)
        fields = dict(x=x, y=y, u=u)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **fields)
    return path


def fit_curved(case, method, options, path):
    device = torch.device(options.device)
    seed = options.seed
    problem = (
        curved.h1(options.h1_k0, path) if case == "H1" else curved.a1(options.a1_epsilon, path)
    )
    validation = curved.sample(problem, options.validation, device, seed + 800001)
    evaluation = curved.sample(
        problem, options.evaluation, device, seed + 800002, requires_grad=False
    )
    result = curved.train_once(
        problem,
        METHODS[method],
        seed,
        device,
        options.steps,
        options.lr,
        options.batch,
        validation,
        curved.locked_scale(problem, validation),
        evaluation,
        options.eval_every,
        cp_rank=16 if method == "dimspec" else None,
        save_dir=options.output,
        lr_schedule=options.lr_schedule,
        stage_fraction=options.stage_fraction,
        stage_lr_ratio=options.stage_lr_ratio,
        helmholtz_loss_kind=options.helmholtz_loss,
        effective_lr_override=options.effective_lr,
    )
    row = result["best_row"]
    record = dict(
        case=case,
        method=method,
        seed=seed,
        best_step=row["step"],
        physics_validation=row["physics_validation"],
        relative_l2=row["relative_l2_evaluation_only"],
        actual_optimizer_steps=result["actual_optimizer_steps"],
    )
    (options.output / "summary.json").write_text(json.dumps(record, indent=2))


def fit_case(
    case, method, settings, *, seed=42, device="cpu", output=None, extended=False, smoke=False
):
    """Fit one method and return its native summary with a common relative_l2 field."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}. Choose from {tuple(METHODS)}")
    if extended and case not in ("H1", "A1", "S1", "S3", "S4"):
        raise ValueError(f"No extended experiment for {case}")
    root = Path(output) if output is not None else primary.ROOT / "runs" / "comparisons"
    dest = (
        root
        / ("smoke" if smoke else "formal")
        / case
        / ("extended" if extended else "main")
        / method
        / f"seed_{seed}"
    )
    if dest.exists():
        raise FileExistsError(dest)
    ref = reference(case, smoke)
    steps = 2 if smoke else (10000 if extended else 3000)
    if method == "dimspec" and extended:
        from .extended import run_dimspec_aa, run_dimspec_transport

        fit = run_dimspec_transport if case.startswith("S") else run_dimspec_aa
        fit(case, seed, str(device), dest, ref, smoke)
    elif method == "dimspec" and case not in ("H1", "A1"):
        primary.train(
            SimpleNamespace(
                case=case,
                device=str(device),
                output=dest,
                threads=torch.get_num_threads(),
                seed=seed,
                smoke=smoke,
                steps=steps,
            )
        )
    else:
        params = dict(settings)
        if case == "H4" and method == "ms_fourier":
            params["lr"] = 0.005
        if smoke:
            for key, value in dict(
                batch=32,
                validation=32,
                evaluation=128,
                boundary_batch=8,
                batch_x=8,
                validation_x=8,
                collocation=32,
                physics_validation=32,
                boundary=16,
                eval_every=1,
            ).items():
                if key in params:
                    params[key] = value
        options = SimpleNamespace(
            case=case,
            method=METHODS[method],
            device=str(device),
            seed=seed,
            steps=steps,
            overwrite=False,
            output=dest,
            execution_role="accuracy_screen",
            effective_lr=0.001 if method == "piratenet" else None,
            **params,
        )
        if case in ("H1", "A1"):
            fit_curved(case, method, options, ref)
        elif case == "H2":
            options.rank = None
            options.method = method
            helmholtz.run_train(options)
        elif case[0] in "HK":
            manufactured.run(options)
        else:
            options.reference_file = str(ref) if ref else None
            transport_cdr.run(options)
    records = list(dest.rglob("summary.json"))
    if len(records) != 1:
        raise RuntimeError(f"Expected one summary under {dest}")
    data = json.loads(records[0].read_text())
    if case.startswith("S") and not (method == "dimspec" and extended):
        data["relative_l2"] = data["physics_selected_scalar_flux_relative_l2"]
    elif "relative_l2" not in data:
        data["relative_l2"] = data["physics_selected_relative_l2"]
    return data
