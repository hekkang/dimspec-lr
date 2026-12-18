"""Time-budgeted training for the frozen heat and plate instances."""

from pathlib import Path
import json
import math
import time
import numpy as np
import torch
from .validation_factors import make, forcing, applied_autograd, grad
from .validation_reference import solve_heat, solve_plate


class Deadline(Exception):
    pass


def train(cfg, out):
    """Only model and equation data are available during optimization."""
    t0 = time.monotonic()
    deadline = t0 + cfg["seconds"]
    device = torch.device(cfg["device"])
    params = cfg["parameters"]
    model = make(cfg, device)
    parameters = sum(x.numel() for x in model.parameters() if x.requires_grad)
    n = cfg.get("quadrature", 40)
    g, w = np.polynomial.legendre.leggauss(n)
    g = (g + 1) / 2
    w = w / 2
    coords = np.array(np.meshgrid(g, g, indexing="ij")).reshape(2, -1).T
    tr = torch.tensor(coords, device=device, dtype=torch.float64)
    weight = torch.tensor(np.outer(w, w).ravel(), device=device, dtype=torch.float64)
    va = (
        torch.quasirandom.SobolEngine(2, scramble=True, seed=772200)
        .draw(cfg.get("validation_n", 1024))
        .to(device=device, dtype=torch.float64)
    )
    if cfg["family"] == "F2" and cfg.get("objective") == "energy":
        vg, vw = np.polynomial.legendre.leggauss(n + 8)
        vg = (vg + 1) / 2
        vw = vw / 2
        va = torch.tensor(
            np.array(np.meshgrid(vg, vg, indexing="ij")).reshape(2, -1).T,
            device=device,
            dtype=torch.float64,
        )
        vw = torch.tensor(np.outer(vw, vw).ravel(), device=device, dtype=torch.float64)
    else:
        vw = None
    f = forcing(tr, params, cfg["family"]).detach()
    fv = forcing(va, params, cfg["family"]).detach()
    scale = (weight * f.square()).sum().clamp_min(1e-16)
    cache = model.cached(tr) if cfg["method"] == "dimspec" else None
    vc = model.cached(va) if cfg["method"] == "dimspec" else None
    zz = (
        torch.quasirandom.SobolEngine(2, scramble=True, seed=2026110819)
        .draw(256)
        .to(device=device, dtype=torch.float64)
        .requires_grad_(True)
    )
    if cfg["method"] == "dimspec":
        initial = model.applied_cached(model.cached(zz), params)
    else:
        initial = applied_autograd(model, zz, params)
    initialrms = initial.detach().square().mean().sqrt()
    with torch.no_grad():
        model.amplitude.copy_(0.1 * scale.sqrt() / initialrms.clamp_min(1e-30))
    del initial, initialrms, zz

    def energy(model, z, cache):
        if cache is not None:
            a, b = model.coefficient
            w = model.cp_weight[None, :]

            def v(i, j):
                return model.amplitude * (w * (cache[0][i] @ a) * (cache[1][j] @ b)).sum(1)

            u = v(0, 0)
            xx = v(2, 0)
            xy = v(1, 1)
            yy = v(0, 2)
        else:
            u = model(z)
            d = grad(u, z)
            ddx = grad(d[:, 0], z)
            ddy = grad(d[:, 1], z)
            xx = ddx[:, 0]
            xy = ddx[:, 1]
            yy = ddy[:, 1]
        return (
            0.5
            * (
                xx.square()
                + 2 * params["gamma"] * xy.square()
                + params["gamma"] ** 2 * yy.square()
                + params["c"] * u.square()
            )
            - forcing(z, params, cfg["family"]) * u
        )

    best = math.inf
    beststate = None
    besttime = None
    beststep = 0
    step = 0
    closures = 0

    def state():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    def loss(backward=False):
        if time.monotonic() >= deadline:
            raise Deadline()
        if cfg["method"] == "dimspec":
            if cfg.get("objective") == "energy":
                v = 4096 * (weight * energy(model, tr, cache)).sum() / scale
            else:
                r = model.applied_cached(cache, params) - f
                v = (weight * r.square()).sum() / scale
            if backward:
                v.backward()
            return v
        total = 0.0
        for i in range(0, len(tr), cfg.get("chunk", 128)):
            if time.monotonic() >= deadline:
                raise Deadline()
            z = tr[i : i + cfg.get("chunk", 128)].detach().requires_grad_(True)
            if cfg.get("objective") == "energy":
                v = 4096 * (weight[i : i + len(z)] * energy(model, z, None)).sum() / scale
            else:
                r = applied_autograd(model, z, params) - f[i : i + len(z)]
                v = (weight[i : i + len(z)] * r.square()).sum() / scale
            if backward:
                v.backward()
            total += float(v.detach())
        return torch.tensor(total, device=device, dtype=torch.float64)

    def validate():
        nonlocal best, beststate, besttime, beststep
        if cfg["method"] == "dimspec":
            with torch.no_grad():
                if cfg.get("objective") == "energy":
                    score = float(
                        4096 * (vw * energy(model, va, vc)).sum() / (vw * fv.square()).sum()
                    )
                else:
                    score = float(
                        (model.applied_cached(vc, params) - fv).square().mean()
                        / fv.square().mean()
                    )
        else:
            total = 0.0
            for i in range(0, len(va), cfg.get("chunk", 128)):
                if time.monotonic() >= deadline:
                    raise Deadline()
                z = va[i : i + cfg.get("chunk", 128)].detach().requires_grad_(True)
                if cfg.get("objective") == "energy":
                    total += float((vw[i : i + len(z)] * energy(model, z, None)).detach().sum())
                else:
                    r = applied_autograd(model, z, params) - fv[i : i + len(z)]
                    total += float(r.detach().square().sum())
            score = (
                4096 * total / float((vw * fv.square()).sum())
                if cfg.get("objective") == "energy"
                else total / float(fv.square().sum())
            )
        ready = time.monotonic()
        if ready < deadline and score < best:
            candidate = state()
            ready = time.monotonic()
            if ready < deadline:
                best = score
                beststate = candidate
                besttime = ready - t0
                beststep = step
        row = {
            "step": step,
            "score": score,
            "seconds": ready - t0,
            "eligible": ready < deadline,
        }
        with (out / "history.jsonl").open("a") as h:
            h.write(json.dumps(row) + "\n")

    def balance():
        if cfg["method"] != "dimspec":
            return
        with torch.no_grad():
            for j in range(model.rank):
                a = model.coefficient[0][:, j].norm().clamp_min(1e-20)
                b = model.coefficient[1][:, j].norm().clamp_min(1e-20)
                ratio = (b / a).sqrt()
                model.coefficient[0][:, j].mul_(ratio)
                model.coefficient[1][:, j].div_(ratio)

    (out / "configuration.json").write_text(json.dumps(cfg, indent=2))
    adam = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 0.01))
    try:
        validate()
        nextv = time.monotonic() + 5
        while (
            step < 1
            if cfg.get("smoke")
            else time.monotonic() < t0 + cfg["seconds"] * cfg.get("adam_fraction", 0.2)
        ):
            adam.zero_grad(set_to_none=True)
            v = loss(True)
            if not torch.isfinite(v):
                raise FloatingPointError("Nonfinite objective")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            adam.step()
            step += 1
            if cfg.get("smoke") or time.monotonic() > nextv:
                validate()
                nextv = time.monotonic() + 5
        balance()
        opt = torch.optim.LBFGS(
            model.parameters(),
            lr=cfg.get("lbfgs_lr", 1.0),
            max_iter=5,
            max_eval=10,
            history_size=50,
            tolerance_grad=1e-12,
            tolerance_change=1e-15,
            line_search_fn="strong_wolfe",
        )

        def closure():
            nonlocal closures
            opt.zero_grad(set_to_none=True)
            v = loss(True)
            closures += 1
            if not torch.isfinite(v):
                raise FloatingPointError("Nonfinite LBFGS objective")
            return v

        while step < 2 if cfg.get("smoke") else time.monotonic() < deadline:
            opt.step(closure)
            step += 1
            if cfg.get("smoke") or time.monotonic() > nextv:
                validate()
                nextv = time.monotonic() + 5
    except Deadline:
        pass
    if beststate is None:
        raise RuntimeError("No eligible validation")
    torch.save(
        {
            "state_dict": beststate,
            "config": cfg,
            "score": best,
            "selected_step": beststep,
            "selected_seconds": besttime,
        },
        out / "best.pt",
    )

    model.load_state_dict(beststate)
    return model.cpu().eval(), dict(
        parameters=parameters,
        selected_step=beststep,
        score=best,
        selected_seconds=besttime,
        steps=step,
        closures=closures,
    )


def fit_validation(config, method, bank, seed, device, output, smoke, screen, lr):
    if method not in ("dimspec", "spinn"):
        raise ValueError("Choose dimspec or spinn")
    case = "V1" if config["family"] == "F1" else "V2"
    if screen:
        if lr not in (0.003, 0.01) or bank not in ("generic", "source", "polynomial"):
            raise ValueError("Unknown bank or screening rate")
        if method == "dimspec" and bank != "polynomial":
            raise ValueError("DimSpec-LR screens the polynomial factors only")
        seed = 901
    elif seed not in (42, 2026, 3407):
        raise ValueError("Formal seeds are 42, 2026 and 3407")
    cfg = dict(
        config,
        method=method,
        bank=bank,
        seed=seed,
        device=str(device),
        smoke=smoke,
        seconds=60 if screen else 300,
        lr=lr if screen else 0.01,
    )
    if smoke:
        cfg.update(seconds=90, quadrature=10, validation_n=64)
    root = (
        Path(output)
        if output is not None
        else Path(__file__).resolve().parents[1] / "runs" / "comparisons"
    )
    tag = f"screen_{method}_{bank}_{lr}" if screen else f"{method}_{seed}"
    out = root / ("smoke" if smoke else "formal") / case / tag
    out.mkdir(parents=True, exist_ok=False)
    model, report = train(cfg, out)
    if not screen:
        n = 33 if smoke else 513
        solver = solve_heat if case == "V1" else solve_plate
        reference = solver(cfg["parameters"], n)
        with torch.no_grad():
            predictions = np.concatenate(
                [
                    model(torch.tensor(block, dtype=torch.float64)).numpy()
                    for block in np.array_split(reference["coords"], (n * n + 4095) // 4096)
                ]
            ).reshape(-1)
        truth = reference["solution"].reshape(-1)
        report["relative_l2"] = float(
            np.linalg.norm(predictions - truth) / np.linalg.norm(truth)
        )
    report.update(case=case, method=method, seed=seed, smoke=smoke)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report
