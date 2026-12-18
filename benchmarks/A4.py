"""A4. Anisotropic convection-diffusion-reaction. Compare DimSpec-LR, Vanilla PINN, MS Fourier, SPINN, PirateNet and RFM."""

from pathlib import Path
from dataclasses import replace
import json
import math
import statistics
from .protocol import fit_case

CASE = "A4"
BASELINE_SETTINGS = {
    "batch": 2048,
    "validation": 4096,
    "evaluation": 16384,
    "boundary_batch": 256,
    "batch_x": 64,
    "validation_x": 128,
    "quadrature_order": 32,
    "interface_fraction": 0.25,
    "interface_width": 0.02,
    "boundary_weight": 10.0,
    "lr": 0.002,
    "grad_clip": 10.0,
    "eval_every": 100,
}


def fit(method="dimspec", *, seed=42, device="cpu", output=None, smoke=False):
    """Fit one method using the A4 protocol."""
    return fit_case(
        CASE, method, BASELINE_SETTINGS, seed=seed, device=device, output=output, smoke=smoke
    )


ARMS = {
    "B64_H32": "correct",
    "B44_B44": "boundary_homogeneous_uniform",
    "H52_H52": "param_matched_homogeneous",
    "H32_B64": "permuted",
}
INITIALIZATIONS = range(11001, 11011)
STREAMS = range(21001, 21004)


def summarize(rows):
    rows = list(rows)
    if len(rows) != 120:
        raise ValueError("Expected 120 completed runs")
    results = {}
    for profile, arm in ARMS.items():
        means = []
        for i in INITIALIZATIONS:
            block = [r for r in rows if r["arm"] == arm and int(r["initialization"]) == i]
            assert sorted(int(r["stream"]) for r in block) == list(STREAMS)
            means.append(statistics.mean(float(r["relative_l2"]) for r in block))
        results[profile] = (statistics.mean(means), statistics.stdev(means))
    return results


def replicate(profile, init, stream, *, device="cpu", smoke=False, output=None):
    """One cell of the four-profile, ten-initialization, three-stream A4 experiment."""
    import torch
    import steady_anisotropic.train as at
    from steady_anisotropic.cases import get_case as a_case
    from dimensionwise_12case.model import _seed

    device = torch.device(device)
    if init not in INITIALIZATIONS or stream not in STREAMS:
        raise ValueError("Invalid initialization or sampling stream")
    job = dict(arm=ARMS[profile], init_seed=init, sampling_seed=stream, epsilon=0.0025)
    root = (
        Path(output)
        if output is not None
        else Path(__file__).resolve().parents[1] / "runs" / "comparisons"
    )
    out = (
        root
        / ("smoke_runs" if smoke else "runs")
        / "replication"
        / "A4"
        / profile
        / f"{init}_{stream}"
    )
    out.mkdir(parents=True, exist_ok=False)

    def stream_seed(kind, step):
        return _seed(f"robustness_sampling_v1:{kind}:{step}", job["sampling_seed"])

    case = replace(a_case("A4", job["epsilon"]), rank=16)
    profile = A4_ARMS[job["arm"]]
    case = replace(
        case,
        feature_kinds=tuple(p[0] for p in profile),
        max_modes=tuple(p[1] for p in profile),
        dictionary_parameters=tuple(
            job["epsilon"] if p[0] == "boundary_layer" else None for p in profile
        ),
    )
    # Original base + trainable implicit displacement; only the base seed varies.
    model = at.DimensionWiseCP(case, "latent_fullspan_implicit", 0.5, job["init_seed"])
    with torch.no_grad():
        seen = {}
        for branch in model.branches:
            dictionary = branch.dictionary
            key = f"{dictionary.kind}_{dictionary.maximum_mode}"
            occurrence = seen.get(key, 0)
            seen[key] = occurrence + 1
            generator = torch.Generator(device="cpu").manual_seed(
                _seed(f"{key}_{occurrence}", job["init_seed"])
            )
            raw = torch.randn(branch.base.numel(), generator=generator)
            branch.base.copy_(
                raw.reshape_as(branch.base) * (0.5 / math.sqrt(dictionary.size)) * 0.01
            )

    model = model.to(device)
    steps = 2 if smoke else 3000
    val = at.sample(64 if smoke else 4096, device, 2026072801)

    def objective(x, seed):
        pde = at.physics_loss(case, model, x)[0]
        bc = at.boundary_loss(case, model, 8 if smoke else 256, device, seed=seed)
        return pde + 10.0 * bc

    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    best = math.inf
    for step in range(steps + 1):
        if step:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            x = at.sample(32 if smoke else 2048, device, stream_seed("interior", step))
            loss = objective(x, stream_seed("boundary", step))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
            optimizer.step()
        if step % 100 == 0 or step == steps:
            model.eval()
            score = float(objective(val, 2026072803).detach())
            if score < best:
                best = score
                selected = step
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        points = at.sample(128 if smoke else 16384, device, 2026072802, requires_grad=False)
        ref = case.exact(points)
        pred = torch.cat([model(x) for x in points.split(1024)])
        err = float((pred - ref).norm() / ref.norm())
    report = dict(
        arm=job["arm"],
        initialization=init,
        stream=stream,
        device=str(device),
        step=selected,
        relative_l2=err,
        physics_validation=best,
        smoke=smoke,
    )
    (out / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    torch.save(state, out / "best_physics.pt")
    return report


A4_ARMS = {
    "correct": [["boundary_layer", 64], ["hybrid", 32]],
    "permuted": [["hybrid", 32], ["boundary_layer", 64]],
    "param_matched_homogeneous": [["hybrid", 52], ["hybrid", 52]],
    "boundary_homogeneous_uniform": [["boundary_layer", 44], ["boundary_layer", 44]],
}
