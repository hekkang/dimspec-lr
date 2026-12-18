"""H4. Helmholtz. Compare DimSpec-LR, Vanilla PINN, MS Fourier, SPINN, PirateNet and RFM."""

from dataclasses import replace
from types import SimpleNamespace
import copy
import numpy as np
import torch
from scipy import linalg
from dimensionwise_12case.cases import get_case
from dimensionwise_12case.model import DimensionWiseCP, FixedFeatureDictionary
import dimensionwise_12case.train_branch_select_two_level_route as native
from .protocol import fit_case

CASE = "H4"
BASELINE_SETTINGS = {
    "collocation": 2048,
    "boundary": 512,
    "evaluation": 16384,
    "physics_validation": 2048,
    "constraint_weight": 10.0,
    "lr": 0.01,
    "grad_clip": 100.0,
    "eval_every": 100,
}


def fit(method="dimspec", *, seed=42, device="cpu", output=None, smoke=False):
    """Fit one method using the H4 protocol."""
    return fit_case(
        CASE, method, BASELINE_SETTINGS, seed=seed, device=device, output=output, smoke=smoke
    )


def direct(method="spectral"):
    """FP64 coefficient solve in the same 16 by 16 sine dictionary."""
    case = get_case(CASE)
    q = 32
    x = (np.arange(q) + 0.5) / q
    n = np.arange(1, 17)
    basis = np.sin(np.pi * x[:, None] * n)
    points = np.stack(np.meshgrid(x, x, indexing="ij"), -1).reshape(-1, 2)
    forcing = case.forcing(torch.tensor(points, dtype=torch.float64)).numpy().reshape(q, q)
    symbol = 1 - np.pi**2 * (n[:, None] ** 2 + n[None, :] ** 2)
    if method == "spectral":
        coeff = (4 / q**2) * (basis.T @ forcing @ basis) / symbol
    elif method == "least_squares":
        matrix = np.einsum("im,jn,mn->ijmn", basis, basis, symbol).reshape(q * q, 256)
        coeff = linalg.lstsq(matrix, forcing.ravel(), cond=1e-13, lapack_driver="gelsd")[
            0
        ].reshape(16, 16)
    else:
        raise ValueError("Choose spectral or least_squares")
    return _evaluate(case, coeff)


def _evaluate(case, bestC):
    ds = [FixedFeatureDictionary("sine_pi", 16, 0, 1)] * 2
    c = torch.tensor(bestC, dtype=torch.float64)
    points = torch.rand(
        16384, 2, generator=torch.Generator().manual_seed(20260724), dtype=torch.float32
    ).double()
    u = ((ds[0](points[:, 0]) @ c) * ds[1](points[:, 1])).sum(1)
    ref = case.exact(points)
    rel_l2 = float(((u - ref).square().sum() / ref.square().sum()).sqrt())

    return dict(coefficients=bestC, relative_l2=rel_l2)


def iterative(steps=3000, *, cosine=True):
    """Matched FP64 optimization with physics-only checkpoint selection."""
    if steps < 1:
        raise ValueError("Positive step count required")
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.random.fork_rng(devices=[]):
            return _iterative(steps, cosine)
    finally:
        torch.set_default_dtype(previous)


def _iterative(steps, cosine):
    case = replace(get_case(CASE), rank=16)
    torch.manual_seed(42)
    validation = torch.rand(2048, 2)
    model = DimensionWiseCP(case, "trainable_coefficients", 1.0, 42).to(dtype=torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.02)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps, eta_min=1e-7)
    optargs = SimpleNamespace(
        helmholtz_loss="hybrid",
        spectral_points_per_axis=32,
        pointwise_weight=0.05,
        boundary=1024,
        seed=42,
        constraint_weight=10.0,
    )

    def loss(x):
        return native.objective(case, model, x, optargs, deterministic=True)[0]

    def coef():
        with torch.no_grad():
            return (
                (
                    model.branches[0].effective_coefficient()
                    @ model.branches[1].effective_coefficient().T
                    / 4
                )
                .double()
                .numpy()
            )

    torch.manual_seed(900043)
    best = float("inf")
    beststate = None
    for step in range(steps + 1):
        if step:
            points = torch.rand(2048, 2)
            optimizer.zero_grad(set_to_none=True)
            L = loss(points)
            L.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            optimizer.step()
            if cosine:
                sched.step()
        if step % 100 == 0 or step == steps:
            score = float(loss(validation).detach())
            if score < best:
                best = score
                beststate = copy.deepcopy(model.state_dict())

    model.load_state_dict(beststate)
    bestC = coef()

    return _evaluate(case, bestC)
