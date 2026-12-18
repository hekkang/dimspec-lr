"""K2. Klein-Gordon. Compare DimSpec-LR, Vanilla PINN, MS Fourier, SPINN, PirateNet and RFM."""

from .protocol import fit_case

CASE = "K2"
BASELINE_SETTINGS = {
    "collocation": 4096,
    "boundary": 2048,
    "evaluation": 16384,
    "physics_validation": 2048,
    "constraint_weight": 10.0,
    "lr": 0.005,
    "grad_clip": 100.0,
    "eval_every": 100,
}


def fit(method="dimspec", *, seed=42, device="cpu", output=None, smoke=False):
    """Fit one method using the K2 protocol."""
    return fit_case(
        CASE, method, BASELINE_SETTINGS, seed=seed, device=device, output=output, smoke=smoke
    )
