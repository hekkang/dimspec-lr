"""H2. Helmholtz. Compare DimSpec-LR, Vanilla PINN, MS Fourier, SPINN, PirateNet and RFM."""

from .protocol import fit_case

CASE = "H2"
BASELINE_SETTINGS = {
    "collocation": 2048,
    "physics_validation": 2048,
    "evaluation": 16384,
    "eval_every": 100,
}


def fit(method="dimspec", *, seed=42, device="cpu", output=None, smoke=False):
    """Fit one method using the H2 protocol."""
    return fit_case(
        CASE, method, BASELINE_SETTINGS, seed=seed, device=device, output=output, smoke=smoke
    )
