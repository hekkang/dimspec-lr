"""A1. Anisotropic convection-diffusion-reaction. Compare DimSpec-LR, Vanilla PINN, MS Fourier, SPINN, PirateNet and RFM."""

from .protocol import fit_case

CASE = "A1"
BASELINE_SETTINGS = {
    "batch": 2048,
    "validation": 4096,
    "evaluation": 16384,
    "lr": 0.002,
    "eval_every": 100,
    "a1_epsilon": 0.01,
    "lr_schedule": "two_stage",
    "stage_fraction": 0.4,
    "stage_lr_ratio": 0.1,
    "helmholtz_loss": "combined",
}


def fit(method="dimspec", *, seed=42, device="cpu", output=None, extended=False, smoke=False):
    """Fit one method using the A1 protocol. Set extended=True for the 10,000-step profiles."""
    return fit_case(
        CASE,
        method,
        BASELINE_SETTINGS,
        seed=seed,
        device=device,
        output=output,
        extended=extended,
        smoke=smoke,
    )
