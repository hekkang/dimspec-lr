"""S3. Stationary transport. Compare DimSpec-LR, Vanilla PINN, MS Fourier, SPINN, PirateNet and RFM."""

from .protocol import fit_case

CASE = "S3"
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


def fit(method="dimspec", *, seed=42, device="cpu", output=None, extended=False, smoke=False):
    """Fit one method using the S3 protocol. Set extended=True for the 10,000-step profiles."""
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
