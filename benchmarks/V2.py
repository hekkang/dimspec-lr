"""V2. Clamped anisotropic plate with frozen factor design."""

from .validation import fit_validation

INSTANCE = {
    "family": "F2",
    "m": 20,
    "conditioning": "energy",
    "parameters": {
        "fx": 4.262593310125622,
        "fy": 2.596895648967256,
        "phase": 0.19936964256400982,
        "cx": 0.5143610142702817,
        "cy": 0.2785652570833707,
        "width_squared": 0.014812576025466886,
        "gamma": 0.8162481297556592,
        "c": 0.28851109977181416,
    },
    "objective": "energy",
    "lbfgs_lr": 1.0,
    "adam_fraction": 0.2,
    "quadrature": 40,
    "validation_n": 1024,
    "chunk": 128,
}


def fit(method="dimspec", *, seed=42, device="cpu", output=None, smoke=False):
    """Train DimSpec-LR or SPINN-mod with its selected bank."""
    bank = "polynomial" if method == "dimspec" else "polynomial"
    return fit_validation(INSTANCE, method, bank, seed, device, output, smoke, False, 0.01)


def screen(method, bank, lr, *, device="cpu", output=None, smoke=False):
    """Screen a candidate using the physics objective and seed 901."""
    return fit_validation(INSTANCE, method, bank, 901, device, output, smoke, True, lr)
