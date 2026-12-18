"""V1. Heat equation with frozen factor design."""

from .validation import fit_validation

INSTANCE = {
    "family": "F1",
    "m": 20,
    "conditioning": "energy",
    "parameters": {
        "fx": 3.6304909252438753,
        "fy": 3.971018440192826,
        "phase": 0.12543869484417353,
        "cx": 0.2986443255474244,
        "cy": 0.28773924857424676,
        "width_squared": 0.015209157239476141,
        "nu": 0.042322309354789436,
        "c": 0.14839072998771985,
    },
    "objective": "strong",
    "lbfgs_lr": 1.0,
    "adam_fraction": 0.2,
    "quadrature": 40,
    "validation_n": 1024,
    "chunk": 128,
}


def fit(method="dimspec", *, seed=42, device="cpu", output=None, smoke=False):
    """Train DimSpec-LR or SPINN-mod with its selected bank."""
    bank = "polynomial" if method == "dimspec" else "source"
    return fit_validation(INSTANCE, method, bank, seed, device, output, smoke, False, 0.01)


def screen(method, bank, lr, *, device="cpu", output=None, smoke=False):
    """Screen a candidate using the physics objective and seed 901."""
    return fit_validation(INSTANCE, method, bank, 901, device, output, smoke, True, lr)
