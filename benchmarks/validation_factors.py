"""Boundary-compatible spectral coefficient branches; no target solution access."""

import math
import copy

import numpy as np
from numpy.polynomial import legendre as L
import torch
from torch import nn


def legmatrix(x, n):
    x = x.reshape(-1, 1)
    v = [torch.ones_like(x)]
    if n > 1:
        v.append(x)
    for k in range(1, n - 1):
        v.append(((2 * k + 1) * x * v[-1] - k * v[-2]) / (k + 1))
    return torch.cat(v, 1)


class _Features(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bank, order):
        ctx.bank = bank
        ctx.order = order
        ctx.save_for_backward(x)
        return bank.values(x, order, raw=True)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return (g * _Features.apply(x, ctx.bank, ctx.order + 1)).sum(1), None, None


class AxisBank(nn.Module):
    def __init__(self, family, axis, m, conditioning):
        super().__init__()
        self.family = family
        self.axis = axis
        self.m = m
        count = m + 5
        physical = np.zeros((count, m))
        q = (
            np.array([0.5, 0.5])
            if family == "F1" and axis == 1
            else (
                L.poly2leg([1 / 16, 0, -2 / 16, 0, 1 / 16])
                if family == "F2"
                else L.poly2leg([0.25, 0, -0.25])
            )
        )
        for k in range(m):
            if family == "F1" and axis == 1:
                if k == 0:
                    physical[:2, k] = [0.5, 0.5]
                else:
                    physical[k + 1, k] = 1 / (2 * (2 * k + 1))
                    physical[k - 1, k] = -1 / (2 * (2 * k + 1))
            elif family == "F1":
                physical[k, k] = 1
                physical[k + 2, k] = -1
            else:
                physical[k, k] = 1
                physical[k + 2, k] = -2 * (2 * k + 5) / (2 * k + 7)
                physical[k + 4, k] = (2 * k + 3) / (2 * k + 7)
        mids = (np.arange(1024) + 0.5) / 1024
        order = (
            1
            if family == "F1" and axis == 1
            else (2 if family == "F1" or conditioning == "energy" else 4)
        )
        norms = np.array(
            [
                np.sqrt(
                    np.mean(
                        L.legval(2 * mids - 1, L.legder(physical[:, k], m=order, scl=2)) ** 2
                    )
                )
                for k in range(m)
            ]
        )
        physical /= np.maximum(norms, 1e-12)[None, :]
        raw = np.zeros_like(physical)
        for k in range(m):
            quotient, remainder = L.legdiv(physical[:, k], q)
            if np.max(np.abs(remainder)) > 1e-9:
                raise ArithmeticError("BC quotient remainder")
            raw[: len(quotient), k] = quotient
        raw_rms = np.array(
            [np.sqrt(np.mean(L.legval(2 * mids - 1, raw[:, k]) ** 2)) for k in range(m)]
        )
        self.register_buffer("raw_rms", torch.tensor(np.maximum(raw_rms, 1e-14)))
        for d in range(8):
            for name, a in [("phi", physical), ("raw", raw)]:
                coef = np.zeros_like(a)
                for k in range(m):
                    v = L.legder(a[:, k], m=d, scl=2)
                    coef[: len(v), k] = v
                self.register_buffer(name + str(d), torch.tensor(coef))
        self.register_buffer("physical_coefficients", torch.tensor(physical))
        self.register_buffer("raw_coefficients", torch.tensor(raw))

    def values(self, x, order=0, raw=False):
        if order > 7:
            return x[:, None] * torch.zeros((len(x), self.m), device=x.device, dtype=x.dtype)
        a = getattr(self, ("raw" if raw else "phi") + str(order)).to(x)
        values = legmatrix(2 * x - 1, a.shape[0]) @ a
        return values / self.raw_rms.to(x) if raw else values

    def forward(self, x):
        return _Features.apply(x, self, 0)

    def envelope(self, x):
        return (
            x
            if self.family == "F1" and self.axis == 1
            else (x * (1 - x)) ** (2 if self.family == "F2" else 1)
        )


class ModifiedAxis(nn.Module):
    def __init__(self, bank, width, rank=16):
        super().__init__()
        self.bank = bank
        self.encoder_u = nn.Linear(bank.m + 1, width)
        self.encoder_v = nn.Linear(bank.m + 1, width)
        self.input_layer = nn.Linear(bank.m + 1, width)
        self.gates = nn.ModuleList(nn.Linear(width, width) for _ in range(2))
        self.output_layer = nn.Linear(width, rank)

    def forward(self, x):
        z = torch.cat((2 * x[:, None] - 1, self.bank(x)), 1)
        u = torch.tanh(self.encoder_u(z))
        v = torch.tanh(self.encoder_v(z))
        h = torch.tanh(self.input_layer(z))
        for layer in self.gates:
            gate = torch.tanh(layer(h))
            h = (1 - gate) * u + gate * v
        return self.bank.envelope(x)[:, None] * self.output_layer(h)


class Model(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.method = cfg["method"]
        self.rank = 16
        self.banks = nn.ModuleList(
            AxisBank(cfg["family"], j, cfg["m"], cfg["conditioning"]) for j in range(2)
        )
        if self.method == "dimspec":
            self.coefficient = nn.ParameterList(
                nn.Parameter(
                    torch.randn(cfg["m"], 16, dtype=torch.float64) / math.sqrt(cfg["m"])
                )
                for _ in range(2)
            )
        else:
            m = cfg["m"]
            w = min(
                range(2, 80),
                key=lambda w: abs(2 * (2 * w * w + (3 * (m + 1) + 21) * w + 16) + 16 - 6752),
            )
            self.branches = nn.ModuleList(ModifiedAxis(b, w) for b in self.banks)
        self.cp_weight = nn.Parameter(torch.full((16,), 0.25, dtype=torch.float64))
        self.register_buffer("amplitude", torch.tensor(1.0, dtype=torch.float64))
        self.double()

    def forward(self, z):
        if self.method == "dimspec":
            v = [
                b.values(z[:, j]) @ c
                for j, (b, c) in enumerate(zip(self.banks, self.coefficient))
            ]
        else:
            v = [b(z[:, j]) for j, b in enumerate(self.branches)]
        return self.amplitude * (self.cp_weight[None, :] * v[0] * v[1]).sum(1)

    def cached(self, z, maxorder=4):
        return [
            [b.values(z[:, j], d).detach() for d in range(maxorder + 1)]
            for j, b in enumerate(self.banks)
        ]

    def applied_cached(self, cache, p):
        a, b = self.coefficient
        w = self.cp_weight[None, :]

        def v(i, j):
            return (w * (cache[0][i] @ a) * (cache[1][j] @ b)).sum(1)

        if self.cfg["family"] == "F1":
            y = v(0, 1) - p["nu"] * v(2, 0) + p["c"] * v(0, 0)
        else:
            y = (
                v(4, 0)
                + 2 * p["gamma"] * v(2, 2)
                + p["gamma"] ** 2 * v(0, 4)
                + p["c"] * v(0, 0)
            )
        return self.amplitude * y


def forcing(z, p, family):
    x, y = z[:, 0], z[:, 1]
    f = torch.sin(math.pi * (p["fx"] * x + p["fy"] * y + p["phase"])) + 0.3 * torch.exp(
        -((x - p["cx"]) ** 2 + (y - p["cy"]) ** 2) / p["width_squared"]
    )
    return torch.sin(math.pi * x) * f if family == "F1" else f


def grad(v, z):
    return torch.autograd.grad(v.sum(), z, create_graph=True)[0]


def applied_autograd(model, z, p):
    u = model(z)
    du = grad(u, z)
    xx = grad(du[:, 0], z)[:, 0]
    if model.cfg["family"] == "F1":
        return du[:, 1] - p["nu"] * xx + p["c"] * u
    yy = grad(du[:, 1], z)[:, 1]
    lap = xx + p["gamma"] * yy
    dlap = grad(lap, z)
    return grad(dlap[:, 0], z)[:, 0] + p["gamma"] * grad(dlap[:, 1], z)[:, 1] + p["c"] * u


class FrozenRMSAxis(nn.Module):
    """Original column order; FP64 fixed midpoint RMS, cast once to construction dtype."""

    def __init__(self, spec):
        super().__init__()
        self.spec = copy.deepcopy(spec)
        self.size = int(spec["feature_count"])
        for name, key in (
            ("frequencies", "frequencies"),
            ("centers", "gaussian_centers"),
            ("widths", "gaussian_widths"),
        ):
            self.register_buffer(name, torch.tensor(spec[key], dtype=torch.float64))
        self.orders = tuple(spec["chebyshev_orders"])
        if self.size:
            grid = (torch.arange(1024, dtype=torch.float64) + 0.5) / 1024
            rms = self.raw_features(grid).square().mean(0).sqrt().clamp_min(1e-12)
        else:
            rms = torch.empty(0, dtype=torch.float64)
        self.canonical_rms_float64 = rms.tolist()
        self.register_buffer("column_rms", rms)
        self.to(dtype=torch.get_default_dtype())

    def raw_features(self, x):
        xi = x.reshape(-1, 1)
        z = 2 * xi - 1
        if not self.size:
            return xi[:, :0]
        columns = []
        if self.orders:
            values = [torch.ones_like(z)]
            if max(self.orders) >= 1:
                values.append(z)
            for _ in range(2, max(self.orders) + 1):
                values.append(2 * z * values[-1] - values[-2])
            columns.extend(values[j] for j in self.orders)
        for frequency in self.frequencies.to(x):
            phase = 2 * math.pi * frequency * xi
            columns.extend((phase.sin(), phase.cos()))
        for center in self.centers.to(x):
            for width in self.widths.to(x):
                columns.append(torch.exp(-((xi - center) / width).square()))
        return torch.cat(columns, 1)

    def forward(self, x):
        return (
            self.raw_features(x) / self.column_rms.to(x)
            if self.size
            else x.reshape(-1, 1)[:, :0]
        )


class LegacyBank(nn.Module):
    def __init__(self, family, axis, params, kind):
        super().__init__()
        self.family = family
        self.axis = axis
        self.m = 18
        sigma = math.sqrt(params["width_squared"])
        coord = ["cx", "cy"][axis]
        freq = ["fx", "fy"][axis]
        s = {
            "kind": "SL_both",
            "axis": axis,
            "chebyshev_orders": [0, 1, 2, 3],
            "feature_count": 18,
            "raw_transform": "z=2*xi-1",
            "normalization": {
                "kind": "column RMS",
                "n": 1024,
                "grid": "unit-interval midpoints",
                "floor": 1e-12,
                "mean_subtract": False,
            },
            "frequencies": [params[freq] / 2] if kind == "source" else [1.0],
            "gaussian_centers": (
                [min(max(params[coord] + off * sigma, 0.01), 0.99) for off in [-1, 0, 1]]
                if kind == "source"
                else [0.25, 0.5, 0.75]
            ),
            "gaussian_widths": (
                [sigma * v for v in [0.5, 1, 2, 4]]
                if kind == "source"
                else [0.0625, 0.125, 0.25, 0.5]
            ),
        }
        self.spec = s
        self.bank = FrozenRMSAxis(s).double()

    def forward(self, x):
        return self.bank(x)

    def envelope(self, x):
        return (
            x
            if self.family == "F1" and self.axis == 1
            else (x * (1 - x)) ** (2 if self.family == "F2" else 1)
        )


def make(cfg, device):
    torch.manual_seed(cfg["seed"])
    model = Model(cfg)
    if cfg["method"] == "spinn" and cfg.get("bank", "polynomial") != "polynomial":
        banks = nn.ModuleList(
            LegacyBank(cfg["family"], j, cfg["parameters"], cfg["bank"]) for j in range(2)
        )
        m = 18
        w = min(
            range(2, 80),
            key=lambda w: abs(2 * (2 * w * w + (3 * (m + 1) + 21) * w + 16) + 16 - 6752),
        )
        torch.manual_seed(cfg["seed"])
        model.banks = banks
        model.branches = nn.ModuleList(ModifiedAxis(b, w) for b in banks)
    return model.double().to(device)
