"""Independent finite-difference references for H1 and A1."""

from __future__ import annotations


import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _assemble(size: int, bounds, stencil, boundary):
    x = np.linspace(bounds[0][0], bounds[0][1], size)
    y = np.linspace(bounds[1][0], bounds[1][1], size)
    hx, hy = x[1] - x[0], y[1] - y[0]
    if not np.isclose(hx, hy):
        raise ValueError("the locked references require a square mesh")
    h = float(hx)
    m = size - 2
    rows, cols, values = [], [], []
    rhs = np.empty(m * m, dtype=np.float64)
    for iy in range(1, size - 1):
        for ix in range(1, size - 1):
            row = (iy - 1) * m + ix - 1
            weights, source = stencil(x[ix], y[iy], h)
            rhs[row] = source
            for dx, dy, weight in weights:
                jx, jy = ix + dx, iy + dy
                if 1 <= jx < size - 1 and 1 <= jy < size - 1:
                    rows.append(row)
                    cols.append((jy - 1) * m + jx - 1)
                    values.append(weight)
                else:
                    rhs[row] -= weight * boundary(x[jx], y[jy])
    matrix = sparse.csr_matrix((values, (rows, cols)), shape=(m * m, m * m))
    solution = spsolve(matrix.tocsc(), rhs)
    relative_residual = np.linalg.norm(matrix @ solution - rhs) / max(
        np.linalg.norm(rhs), np.finfo(float).eps
    )
    field = np.empty((size, size), dtype=np.float64)
    for iy, yy in enumerate(y):
        for ix, xx in enumerate(x):
            field[iy, ix] = boundary(xx, yy)
    field[1:-1, 1:-1] = solution.reshape(m, m)
    return x, y, field, float(relative_residual)


def solve_h1(size: int, k0: float = 15.0):
    bounds = ((-1.0, 1.0), (-1.0, 1.0))

    def stencil(x, y, h):
        n = (
            1.0
            + 0.35 * np.exp(-((x - 0.25) ** 2 + (y + 0.15) ** 2) / 0.12)
            + 0.15 * np.sin(2.0 * np.pi * x * y)
        )
        q = float(k0) ** 2 * n**2
        source = np.exp(-120.0 * (np.hypot(x + 0.45, y - 0.15) - 0.18) ** 2)
        h2 = h * h
        return [
            (-1, 0, 1.0 / h2),
            (1, 0, 1.0 / h2),
            (0, -1, 1.0 / h2),
            (0, 1, 1.0 / h2),
            (0, 0, q - 4.0 / h2),
        ], source

    return _assemble(size, bounds, stencil, lambda x, y: 0.0)


def _a1_trace(y: float) -> float:
    g = np.exp(-150.0 * (y - 0.25) ** 2)
    g0 = np.exp(-150.0 * 0.25**2)
    g1 = np.exp(-150.0 * 0.75**2)
    return float(g - (1.0 - y) * g0 - y * g1)


def solve_a1(size: int, epsilon: float = 2.0e-3):
    bounds = ((0.0, 1.0), (0.0, 1.0))

    def boundary(x, y):
        return _a1_trace(y) if np.isclose(x, 0.0) else 0.0

    def stencil(x, y, h):
        bx = np.sin(np.pi * x) * np.cos(np.pi * y)
        by = -np.cos(np.pi * x) * np.sin(np.pi * y)
        h2 = h * h
        return [
            (-1, 0, -epsilon / h2 - bx / (2.0 * h)),
            (1, 0, -epsilon / h2 + bx / (2.0 * h)),
            (0, -1, -epsilon / h2 - by / (2.0 * h)),
            (0, 1, -epsilon / h2 + by / (2.0 * h)),
            (0, 0, 4.0 * epsilon / h2 + 0.1),
        ], 0.0

    return _assemble(size, bounds, stencil, boundary)
