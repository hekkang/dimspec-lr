"""Independent CPU-only references; no training imports or random parameter draws.

solve_heat(p, n), solve_plate(p, n) -> dict with solution[n,n], coords[n*n,2]
(C order, meshgrid indexing='ij'), algebraic_residual (raw relative L2).
The *_rhs helpers share exactly the same discretizations for fixed witnesses.
"""

import time
import numpy as np
from scipy.linalg import solve_banded
from scipy import sparse
from scipy.sparse.linalg import splu

SOURCE_KEYS = ("fx", "fy", "phase", "cx", "cy", "width_squared")


def _grid(n):
    if isinstance(n, bool) or int(n) != n or n < 5:
        raise ValueError("n must be an integer >= 5, including both endpoints")
    n = int(n)
    a = np.linspace(0.0, 1.0, n)
    x, z = np.meshgrid(a, a, indexing="ij")
    return a, x, z, np.column_stack((x.ravel(), z.ravel()))


def _number(p, name, positive=False):
    v = float(p[name])
    if not np.isfinite(v) or (positive and v <= 0):
        raise ValueError("invalid finite/positive parameter: " + name)
    return v


def _source(p, x, z, heat=False):
    fx, fy, phase, cx, cy = [_number(p, k) for k in SOURCE_KEYS[:-1]]
    w = _number(p, "width_squared", positive=True)
    f = np.sin(np.pi * (fx * x + fy * z + phase))
    f += 0.3 * np.exp(-((x - cx) ** 2 + (z - cy) ** 2) / w)
    return np.sin(np.pi * x) * f if heat else f


def _forcing_values(forcing, x, z):
    f = np.asarray(forcing(x, z), dtype=np.float64)
    f = np.broadcast_to(f, x.shape).copy()
    if not np.isfinite(f).all():
        raise ValueError("nonfinite forcing")
    return f


def _result(a, coords, u, residual, seconds, **extra):
    if not np.isfinite(u).all() or not np.isfinite(residual):
        raise ArithmeticError("nonfinite solution or residual")
    return dict(
        solution=u,
        coords=coords,
        axis0=a,
        axis1=a.copy(),
        n=len(a),
        algebraic_residual=float(residual),
        linear_relative_residual=float(residual),
        wall_seconds=seconds,
        ordering="ij/C",
        **extra
    )


def solve_heat_rhs(parameters, n, forcing):
    """CN with endpoint trapezoidal forcing; homogeneous spatial BC and t=0."""
    started = time.monotonic()
    a, x, t, coords = _grid(n)
    n, h = len(a), a[1] - a[0]
    nu = _number(parameters, "nu", positive=True)
    c = _number(parameters, "c")
    f = _forcing_values(forcing, x, t)
    dt, m = h, n - 2
    diag = 2 * nu / h**2 + c
    off = -nu / h**2
    ld, lo = 1 + dt * diag / 2, dt * off / 2
    band = np.zeros((3, m))
    band[0, 1:], band[1], band[2, :-1] = lo, ld, lo
    u = np.zeros((n, n), dtype=np.float64)
    residual_squared, rhs_squared, max_step = 0.0, 0.0, 0.0
    for j in range(n - 1):
        v = u[1:-1, j]
        rhs = (1 - dt * diag / 2) * v + dt * (f[1:-1, j] + f[1:-1, j + 1]) / 2
        rhs[:-1] -= lo * v[1:]
        rhs[1:] -= lo * v[:-1]
        w = solve_banded((1, 1), band, rhs, check_finite=False)
        r = ld * w - rhs
        r[:-1] += lo * w[1:]
        r[1:] += lo * w[:-1]
        rn, bn = np.linalg.norm(r), np.linalg.norm(rhs)
        residual_squared += rn**2
        rhs_squared += bn**2
        max_step = max(max_step, float(rn / max(bn, np.finfo(float).tiny)))
        u[1:-1, j + 1] = w
    rel = np.sqrt(residual_squared) / max(np.sqrt(rhs_squared), np.finfo(float).tiny)
    return _result(
        a,
        coords,
        u,
        rel,
        time.monotonic() - started,
        max_step_relative_residual=max_step,
        residual_definition="L2 of all raw CN matrix residuals / L2 of all step RHS",
        discretization="CN, trapezoidal endpoint forcing, centered D2",
        boundary="u(0,t)=u(1,t)=u(x,0)=0",
    )


def solve_heat(parameters, n):
    return solve_heat_rhs(parameters, n, lambda x, t: _source(parameters, x, t, heat=True))


def plate_operator(parameters, n):
    """Interior matrix for CLAMPED edges, x-first C flattening.

    u_0=0 and (u_1-u_-1)/(2h)=0 imply u_-1=u_1.
    Thus the first D4 row is (7,-4,1)/h^4 (last reflected).
    Dirichlet D2@D2 alone has first diagonal 5/h^4 and is Navier;
    adding 2/h^4 on each endpoint diagonal enforces the slope ghost.
    The mixed D2x D2y uses only zero-valued physical boundary nodes.
    """
    a, _, _, _ = _grid(n)
    m, h = len(a) - 2, a[1] - a[0]
    gamma = _number(parameters, "gamma", positive=True)
    c = _number(parameters, "c")
    d2 = (
        sparse.diags(
            (np.ones(m - 1), -2 * np.ones(m), np.ones(m - 1)),
            (-1, 0, 1),
            shape=(m, m),
            format="csc",
        )
        / h**2
    )
    edge = np.zeros(m)
    edge[[0, -1]] = 2 / h**4
    d4 = (d2 @ d2 + sparse.diags(edge, format="csc")).tocsc()
    eye = sparse.eye(m, format="csc")
    op = (
        sparse.kron(d4, eye, format="csc")
        + 2 * gamma * sparse.kron(d2, d2, format="csc")
        + gamma**2 * sparse.kron(eye, d4, format="csc")
        + c * sparse.eye(m * m, format="csc")
    ).tocsc()
    op.sum_duplicates()
    op.eliminate_zeros()
    return op


def solve_plate_rhs(parameters, n, forcing):
    """Sparse LU, with at most three residual-driven refinement corrections."""
    started = time.monotonic()
    a, x, y, coords = _grid(n)
    n = len(a)
    op = plate_operator(parameters, n)
    f = _forcing_values(forcing, x, y)
    b = f[1:-1, 1:-1].ravel(order="C").copy()
    lu = splu(op, permc_spec="MMD_AT_PLUS_A")
    v = lu.solve(b)
    scale = max(np.linalg.norm(b), np.finfo(float).tiny)
    r = op @ v - b
    history = [float(np.linalg.norm(r) / scale)]
    for _ in range(3):
        if history[-1] <= 1e-10:
            break
        candidate = v + lu.solve(-r)
        candidate_r = op @ candidate - b
        rel = float(np.linalg.norm(candidate_r) / scale)
        if rel >= history[-1]:
            break
        v, r = candidate, candidate_r
        history.append(rel)
    u = np.zeros((n, n), dtype=np.float64)
    u[1:-1, 1:-1] = v.reshape(n - 2, n - 2)
    return _result(
        a,
        coords,
        u,
        history[-1],
        time.monotonic() - started,
        residual_definition="norm(L@u_interior-f_interior,2)/norm(f_interior,2)",
        refinement_residual_history=history,
        matrix_nnz=op.nnz,
        factor_nnz=lu.L.nnz + lu.U.nnz,
        discretization="centered D2; reflected-ghost clamped D4; sparse LU",
        boundary="u=0 and centered reflected-ghost normal derivative=0 on every edge",
    )


def solve_plate(parameters, n):
    return solve_plate_rhs(parameters, n, lambda x, y: _source(parameters, x, y))
