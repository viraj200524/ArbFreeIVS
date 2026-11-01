"""Discrete local-variance chart on a forward-moneyness lattice.

Conventions
-----------
x        : lattice nodes x_0 < ... < x_N (strike / forward), with x = 1 a node.
u[j, i]  : time value of the undiscounted forward-normalised call at maturity j.
c[j, i]  : call price, c = u + (1 - x)^+. Row 0 is the payoff, so a surface has
           M + 1 rows.
theta    : log b, shape (..., M, N - 1). b[j, i] > 0 is the one-step variance
           budget at interior node i of step j. Unconstrained theta always
           decodes to a valid surface.

The recursion is (I - diag(b) D2) c_j = c_{j-1} on interior nodes with boundary
values held at the payoff (Andreasen and Huge 2011; Buehler and Ryskin 2017).
Time value is the numerical state because c loses all wing precision to rounding
when it is close to the payoff.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.special import ndtr


def sinh_lattice(xmin=0.3, xmax=2.6, centre=1.0, n=61, density=0.12):
    """Non-uniform lattice concentrating nodes near the forward; x = 1 is a node."""
    lo, hi = np.arcsinh((xmin - centre) / density), np.arcsinh((xmax - centre) / density)
    x = centre + density * np.sinh(np.linspace(lo, hi, n))
    x[np.argmin(np.abs(x - centre))] = centre
    return x


def stencil(x):
    """Lower and upper coefficients of the three-point second difference."""
    h = np.diff(x)
    hl, hr = h[:-1], h[1:]
    return 2.0 / (hl * (hl + hr)), 2.0 / (hr * (hl + hr))


def payoff(x):
    return np.maximum(1.0 - x, 0.0)


def second_difference(c, x):
    alpha, gamma = stencil(x)
    return alpha * c[..., :-2] - (alpha + gamma) * c[..., 1:-1] + gamma * c[..., 2:]


def atm_index(x):
    i = int(np.argmin(np.abs(x - 1.0)))
    if x[i] != 1.0:
        raise ValueError("the lattice must contain the forward x = 1 as a node")
    return i


def payoff_second_difference(x):
    """Second difference of (1 - x)^+ on interior nodes: one spike at the forward."""
    out = np.zeros(len(x) - 2)
    i = atm_index(x)
    out[i - 1] = 2.0 / (x[i + 1] - x[i - 1])
    return out


def decode_time_value(theta, x):
    """Map theta (..., M, N-1) to time values (..., M+1, N+1) by batched Thomas solves."""
    theta = np.asarray(theta, dtype=float)
    alpha, gamma = stencil(x)
    spike = payoff_second_difference(x)
    b = np.exp(theta)
    M, n_int = theta.shape[-2:]
    out = np.zeros(theta.shape[:-2] + (M + 1, n_int + 2))
    for j in range(M):
        bj = b[..., j, :]
        lower = -bj * alpha
        upper = -bj * gamma
        diag = 1.0 + bj * (alpha + gamma)
        rhs = out[..., j, 1:-1] + bj * spike
        cp = np.zeros_like(rhs)
        dp = np.zeros_like(rhs)
        cp[..., 0] = upper[..., 0] / diag[..., 0]
        dp[..., 0] = rhs[..., 0] / diag[..., 0]
        for i in range(1, n_int):
            den = diag[..., i] - lower[..., i] * cp[..., i - 1]
            cp[..., i] = upper[..., i] / den
            dp[..., i] = (rhs[..., i] - lower[..., i] * dp[..., i - 1]) / den
        sol = out[..., j + 1, 1:-1]
        sol[..., -1] = dp[..., -1]
        for i in range(n_int - 2, -1, -1):
            sol[..., i] = dp[..., i] - cp[..., i] * sol[..., i + 1]
    return out


def decode(theta, x):
    return decode_time_value(theta, x) + payoff(x)


def encode_time_value(u, x):
    """Closed-form inverse, from time values. Requires the open polytope."""
    d2 = second_difference(u[..., 1:, :], x) + payoff_second_difference(x)
    dt = u[..., 1:, 1:-1] - u[..., :-1, 1:-1]
    return np.log(dt) - np.log(d2)


def in_open_polytope(u, x):
    """Strict convexity and strict calendar increase, from time values."""
    d2 = second_difference(u[..., 1:, :], x) + payoff_second_difference(x)
    dt = u[..., 1:, 1:-1] - u[..., :-1, 1:-1]
    return (d2 > 0).all(axis=(-1, -2)) & (dt > 0).all(axis=(-1, -2))


def log_abs_det_jacobian(theta, x):
    """log|det d vec(c) / d vec(theta)| in O(NM) from the block-triangular form."""
    u = decode_time_value(theta, x)
    alpha, gamma = stencil(x)
    b = np.exp(theta)
    d2 = second_difference(u[..., 1:, :], x) + payoff_second_difference(x)
    diag = 1.0 + b * (alpha + gamma)
    log_det_tri = np.zeros(theta.shape[:-1])
    pivot = diag[..., 0]
    log_det_tri = log_det_tri + np.log(pivot)
    for i in range(1, theta.shape[-1]):
        pivot = diag[..., i] - (b[..., i] * alpha[i]) * (b[..., i - 1] * gamma[i - 1]) / pivot
        log_det_tri = log_det_tri + np.log(pivot)
    return (np.log(d2).sum(-1) + theta.sum(-1) - log_det_tri).sum(-1)


def kernels(theta_j, x):
    """Dense one-step kernel P = (I - L)^{-1} on all lattice nodes (for checks)."""
    alpha, gamma = stencil(x)
    b = np.exp(theta_j)
    n = len(x)
    gen = np.zeros((n, n))
    for k in range(1, n - 1):
        gen[k, k - 1] = b[k - 1] * alpha[k - 1]
        gen[k, k + 1] = b[k - 1] * gamma[k - 1]
        gen[k, k] = -(gen[k, k - 1] + gen[k, k + 1])
    return np.linalg.inv(np.eye(n) - gen)


def lattice_measure(c_row, x):
    """Atoms of the measure on x implied by one row of prices."""
    slopes = np.diff(c_row) / np.diff(x)
    mass = np.empty_like(c_row)
    mass[1:-1] = slopes[1:] - slopes[:-1]
    mass[0] = 1.0 + slopes[0]
    mass[-1] = -slopes[-1]
    return mass


# ---------------------------------------------------------------- arbitrage LP
def constraint_matrix(x, M):
    """Sparse A, b with A vec(c) >= b describing the static no-arbitrage polytope.

    Variables are rows 1..M of c at all N+1 nodes, so a generated surface with
    wrong boundary values is also measured. Each row is a semi-static portfolio
    whose terminal value is bounded below by the floor b.
    """
    n = len(x)
    nv = M * n
    h = np.diff(x)
    rows, cols, vals, rhs, kinds = [], [], [], [], []
    pay = payoff(x)
    idx = lambda j, i: j * n + i
    r = 0

    def add(entries, floor, kind):
        nonlocal r
        for col, val in entries:
            rows.append(r)
            cols.append(col)
            vals.append(val)
        rhs.append(floor)
        kinds.append(kind)
        r += 1

    for j in range(M):
        for i in range(1, n - 1):
            add([(idx(j, i - 1), 1 / h[i - 1]),
                 (idx(j, i), -(1 / h[i - 1] + 1 / h[i])),
                 (idx(j, i + 1), 1 / h[i])], 0.0, "butterfly")
        # butterfly on strikes {0, x_0, x_1}; the zero-strike call is the forward, worth 1
        add([(idx(j, 0), -(1 / h[0] + 1 / x[0])), (idx(j, 1), 1 / h[0])], -1.0 / x[0], "butterfly_0")
        add([(idx(j, n - 2), 1 / h[-1]), (idx(j, n - 1), -1 / h[-1])], 0.0, "spread_hi")
        add([(idx(j, n - 1), 1.0)], 0.0, "lower_bound")
        for i in range(n):
            if j == 0:
                add([(idx(0, i), 1.0)], pay[i], "calendar")
            else:
                add([(idx(j, i), 1.0), (idx(j - 1, i), -1.0)], 0.0, "calendar")
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    return A, np.array(rhs), np.array(kinds)


def arbitrage_violations(c, x, tol=0.0):
    """Number of violated rows and the largest violation, for one surface."""
    A, b, _ = constraint_matrix(x, c.shape[0] - 1)
    slack = A @ c[1:].ravel() - b
    return int((slack < -tol).sum()), float(max(0.0, -slack.min()))


LP_OPTIONS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def arbitrage_capacity(c_vec, A, b, w=None, solve_dual=False):
    """Primal LP: min sum w_i |u_i - c_i| s.t. A u >= b. Returns value and projection.

    With solve_dual, also returns the optimum of the dual, max l'(b - A c) with
    l >= 0 and |A'l| <= w, computed by an independent LP solve.
    """
    n = len(c_vec)
    w = np.ones(n) if w is None else w
    A_ub = sp.hstack([-A, A], format="csr")
    b_ub = (A @ c_vec) - b
    res = linprog(np.r_[w, w], A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs",
                  options=LP_OPTIONS)
    if res.status != 0:
        raise RuntimeError(res.message)
    u = c_vec + res.x[:n] - res.x[n:]
    if not solve_dual:
        return res.fun, u
    gap = b - A @ c_vec
    At = A.T.tocsr()
    A_d = sp.vstack([At, -At], format="csr")
    dual = linprog(-gap, A_ub=A_d, b_ub=np.r_[w, w], bounds=(0, None), method="highs",
                   options=LP_OPTIONS)
    if dual.status != 0:
        raise RuntimeError(dual.message)
    return res.fun, u, -dual.fun, dual.x


def spread_gap(c_vec, A, b, s):
    """min rho s.t. A u >= b and |u - c| <= rho s. rho <= 1 iff no arbitrage net of spread."""
    n = len(c_vec)
    A1 = sp.hstack([-A, sp.csr_matrix((A.shape[0], 1))], format="csr")
    eye = sp.identity(n, format="csr")
    sv = sp.csr_matrix(-s.reshape(-1, 1))
    A2 = sp.hstack([eye, sv], format="csr")
    A3 = sp.hstack([-eye, sv], format="csr")
    A_ub = sp.vstack([A1, A2, A3], format="csr")
    b_ub = np.r_[-b, c_vec, -c_vec]
    res = linprog(np.r_[np.zeros(n), 1.0], A_ub=A_ub, b_ub=b_ub,
                  bounds=[(None, None)] * n + [(0, None)], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    return res.x[-1]


def margin_projection(u_rows, x, eps_density=1e-7, eps_time=1e-7, weights=None):
    """L1 projection of time values onto the tightened polytope used before encoding.

    u_rows has shape (M, N+1), maturities only. Boundary time values are pinned at
    zero; the convexity and calendar margins keep theta finite. Returns (M+1, N+1).
    """
    M = u_rows.shape[0]
    n = len(x)
    n_int = n - 2
    nv = M * n_int
    alpha, gamma = stencil(x)
    spike = payoff_second_difference(x)
    weights = np.ones(nv) if weights is None else weights
    target = u_rows[:, 1:-1].ravel()
    rows, cols, vals, lo = [], [], [], []
    r = 0
    idx = lambda j, i: j * n_int + i
    for j in range(M):
        for i in range(n_int):
            rows.append(r); cols.append(idx(j, i)); vals.append(-(alpha[i] + gamma[i]))
            if i > 0:
                rows.append(r); cols.append(idx(j, i - 1)); vals.append(alpha[i])
            if i < n_int - 1:
                rows.append(r); cols.append(idx(j, i + 1)); vals.append(gamma[i])
            lo.append(eps_density - spike[i])
            r += 1
        for i in range(n_int):
            rows.append(r); cols.append(idx(j, i)); vals.append(1.0)
            if j > 0:
                rows.append(r); cols.append(idx(j - 1, i)); vals.append(-1.0)
            lo.append(eps_time)
            r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, nv))
    A_ub = sp.hstack([-A, A], format="csr")
    b_ub = (A @ target) - np.array(lo)
    res = linprog(np.r_[weights, weights], A_ub=A_ub, b_ub=b_ub,
                  bounds=(0, None), method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    sol = target + res.x[:nv] - res.x[nv:]
    out = np.zeros((M + 1, n))
    out[1:, 1:-1] = sol.reshape(M, n_int)
    return out, res.fun


def project_l2(c_vec, A, b, weights=None):
    """Weighted Euclidean projection onto {u: A u >= b}, by OSQP at high accuracy."""
    import osqp
    n = len(c_vec)
    w = np.ones(n) if weights is None else weights
    solver = osqp.OSQP()
    solver.setup(P=sp.diags(w, format="csc"), q=-(w * c_vec), A=A.tocsc(), l=b,
                 u=np.full(len(b), np.inf), verbose=False, eps_abs=1e-10, eps_rel=1e-10,
                 max_iter=200000, polishing=True)
    return solver.solve().x


# --------------------------------------------------------------- Black helpers
def black_time_value(x, w):
    """Time value of the forward-normalised Black call: the out-of-the-money price."""
    s = np.sqrt(np.maximum(w, 1e-300))
    d1 = (-np.log(x) + 0.5 * w) / s
    d2 = d1 - s
    put = x * ndtr(-d2) - ndtr(-d1)
    call = ndtr(d1) - x * ndtr(d2)
    return np.where(x < 1.0, put, call)


def implied_total_variance(u, x, iters=70):
    """Vectorised bisection on total variance, from time values; NaN if out of range."""
    x = np.broadcast_to(x, np.shape(u))
    lo = np.full(np.shape(u), 1e-10)
    hi = np.full(np.shape(u), 25.0)
    for _ in range(iters):
        mid = np.sqrt(lo * hi)
        over = black_time_value(x, mid) > u
        hi = np.where(over, mid, hi)
        lo = np.where(over, lo, mid)
    return np.where(u <= 0, np.nan, np.sqrt(lo * hi))
