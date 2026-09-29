"""Distributional and financial-shape metrics for sets of IV surfaces (numpy, shape (n, S, K)).

Follows the protocol of Brooks et al. (2026) so numbers can be compared qualitatively:
global marginal W1, sliced Wasserstein, quantile-surface errors, and W1 between shape-factor
distributions. Adds RBF-MMD with a median-heuristic bandwidth. All IV quantities are in vol points
(x100) when reported.
"""
import numpy as np
from scipy.stats import wasserstein_distance


def w1_global(real, gen):
    return wasserstein_distance(real.ravel(), gen.ravel())


def sliced_w(real, gen, n_proj=300, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = real.reshape(len(real), -1), gen.reshape(len(gen), -1)
    P = rng.standard_normal((X.shape[1], n_proj))
    P /= np.linalg.norm(P, axis=0, keepdims=True)
    return float(np.mean([wasserstein_distance(X @ P[:, i], Y @ P[:, i]) for i in range(n_proj)]))


def mmd_rbf(real, gen, max_n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X = real.reshape(len(real), -1)
    Y = gen.reshape(len(gen), -1)
    X = X[rng.choice(len(X), min(max_n, len(X)), replace=False)]
    Y = Y[rng.choice(len(Y), min(max_n, len(Y)), replace=False)]
    Z = np.concatenate([X, Y])
    d2 = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    bw = np.median(d2[d2 > 0])
    Kx = np.exp(-d2 / bw)
    n = len(X)
    kxx, kyy, kxy = Kx[:n, :n], Kx[n:, n:], Kx[:n, n:]
    return float(kxx.mean() + kyy.mean() - 2 * kxy.mean())


def quantile_errors(real, gen, qs=(0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)):
    """Mean absolute difference between pointwise quantile surfaces."""
    return {f"Q{int(q*100):02d}": float(np.mean(np.abs(np.quantile(real, q, 0) - np.quantile(gen, q, 0))))
            for q in qs}


def shape_factors(iv, x_grid):
    """Level, term structure, skew, curvature per surface (Brooks et al. definitions, x-grid)."""
    x = np.asarray(x_grid)
    atm = np.argmin(np.abs(x))
    put = x < -0.1
    call = x > 0.1
    level = iv[:, :, atm].mean(1)
    term = iv[:, -1, atm] - iv[:, 0, atm]
    skew = iv[:, :, put].mean((1, 2)) - iv[:, :, call].mean((1, 2))
    curv = 0.5 * (iv[:, :, put].mean((1, 2)) + iv[:, :, call].mean((1, 2))) - level
    return dict(level=level, term=term, skew=skew, curvature=curv)


def shape_w1(real, gen, x_grid):
    a, b = shape_factors(real, x_grid), shape_factors(gen, x_grid)
    return {f"W1_{k}": float(wasserstein_distance(a[k], b[k])) for k in a}


def coverage(real, gen, q=(0.01, 0.99)):
    """Fraction of real surface nodes inside the generated [q_lo, q_hi] pointwise band."""
    lo, hi = np.quantile(gen, q[0], 0), np.quantile(gen, q[1], 0)
    return float(np.mean((real >= lo) & (real <= hi)))


def full_report(real, gen, x_grid):
    ok = np.all(np.isfinite(gen), axis=(1, 2))
    gen = gen[ok]
    r = dict(n=int(ok.sum()), W1=w1_global(real, gen) * 100, SWD=sliced_w(real, gen) * 100,
             MMD=mmd_rbf(real, gen), band_coverage_98=coverage(real, gen))
    r.update({k: v * 100 for k, v in quantile_errors(real, gen).items()})
    r.update({k: v * 100 for k, v in shape_w1(real, gen, x_grid).items()})
    return r
