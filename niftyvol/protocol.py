"""Evaluation protocol of Bajalica et al. (2026, arXiv:2608.00616) on fixed-moneyness grids, plus the
discrete static-arbitrage battery used in this project. numpy only.

Surfaces: (n, T, M) implied vols as decimals on tenors tau (T,) in years and moneyness m = K/S (M,).

Their metrics (reported in vol units, quantiles in percentage points):
  global W1  : Wasserstein-1 between pooled IV values
  SWD        : sliced Wasserstein over 300 random projections of the flattened surfaces
  quantile W1: mean |Q_gen(q) - Q_emp(q)| over nodes, q in {.05, .25, .5, .75, .95, .99}
  shape W1   : W1 between distributions of level / term structure / skew / curvature
Their compliance battery (as stated in the paper): IV non-decreasing in maturity, IV non-increasing in
moneyness ("call spread") and Durrleman g >= 0 by central differences — note the first two are shape
conditions, not no-arbitrage conditions. Ours: discrete price-space bounds, call spread, butterfly and
total-variance calendar (the conditions that define static arbitrage on a finite grid).
"""
import numpy as np
from scipy.special import ndtr

QS = (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)


def w1(a, b):
    a, b = np.sort(np.ravel(a)), np.sort(np.ravel(b))
    v = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(a, v[:-1], "right") / len(a)
    fb = np.searchsorted(b, v[:-1], "right") / len(b)
    return float(np.sum(np.abs(fa - fb) * np.diff(v)))


def swd(real, gen, n_proj=300, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = real.reshape(len(real), -1), gen.reshape(len(gen), -1)
    P = rng.standard_normal((X.shape[1], n_proj))
    P /= np.linalg.norm(P, axis=0, keepdims=True)
    return float(np.mean([w1(X @ P[:, i], Y @ P[:, i]) for i in range(n_proj)]))


def mmd_rbf(real, gen, max_n=2000, seed=0):
    rng = np.random.default_rng(seed)
    X, Y = real.reshape(len(real), -1), gen.reshape(len(gen), -1)
    X = X[rng.choice(len(X), min(max_n, len(X)), replace=False)]
    Y = Y[rng.choice(len(Y), min(max_n, len(Y)), replace=False)]
    Z = np.concatenate([X, Y])
    sq = (Z ** 2).sum(1)
    d2 = np.maximum(sq[:, None] + sq[None] - 2 * Z @ Z.T, 0)
    K = np.exp(-d2 / np.median(d2[d2 > 0]))
    n = len(X)
    return float(K[:n, :n].mean() + K[n:, n:].mean() - 2 * K[:n, n:].mean())


def quantile_errors(real, gen, qs=QS):
    return {f"Q{int(round(q * 100)):02d}": float(np.mean(np.abs(np.quantile(real, q, 0) - np.quantile(gen, q, 0))))
            for q in qs}


def shape_factors(iv, m, put=0.9, call=1.1):
    atm = int(np.argmin(np.abs(m - 1.0)))
    level = iv[:, :, atm].mean(1)
    pw, cw = iv[:, :, m <= put].mean((1, 2)), iv[:, :, m >= call].mean((1, 2))
    return dict(level=level, term=iv[:, -1, atm] - iv[:, 0, atm], skew=pw - cw, curvature=0.5 * (pw + cw) - level)


def report(real, gen, m, tau):
    """All distributional metrics, in vol points (x100) except MMD."""
    ok = np.all(np.isfinite(gen), (1, 2))
    gen = gen[ok]
    r = dict(n=int(ok.sum()), W1=w1(real, gen) * 100, SWD=swd(real, gen) * 100, MMD=mmd_rbf(real, gen))
    r.update({k: v * 100 for k, v in quantile_errors(real, gen).items()})
    a, b = shape_factors(real, m), shape_factors(gen, m)
    r.update({f"W1_{k}": w1(a[k], b[k]) * 100 for k in a})
    return r


# ------------------------------------------------------------------ compliance batteries

def durrleman(iv, tau, k):
    """g(k) by central differences on a uniform-or-not k grid shared by all tenors."""
    w = iv ** 2 * tau[:, None]
    h0, h1 = k[1:-1] - k[:-2], k[2:] - k[1:-1]
    w1_ = (w[..., 2:] - w[..., :-2]) / (h0 + h1)
    w2_ = 2 * (w[..., 2:] * h0 - w[..., 1:-1] * (h0 + h1) + w[..., :-2] * h1) / (h0 * h1 * (h0 + h1))
    wc = np.maximum(w[..., 1:-1], 1e-12)
    kc = k[1:-1]
    return (1 - kc * w1_ / (2 * wc)) ** 2 - w1_ ** 2 / 4 * (1 / wc + 0.25) + w2_ / 2


def battery_bajalica(iv, tau, m, tol=0.0):
    """Their three tests (paper text): sigma calendar, sigma 'call spread', Durrleman butterfly."""
    k = np.log(m)
    cal = np.all(np.diff(iv, axis=-2) >= -tol, axis=(-1, -2))
    spr = np.all(np.diff(iv, axis=-1) <= tol, axis=(-1, -2))
    fly = np.all(durrleman(iv, tau, k) >= -tol, axis=(-1, -2))
    return dict(calendar=cal, call_spread=spr, butterfly=fly, all=cal & spr & fly)


def battery_discrete(iv, tau, m, tol=1e-7, fwd_carry=None):
    """Discrete static no-arbitrage on a common K/S grid.

    Prices are forward-normalised calls c(kappa) = C/(D F) with kappa = K/F; with spot moneyness m and a
    carry factor F/S = exp(r_q tau) per tenor (default 1, i.e. m treated as forward moneyness).
    Calendar: total variance at fixed K/F non-decreasing in maturity (interpolated in log K/F).
    """
    fc = np.ones_like(tau) if fwd_carry is None else np.asarray(fwd_carry)
    kap = m[None, :] / fc[:, None]                               # (T, M)
    k = np.log(kap)
    v = iv * np.sqrt(tau)[:, None]
    d1 = -k / np.maximum(v, 1e-12) + 0.5 * v
    c = ndtr(d1) - kap * ndtr(d1 - v)                             # (..., T, M)
    bounds = np.all((c >= np.maximum(1 - kap, 0) - tol) & (c <= 1 + tol), axis=(-1, -2))
    s = np.diff(c, axis=-1) / np.diff(kap, axis=-1)
    spread = np.all((s <= tol) & (s >= -1 - tol), axis=(-1, -2))
    s0 = (c[..., :1] - 1.0) / kap[:, :1]
    fly = np.all(np.diff(np.concatenate([s0, s], axis=-1), axis=-1) >= -tol, axis=(-1, -2))
    w = iv ** 2 * tau[:, None]
    cal = np.ones(iv.shape[:-2], bool)
    for i in range(len(tau) - 1):
        wn = np.stack([np.interp(k[i], k[i + 1], row) for row in w[..., i + 1, :].reshape(-1, w.shape[-1])])
        wn = wn.reshape(w[..., i, :].shape)
        cal &= np.all(wn >= w[..., i, :] - tol, axis=-1)
    allp = bounds & spread & fly & cal
    return dict(bounds=bounds, call_spread=spread, butterfly=fly, calendar=cal, all=allp)


def compliance(iv, tau, m, fwd_carry=None):
    """Pass rates (%) under both batteries."""
    b, d = battery_bajalica(iv, tau, m), battery_discrete(iv, tau, m, fwd_carry=fwd_carry)
    out = {f"bajalica_{k}": float(v.mean() * 100) for k, v in b.items()}
    out.update({f"discrete_{k}": float(v.mean() * 100) for k, v in d.items()})
    return out


def bootstrap_noise_floor(real, n_gen=5000, reps=20, seed=0, m=None, tau=None):
    """Metrics of a perfect generator: n_gen surfaces resampled from the real set itself.
    Without the grid (m, tau) only W1 and SWD; with it, every metric of `report`."""
    rng = np.random.default_rng(seed)
    out = {}
    for r in range(reps):
        s = real[rng.integers(0, len(real), n_gen)]
        if m is None:
            row = {"W1": w1(real, s) * 100, "SWD": swd(real, s, n_proj=100, seed=r) * 100}
        else:
            row = {k: v for k, v in report(real, s, m, tau).items() if k != "n"}
        for k, v in row.items():
            out.setdefault(k, []).append(v)
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in out.items()}
