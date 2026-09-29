"""Static no-arbitrage test battery for gridded implied-volatility surfaces.

The primary battery uses the *discrete* price-space conditions (Carr & Madan 2005; Davis & Hobson
2007), which are the correct object on a finite grid:
  bounds      (1 - kappa)^+ <= c <= 1                        (forward-normalised call c)
  call spread -1 <= dc/dkappa <= 0 between adjacent strikes
  butterfly   slopes non-decreasing in strike (discrete convexity)
  calendar    total variance non-decreasing in maturity at fixed log-moneyness
For comparability with the literature it also reports the finite-difference Durrleman test used by
most generative papers and the implied-vol calendar test of Brooks et al. (2026), which is *not*
a valid calendar condition (the correct condition is on total variance) and is reported only to
show how much the choice of test moves a compliance number.

Surfaces have shape (..., n_tenor, n_x) with nodes k_ij = x_j * sqrt(tau_i).
"""
import numpy as np

from .black import black_call


def _calls(iv, tau, k):
    return black_call(np.exp(k), iv * np.sqrt(tau)[:, None])


def check(iv, tenor_days, x_grid, tol=1e-7):
    """Return a dict of boolean arrays (shape iv.shape[:-2]) — True means the test PASSES."""
    iv = np.asarray(iv, float)
    tau = np.asarray(tenor_days, float) / 365.0
    k = np.asarray(x_grid)[None, :] * np.sqrt(tau)[:, None]            # (nT, nX)
    kappa = np.exp(k)
    finite = np.all(np.isfinite(iv), axis=(-1, -2)) & np.all(iv > 0, axis=(-1, -2))
    ivs = np.where(np.isfinite(iv) & (iv > 0), iv, 0.2)
    c = _calls(ivs, tau, k)                                             # (..., nT, nX)

    bounds = np.all(c >= np.maximum(1 - kappa, 0) - tol, axis=(-1, -2)) & np.all(c <= 1 + tol, axis=(-1, -2))
    slope = np.diff(c, axis=-1) / np.diff(kappa, axis=-1)
    spread = np.all(slope <= tol, axis=(-1, -2)) & np.all(slope >= -1 - tol, axis=(-1, -2))
    # butterfly: also include the boundary slopes to kappa=0 (c=1) — the left-most call slope must
    # be >= (c_0 - 1)/kappa_0, which is the convexity condition against the zero-strike call
    s0 = (c[..., :1] - 1.0) / kappa[:, :1]
    slopes = np.concatenate([s0, slope], axis=-1)
    fly = np.all(np.diff(slopes, axis=-1) >= -tol, axis=(-1, -2))

    # calendar: w_{i+1} interpolated (linear in k) at the nodes of slice i
    w = ivs ** 2 * tau[:, None]
    cal = np.ones(iv.shape[:-2], bool)
    for i in range(len(tau) - 1):
        wn = _interp_last(k[i], k[i + 1], w[..., i + 1, :])
        cal &= np.all(wn >= w[..., i, :] - tol, axis=-1)

    # literature variants
    dur = durrleman_fd(ivs, tau, k) >= -tol
    dur = np.all(dur, axis=(-1, -2))
    cal_iv = np.all(np.diff(ivs, axis=-2) >= -tol, axis=(-1, -2))       # Brooks et al. style

    out = dict(bounds=bounds & finite, call_spread=spread & finite, butterfly=fly & finite,
               calendar=cal & finite)
    out["all"] = out["bounds"] & out["call_spread"] & out["butterfly"] & out["calendar"]
    out["durrleman_fd"] = dur & finite
    out["calendar_iv_naive"] = cal_iv & finite
    return out


def _interp_last(xq, xp, fp):
    """np.interp along the last axis of fp with linear extrapolation (xp increasing)."""
    idx = np.clip(np.searchsorted(xp, xq) - 1, 0, len(xp) - 2)
    x0, x1 = xp[idx], xp[idx + 1]
    t = (xq - x0) / (x1 - x0)
    return fp[..., idx] * (1 - t) + fp[..., idx + 1] * t


def durrleman_fd(iv, tau, k):
    """Durrleman g(k) by central finite differences of total variance on each slice's own nodes."""
    w = iv ** 2 * tau[:, None]
    g = np.full(w.shape, np.inf)
    for i in range(len(tau)):
        kk = k[i]
        wi = w[..., i, :]
        h0 = kk[1:-1] - kk[:-2]
        h1 = kk[2:] - kk[1:-1]
        w1 = (wi[..., 2:] - wi[..., :-2]) / (h0 + h1)
        w2 = 2 * (wi[..., 2:] * h0 - wi[..., 1:-1] * (h0 + h1) + wi[..., :-2] * h1) / (h0 * h1 * (h0 + h1))
        wc = wi[..., 1:-1]
        kc = kk[1:-1]
        g[..., i, 1:-1] = (1 - kc * w1 / (2 * wc)) ** 2 - w1 ** 2 / 4 * (1 / wc + 0.25) + w2 / 2
    return g


def summarise(res):
    return {k: float(np.mean(v)) for k, v in res.items()}
