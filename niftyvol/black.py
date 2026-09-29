"""Vectorised Black-76 pricing and implied-volatility inversion in forward-normalised units.

All prices are undiscounted and divided by the forward, strikes are kappa = K / F, and the
volatility enters only through the total standard deviation v = sigma * sqrt(tau).
"""
import numpy as np
from scipy.special import ndtr


def black_otm(kappa, v):
    """Forward-normalised OTM price: put for kappa < 1, call for kappa >= 1."""
    kappa, v = np.broadcast_arrays(np.asarray(kappa, float), np.asarray(v, float))
    k = np.log(kappa)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = -k / v + 0.5 * v
    d2 = d1 - v
    call = ndtr(d1) - kappa * ndtr(d2)
    put = kappa * ndtr(-d2) - ndtr(-d1)
    return np.where(kappa >= 1.0, call, put)


def black_call(kappa, v):
    kappa, v = np.broadcast_arrays(np.asarray(kappa, float), np.asarray(v, float))
    d1 = -np.log(kappa) / v + 0.5 * v
    return ndtr(d1) - kappa * ndtr(d1 - v)


def implied_total_std(price, kappa, lo=1e-5, hi=6.0, iters=100):
    """Bisection for v such that black_otm(kappa, v) = price. NaN where price is outside bounds.

    Bisection is slower than Newton but cannot diverge in the wings, which is where Newton
    silently returns garbage on real quotes.
    """
    price, kappa = np.broadcast_arrays(np.asarray(price, float), np.asarray(kappa, float))
    upper = np.where(kappa >= 1.0, 1.0, kappa)  # OTM price bound as v -> infinity
    bad = ~np.isfinite(price) | (price <= 0) | (price >= upper)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(iters):
        m = 0.5 * (a + b)
        f = black_otm(kappa, m) - price
        a = np.where(f < 0, m, a)
        b = np.where(f < 0, b, m)
    v = 0.5 * (a + b)
    v[bad] = np.nan
    v[(v <= lo * 1.01) | (v >= hi * 0.99)] = np.nan
    return v


def implied_vol(price, kappa, tau):
    return implied_total_std(price, kappa) / np.sqrt(tau)
