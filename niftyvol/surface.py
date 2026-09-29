"""Raw NSE option quotes -> cleaned OTM implied vols -> per-expiry SVI slices -> fixed-grid surfaces.

Pipeline (one pass per trading day):
  1. keep traded contracts only (bhavcopy closes of untraded contracts are theoretical / stale)
  2. per expiry: forward F and discount D from put-call parity on near-ATM strike pairs
  3. OTM forward-normalised prices -> Black-76 implied vol (bisection, never diverges)
  4. per expiry: raw-SVI fit in total variance with a soft Durrleman penalty
  5. per fixed tenor: interpolate total variance linearly in maturity at fixed log-moneyness
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from .black import black_otm, implied_total_std

# Fixed evaluation grid. Moneyness is x = k / sqrt(tau) with k = log(K/F), so each tenor spans a
# comparable number of standard deviations; weekly slices would otherwise be pure extrapolation.
TENOR_DAYS = np.array([7, 14, 30, 60, 91, 182])
TENOR_NAMES = ["1W", "2W", "1M", "2M", "3M", "6M"]
X_GRID = np.array([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18])

# Rough annual money-market proxy, used only when parity cannot identify the discount factor
# (short maturities). A 1% rate error moves a 30-day forward-normalised price by < 0.1%.
RATE_PROXY = {2019: 0.060, 2020: 0.040, 2021: 0.034, 2022: 0.055, 2023: 0.068, 2024: 0.068,
              2025: 0.060, 2026: 0.055}


@dataclass
class SurfaceConfig:
    min_days: int = 3            # drop 0-2 DTE slices from surface construction
    max_days: int = 400
    min_price: float = 0.5       # rupees; 0.05 tick makes cheaper quotes meaningless
    min_contracts: int = 1
    min_quotes: int = 5          # per SVI slice
    parity_band: float = 0.04    # |K/S - 1| for put-call parity pairs
    max_abs_x: float = 0.9       # drop quotes further than this from ATM in x = k/sqrt(tau)
    parity_regression: bool = False  # NSE closes are non-synchronous: regression D is biased (r~9%)
    tenor_days: np.ndarray = field(default_factory=lambda: TENOR_DAYS.copy())
    x_grid: np.ndarray = field(default_factory=lambda: X_GRID.copy())


# ---------------------------------------------------------------- forwards & implied vols

def _wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, 0.5 * c[-1])]


def forward_discount(calls, puts, spot, tau, rate_proxy, band, regression=False):
    """Put-call parity C - P = D (F - K). Returns (F, D, n_pairs, method)."""
    m = calls.merge(puts, on="strike", suffixes=("_c", "_p"))
    m = m[(m["strike"] / spot - 1).abs() < band]
    if len(m) == 0:
        return np.nan, np.nan, 0, "none"
    K = m["strike"].values
    y = (m["close_c"] - m["close_p"]).values
    w = np.minimum(m["contracts_c"].values, m["contracts_p"].values).astype(float) + 1.0
    D = np.exp(-rate_proxy * tau)
    method = "proxy"
    if regression and tau >= 45 / 365 and len(m) >= 4 and np.ptp(K) > 0:
        # weighted OLS of y on K: slope = -D, intercept = D F
        W = w / w.sum()
        kb, yb = (W * K).sum(), (W * y).sum()
        slope = (W * (K - kb) * (y - yb)).sum() / (W * (K - kb) ** 2).sum()
        if np.exp(-0.15 * tau) <= -slope <= 1.0:
            D, method = -slope, "regression"
    F = _wmedian(K + y / D, w)
    return F, D, len(m), method


def clean_day(day: pd.DataFrame, spot: float, cfg: SurfaceConfig):
    """One trading day of raw option rows -> OTM quotes with IV, plus per-expiry forward table."""
    date = day["date"].iloc[0]
    opt = day[(day["instrument"] == "OPT") & (day["contracts"] >= cfg.min_contracts)
              & (day["close"] > 0)].copy()
    opt["days"] = (opt["expiry"] - date).dt.days
    opt = opt[(opt["days"] >= cfg.min_days) & (opt["days"] <= cfg.max_days)]
    r = RATE_PROXY.get(date.year, 0.06)
    quotes, fwd = [], []
    for exp, g in opt.groupby("expiry"):
        days = int(g["days"].iloc[0])
        tau = days / 365.0
        calls = g[g["opt_type"] == "CE"][["strike", "close", "contracts"]]
        puts = g[g["opt_type"] == "PE"][["strike", "close", "contracts"]]
        F, D, npair, method = forward_discount(calls, puts, spot, tau, r, cfg.parity_band,
                                                cfg.parity_regression)
        if not np.isfinite(F) or abs(F / spot - 1) > 0.1:
            continue
        fwd.append(dict(date=date, expiry=exp, days=days, tau=tau, F=F, D=D, n_pairs=npair,
                        method=method))
        otm = pd.concat([puts[puts["strike"] < F].assign(opt_type="PE"),
                         calls[calls["strike"] >= F].assign(opt_type="CE")])
        otm = otm[otm["close"] >= cfg.min_price]
        if otm.empty:
            continue
        kappa = otm["strike"].values / F
        p = otm["close"].values / (D * F)
        v = implied_total_std(p, kappa)
        q = otm.assign(date=date, expiry=exp, days=days, tau=tau, F=F, D=D, kappa=kappa,
                       k=np.log(kappa), iv=v / np.sqrt(tau), w=v ** 2)
        q = q[np.isfinite(q["iv"]) & (q["iv"] > 0.02) & (q["iv"] < 3.0)]
        q = q[np.abs(q["k"] / np.sqrt(tau)) <= cfg.max_abs_x]
        quotes.append(q)
    q = pd.concat(quotes, ignore_index=True) if quotes else pd.DataFrame()
    return q, pd.DataFrame(fwd)


# ---------------------------------------------------------------- SVI

def svi_w(p, k):
    a, b, rho, m, s = p
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s ** 2))


def durrleman_g(p, k):
    a, b, rho, m, s = p
    d = k - m
    r = np.sqrt(d ** 2 + s ** 2)
    w = a + b * (rho * d + r)
    w1 = b * (rho + d / r)
    w2 = b * s ** 2 / r ** 3
    return (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2


def fit_svi(k, w, tau, weight=None, penalty=10.0):
    """Raw-SVI fit in IV units with a soft butterfly (Durrleman) penalty on a dense k-range."""
    if weight is None:
        weight = np.ones_like(k)
    weight = weight / weight.mean()
    iv = np.sqrt(w / tau)
    lo, hi = k.min(), k.max()
    span = max(hi - lo, 1e-3)
    kd = np.linspace(lo - 0.5 * span, hi + 0.5 * span, 60)

    def res(p):
        wm = svi_w(p, k)
        r1 = weight * (np.sqrt(np.maximum(wm, 1e-12) / tau) - iv)
        g = durrleman_g(p, kd)
        wmin = p[0] + p[1] * p[4] * np.sqrt(1 - p[2] ** 2)
        return np.concatenate([r1, penalty * np.minimum(g, 0) * 0.01,
                               [penalty * min(wmin, 0) / max(w.mean(), 1e-8)]])

    wmin_obs = w.min()
    bounds = ([-w.max(), 1e-6, -0.999, lo - span, 1e-4], [w.max(), 10.0, 0.999, hi + span, 5 * span])
    best = None
    for rho0 in (-0.6, -0.2):
        for m0 in (0.0, k[np.argmin(w)]):
            s0 = 0.3 * span
            b0 = max((w.max() - wmin_obs) / span, 1e-4)
            x0 = np.clip([0.5 * wmin_obs, b0, rho0, m0, s0], np.array(bounds[0]) + 1e-9,
                         np.array(bounds[1]) - 1e-9)
            try:
                sol = least_squares(res, x0, bounds=bounds, method="trf", max_nfev=400)
            except ValueError:
                continue
            if best is None or sol.cost < best.cost:
                best = sol
    p = best.x
    rmse = np.sqrt(np.mean((np.sqrt(np.maximum(svi_w(p, k), 1e-12) / tau) - iv) ** 2))
    return p, rmse


# ---------------------------------------------------------------- gridding

def grid_day(slices: pd.DataFrame, cfg: SurfaceConfig):
    """Interpolate SVI slices of one day onto the (tenor, x) grid in total variance.

    Returns IV array (n_tenor, n_x) and a same-shape array flagging nodes whose log-moneyness lies
    outside the quoted range of both bracketing slices (i.e. pure SVI extrapolation).
    """
    sl = slices.sort_values("days")
    days = sl["days"].values
    P = sl[["a", "b", "rho", "m", "s"]].values
    nT, nX = len(cfg.tenor_days), len(cfg.x_grid)
    iv = np.full((nT, nX), np.nan)
    extrap = np.zeros((nT, nX), bool)
    for i, td in enumerate(cfg.tenor_days):
        tau = td / 365.0
        k = cfg.x_grid * np.sqrt(tau)
        j = np.searchsorted(days, td)
        if j == 0:                                    # before first slice: flat-IV extrapolation
            if days[0] > 2 * td:
                continue
            ws = svi_w(P[0], k) * td / days[0]
            ex = (k < sl["kmin"].iloc[0]) | (k > sl["kmax"].iloc[0])
        elif j == len(days):                          # beyond last slice: allow 25% extension
            if td > 1.25 * days[-1]:
                continue
            ws = svi_w(P[-1], k) * td / days[-1]
            ex = (k < sl["kmin"].iloc[-1]) | (k > sl["kmax"].iloc[-1])
        else:
            t0, t1 = days[j - 1], days[j]
            if days[j] == td:
                ws = svi_w(P[j], k)
            else:
                a = (td - t0) / (t1 - t0)
                ws = (1 - a) * svi_w(P[j - 1], k) + a * svi_w(P[j], k)
            ex = ((k < sl["kmin"].iloc[j - 1]) | (k > sl["kmax"].iloc[j - 1])) & \
                 ((k < sl["kmin"].iloc[j]) | (k > sl["kmax"].iloc[j]))
        if np.all(ws > 0):
            iv[i] = np.sqrt(ws / tau)
            extrap[i] = ex
    return iv, extrap


def build(raw: pd.DataFrame, spot: pd.Series, cfg: SurfaceConfig = None, log_every=100):
    """Run the whole pipeline over a raw bhavcopy frame for one symbol."""
    cfg = cfg or SurfaceConfig()
    all_q, all_f, all_s, surf, ext, dates = [], [], [], [], [], []
    for n, (date, day) in enumerate(raw.groupby("date")):
        S = spot.get(date, np.nan)
        if not np.isfinite(S):
            fut = day[day["instrument"] == "FUT"].sort_values("expiry")
            if fut.empty:
                continue
            S = float(fut["close"].iloc[0])     # near future, carry is < 0.5% within a month
        q, f = clean_day(day, S, cfg)
        if q.empty:
            continue
        rows = []
        for exp, g in q.groupby("expiry"):
            if len(g) < cfg.min_quotes or (g["k"] < 0).sum() < 2 or (g["k"] >= 0).sum() < 1:
                continue
            wt = np.log1p(g["contracts"].values.astype(float))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                p, rmse = fit_svi(g["k"].values, g["w"].values, g["tau"].iloc[0], wt)
            rows.append(dict(date=date, expiry=exp, days=int(g["days"].iloc[0]), tau=g["tau"].iloc[0],
                             a=p[0], b=p[1], rho=p[2], m=p[3], s=p[4], rmse=rmse, n=len(g),
                             kmin=g["k"].min(), kmax=g["k"].max(), F=g["F"].iloc[0], D=g["D"].iloc[0]))
        if not rows:
            continue
        sl = pd.DataFrame(rows)
        iv, ex = grid_day(sl, cfg)
        all_q.append(q), all_f.append(f), all_s.append(sl)
        surf.append(iv), ext.append(ex), dates.append(date)
        if log_every and n % log_every == 0:
            print(date.date(), "slices", len(sl), "grid nan", int(np.isnan(iv).sum()), flush=True)
    return dict(quotes=pd.concat(all_q, ignore_index=True), forwards=pd.concat(all_f, ignore_index=True),
                slices=pd.concat(all_s, ignore_index=True), iv=np.array(surf), extrap=np.array(ext),
                dates=np.array(dates, dtype="datetime64[ns]"), tenor_days=cfg.tenor_days, x_grid=cfg.x_grid)
