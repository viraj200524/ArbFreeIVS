"""Build a daily SPY surface panel on the lattice from raw end-of-day option quotes.

Usage: python prepare_spy.py <path-to-spy_2020_2022.csv> <output.npz>

Steps for each quote date and listed expiry:
  1. Put-call parity regression near the money gives the discount factor and forward.
  2. Out-of-the-money mid prices become forward-normalised time values and implied
     total variances; quotes with no bid or very wide spreads are dropped.
  3. A raw SVI slice is fitted to the total variances (Gatheral and Jacquier 2014).
For each target tenor, total variance is interpolated linearly in maturity at fixed
forward moneyness between the bracketing expiries. The lattice surface is then moved
onto the tightened polytope by the L1 projection in lattice.margin_projection, and
theta is obtained in closed form.

The options are American; the European treatment of near-the-money out-of-the-money
quotes is an approximation, stated in the paper.
"""
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import lattice as L

TENORS = np.array([30, 60, 91, 182, 273, 365]) / 365.0
X = L.sinh_lattice(xmin=0.3, xmax=2.6, n=61, density=0.12)
MIN_DTE, MAX_DTE = 7, 500


def load(path):
    cols = {"[QUOTE_DATE]": "date", "[EXPIRE_DATE]": "exp", "[DTE]": "dte", "[UNDERLYING_LAST]": "spot",
            "[C_BID]": "cb", "[C_ASK]": "ca", "[P_BID]": "pb", "[P_ASK]": "pa", "[STRIKE]": "k"}
    df = pd.read_csv(path, skipinitialspace=True, encoding="utf-8-sig",
                     usecols=lambda c: c.strip() in cols)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=cols)
    for c in ("dte", "spot", "cb", "ca", "pb", "pa", "k"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["dte", "spot", "k"])
    return df[(df.dte >= MIN_DTE) & (df.dte <= MAX_DTE)]


def parity_forward(e, spot):
    near = e[(np.abs(e.k / spot - 1) < 0.08) & (e.ca > 0) & (e.pa > 0) & (e.cb > 0) & (e.pb > 0)]
    if len(near) < 5:
        return None
    y = 0.5 * (near.cb + near.ca) - 0.5 * (near.pb + near.pa)
    slope, intercept = np.polyfit(near.k.values, y.values, 1)
    disc = -slope
    if not 0.80 < disc <= 1.03:
        return None
    return disc, intercept / disc


def svi(p, k):
    a, b, rho, m, sig = p
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sig ** 2))


def fit_slice(e, spot, T):
    pf = parity_forward(e, spot)
    if pf is None:
        return None
    disc, fwd = pf
    x = e.k.values / fwd
    otm_call = x >= 1
    bid = np.where(otm_call, e.cb.values, e.pb.values)
    ask = np.where(otm_call, e.ca.values, e.pa.values)
    mid = 0.5 * (bid + ask)
    keep = (bid > 0) & (ask > bid) & ((ask - bid) / np.maximum(mid, 1e-9) < 0.8) & (np.abs(np.log(x)) < 1.2)
    if keep.sum() < 8:
        return None
    xk, tv = x[keep], mid[keep] / (disc * fwd)
    half = 0.5 * (ask - bid)[keep] / (disc * fwd)
    w = L.implied_total_variance(tv, xk)
    ok = np.isfinite(w) & (w > 1e-6)
    if ok.sum() < 8:
        return None
    xk, w, half = xk[ok], w[ok], half[ok]
    k = np.log(xk)
    atm = float(np.interp(0.0, k, w)) if k.min() < 0 < k.max() else float(np.median(w))
    p0 = [atm * 0.5, 0.1 * np.sqrt(T) + 0.01, -0.5, 0.0, 0.1]
    lb = [-1.0, 1e-4, -0.999, -1.0, 1e-3]
    ub = [2.0, 3.0, 0.999, 1.0, 2.0]
    res = least_squares(lambda p: (svi(p, k) - w) / np.maximum(w, 1e-3), p0, bounds=(lb, ub),
                        loss="soft_l1", f_scale=0.05, max_nfev=300)
    rel = np.abs(svi(res.x, k) - w) / w
    return {"T": T, "p": res.x, "fit": float(np.median(rel)), "kmin": float(k.min()), "kmax": float(k.max()),
            "half_k": k, "half": half}


def process_day(item):
    date, day = item
    spot = float(day.spot.iloc[0])
    slices = []
    for exp, e in day.groupby("exp"):
        T = float(e.dte.iloc[0]) / 365.0
        if not (TENORS[0] * 0.2 < T < TENORS[-1] * 1.6):
            continue
        s = fit_slice(e, spot, T)
        if s is not None:
            slices.append(s)
    slices.sort(key=lambda s: s["T"])
    if len(slices) < 4:
        return None
    Ts = np.array([s["T"] for s in slices])
    if Ts[0] > TENORS[0] or Ts[-1] < TENORS[-1]:
        return None
    kl = np.log(X[1:-1])
    w_grid = np.array([svi(s["p"], kl) for s in slices])
    w_grid = np.maximum(w_grid, 1e-8)
    w_t = np.array([[np.interp(tn, Ts, w_grid[:, i]) for i in range(len(kl))] for tn in TENORS])
    u = np.zeros((len(TENORS), len(X)))
    u[:, 1:-1] = L.black_time_value(X[1:-1], w_t)
    try:
        proj, moved = L.margin_projection(u, X)
    except RuntimeError:
        return None
    theta = L.encode_time_value(proj, X)
    if not np.isfinite(theta).all():
        return None
    # node-level half spreads, for the spread-scaled gap
    half = np.full((len(TENORS), len(X)), np.nan)
    band = np.zeros((len(TENORS), len(X)), dtype=bool)
    for j, tn in enumerate(TENORS):
        s = slices[int(np.argmin(np.abs(Ts - tn)))]
        lx = np.log(X)
        inside = (lx >= s["kmin"]) & (lx <= s["kmax"])
        band[j] = inside
        half[j, inside] = np.interp(lx[inside], s["half_k"], s["half"])
    return {"date": date, "u_raw": u, "u": proj[1:], "theta": theta, "moved": moved,
            "half": half, "band": band, "fit": float(np.median([s["fit"] for s in slices])),
            "n_exp": len(slices), "spot": spot}


def main(src, dst):
    df = load(src)
    print("rows after maturity filter:", len(df), "dates:", df.date.nunique(), flush=True)
    items = list(df.groupby("date"))
    del df
    with Pool(12) as pool:
        out = pool.map(process_day, items, chunksize=8)
    n_all = len(out)
    out = [o for o in out if o is not None]
    out.sort(key=lambda o: o["date"])
    print("usable dates:", len(out), "of", n_all)
    np.savez_compressed(
        dst, x=X, tenors=TENORS, dates=np.array([o["date"] for o in out]),
        u_raw=np.array([o["u_raw"] for o in out]), u=np.array([o["u"] for o in out]),
        theta=np.array([o["theta"] for o in out]), moved=np.array([o["moved"] for o in out]),
        half=np.array([o["half"] for o in out]), band=np.array([o["band"] for o in out]),
        fit=np.array([o["fit"] for o in out]), n_exp=np.array([o["n_exp"] for o in out]),
        spot=np.array([o["spot"] for o in out]), n_dates_raw=n_all)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
