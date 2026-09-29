"""Kaggle GPU job: does exact arbitrage-freeness change risk numbers? (survey direction D6)

One-day-ahead joint scenarios (NIFTY log-return, next-day IV surface) from
  theta-CFM   conditional flow matching on (return, u_{t+1} - u_t) of calibrated MRS-J parameters,
              conditioned on (u_t, features_t); every scenario is arbitrage-free by construction
  grid-CFM    conditional flow matching on (return, surface_{t+1} - surface_t) on the 54-node grid,
              conditioned on (surface_t, features_t); invalid scenarios handled three ways:
              keep / discard / repair (calendar cummax of total variance)
  FHS         filtered historical simulation of (return, surface change), vol-rescaled (baseline)
are used to compute 1-day VaR / ES of four option books over the out-of-sample period, then
backtested (Kupiec POF, Christoffersen independence, quantile loss).

Conditional density models over continuous, unique conditions memorise one output per condition
and collapse to near-deterministic scenarios. Both generators are therefore trained with Gaussian
noise on the (standardised) condition; its scale is selected by sample CRPS on a validation window
(last 20% of the training period), never on the test period.

Modes:  --select         choose the condition-noise scale, write risk_sigma.json
        --part i --nparts n --device cuda:k   backtest every n-th test day, write risk_part_i.npz
        --merge          combine parts, write risk_results.json
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import chi2


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


ap = argparse.ArgumentParser()
ap.add_argument("--n_scen", type=int, default=1000)
ap.add_argument("--cfm_steps", type=int, default=6000)
ap.add_argument("--noise_grid", default="0,0.25,0.5,1.0")
ap.add_argument("--gamma", default="0.001")
ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--select", action="store_true")
ap.add_argument("--merge", action="store_true")
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
ap.add_argument("--device", default=None)
ap.add_argument("--day_batch", type=int, default=8)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
if a.quick:
    a.n_scen, a.cfm_steps = 200, 400

code_root = os.path.dirname(os.path.dirname(find("/kaggle/input/**/niftyvol/models.py")))
sys.path.insert(0, code_root)
from niftyvol.models import MRSJ, surface_iv, RDT                  # noqa: E402
from niftyvol.generative import CFM, Standardiser                  # noqa: E402
from niftyvol.black import black_otm                               # noqa: E402
from niftyvol import arbitrage                                     # noqa: E402

dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
SPLIT = np.datetime64("2024-07-01")
ALPHAS = (0.99, 0.975)
METHODS = ("theta_CFM", "theta_CFM_resid", "grid_CFM_keep", "grid_CFM_discard", "grid_CFM_repair", "FHS")
t_start = time.time()


def log(*x):
    print(f"[{time.time()-t_start:7.0f}s]", *x, flush=True)


# ------------------------------------------------------------------ data
cal = np.load(find(f"/kaggle/input/**/calib_MRSJ_g{float(a.gamma):g}.npz"), allow_pickle=True)
dates, U_all, iv_fit, iv_mkt = cal["dates"], cal["U"], cal["iv_fit"], cal["iv_mkt"]
tenor_days, x_grid = cal["tenor_days"], cal["x_grid"]
feat = pd.read_parquet(find("/kaggle/input/**/features_NIFTY.parquet")).set_index("date")
feat = feat.reindex(pd.to_datetime(dates))
F = feat[["ret", "rv5", "rv22", "vix"]].values.astype(np.float64)
spot = feat["spot"].values
S_, K_ = len(tenor_days), len(x_grid)
miss = ~np.isfinite(iv_mkt)
iv_m = np.where(miss, iv_fit, iv_mkt)            # rare missing nodes filled with the model surface
gap = np.diff(dates.astype("datetime64[D]").astype(np.int64))
ok = (gap <= (400 if a.quick else 5)) & np.all(np.isfinite(F[:-1]), 1) & np.isfinite(F[1:, 0])
t_idx = np.where(ok)[0]
is_test = dates[t_idx] >= SPLIT
tr, te = t_idx[~is_test], t_idx[is_test]
if a.quick:
    te = te[:24]
n_fit = int(0.8 * len(tr))
tr_fit, tr_val = tr[:n_fit], tr[n_fit:]
log(f"days {len(dates)}, filled nodes {miss.mean():.3%}; train pairs {len(tr)} (fit {len(tr_fit)}, "
    f"val {len(tr_val)}), test pairs {len(te)}")

tenors = torch.as_tensor(tenor_days / 365.0, dtype=RDT)
kgrid = (torch.as_tensor(x_grid, dtype=RDT)[None] * torch.sqrt(tenors)[:, None]).to(dev)
model = MRSJ(tenors)
RET_SCALE = 0.01
Y_all = iv_m.reshape(len(dates), -1)

# ------------------------------------------------------------------ option books (fixed at t)
# each leg: (tenor index, x node, +1 call / -1 put, quantity)
BOOKS = {
    "short_1M_straddle": [(2, 5, +1, -1), (2, 5, -1, -1)],
    "risk_reversal_1W": [(0, 1, -1, +1), (0, 8, +1, -1)],
    "calendar_3M_1M": [(4, 5, +1, 1), (4, 5, -1, 1), (2, 5, +1, -1), (2, 5, -1, -1)],
    "tail_put_seller": [(i, 1, -1, -1) for i in range(S_)],
}


def interp_iv(iv, tau_q, k_q):
    """IV at (tau_q, k_q) from grid surfaces iv (n or 1, S, K), k_q scalar or (n,): linear in x
    within a slice, linear in total variance along tenor at fixed x = k/sqrt(tau), flat beyond."""
    tau_g = tenor_days / 365.0
    k_q = np.atleast_1d(np.asarray(k_q, float))
    n = max(iv.shape[0], k_q.shape[0])
    iv = np.broadcast_to(iv, (n,) + iv.shape[1:])
    k_q = np.broadcast_to(k_q, (n,))
    x_q = np.clip(k_q / np.sqrt(tau_q), x_grid[0], x_grid[-1])
    j = np.clip(np.searchsorted(x_grid, x_q) - 1, 0, K_ - 2)
    wx = (x_q - x_grid[j]) / (x_grid[j + 1] - x_grid[j])
    rows = np.arange(n)
    slice_iv = iv[rows, :, j] * (1 - wx)[:, None] + iv[rows, :, j + 1] * wx[:, None]
    w = slice_iv ** 2 * tau_g
    if tau_q <= tau_g[0]:
        wq = w[:, 0] * tau_q / tau_g[0]
    else:
        i = min(int(np.searchsorted(tau_g, tau_q)) - 1, S_ - 2)
        wt = min((tau_q - tau_g[i]) / (tau_g[i + 1] - tau_g[i]), 1.0)
        wq = w[:, i] * (1 - wt) + w[:, i + 1] * wt
    return np.sqrt(np.maximum(wq, 1e-10) / tau_q)


def book_value(book, iv_next, spot_next, strikes, tau_next, fwd_ratio):
    """Book value in index points using tomorrow's surfaces iv_next (n or 1, S, K)."""
    val = 0.0
    for (ti, xi, typ, q), K, tq in zip(book, strikes, tau_next):
        F1 = spot_next * fwd_ratio[ti]
        sig = interp_iv(iv_next, tq, np.log(K / F1))
        v = sig * np.sqrt(tq)
        kap = np.broadcast_to(K / F1, v.shape)
        otm = black_otm(kap, v) * F1
        call = np.where(kap >= 1, otm, otm + F1 - K)
        val = val + q * (call if typ > 0 else call - F1 + K)
    return val


def pnl(book, t, iv_scen, ret_scen, base=None):
    """P&L of `book` opened at the close of day t under scenarios for day t+1.

    `base` is the surface the book is marked on at t (default: the market surface). Model-only
    scenarios must be marked against the model surface of day t, otherwise the calibration residual
    enters the P&L as a spurious move."""
    S0 = spot[t]
    tau0 = tenor_days / 365.0
    fwd_ratio = np.exp(0.05 * tau0)                 # carry ~ 5% (estimated from parity, see audit)
    strikes = [S0 * fwd_ratio[ti] * math.exp(x_grid[xi] * math.sqrt(tau0[ti])) for (ti, xi, _, _) in book]
    dt = max(int(gap[t]), 1) / 365.0
    legs = tau0[[l[0] for l in book]]
    v0 = book_value(book, (iv_m[t] if base is None else base)[None], np.array([S0]), strikes, legs, fwd_ratio)[0]
    v1 = book_value(book, iv_scen, S0 * np.exp(ret_scen), strikes, np.maximum(legs - dt, 1.0 / 365), fwd_ratio)
    return v1 - v0


# ------------------------------------------------------------------ conditional generators
Uz = Standardiser(torch.as_tensor(U_all[tr], dtype=torch.float32))
Fz = Standardiser(torch.as_tensor(F[tr], dtype=torch.float32))
Yz = Standardiser(torch.as_tensor(Y_all[tr], dtype=torch.float32))
dUz = Standardiser(torch.as_tensor(U_all[tr + 1] - U_all[tr], dtype=torch.float32))
dYz = Standardiser(torch.as_tensor(Y_all[tr + 1] - Y_all[tr], dtype=torch.float32))


def cond(kind, idx):
    f = Fz.fwd(torch.as_tensor(F[idx], dtype=torch.float32))
    s = Uz.fwd(torch.as_tensor(U_all[idx], dtype=torch.float32)) if kind == "theta" else \
        Yz.fwd(torch.as_tensor(Y_all[idx], dtype=torch.float32))
    return torch.cat([s, f], 1)


def target(kind, idx):
    r = torch.as_tensor(F[idx + 1, :1] / RET_SCALE, dtype=torch.float32)
    d = dUz.fwd(torch.as_tensor(U_all[idx + 1] - U_all[idx], dtype=torch.float32)) if kind == "theta" else \
        dYz.fwd(torch.as_tensor(Y_all[idx + 1] - Y_all[idx], dtype=torch.float32))
    return torch.cat([r, d], 1)


def train_ccfm(c, x, steps, noise, seed=0):
    torch.manual_seed(seed)
    m = CFM(x.shape[1], hidden=256, depth=3, cond_dim=c.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
    c, x = c.to(dev), x.to(dev)
    ema = [p.detach().clone() for p in m.parameters()]
    for it in range(steps):
        i = torch.randint(0, x.shape[0], (256,), device=dev)
        ci = c[i] + noise * torch.randn_like(c[i])
        loss = m.loss(x[i], ci)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for e, p in zip(ema, m.parameters()):
                e.mul_(0.999).add_(p.detach(), alpha=0.001)
    with torch.no_grad():
        for e, p in zip(ema, m.parameters()):
            p.copy_(e)
    return m.eval()


def crps(samples, y):
    """Sample CRPS per dimension, averaged: samples (n_obs, n_s, d), y (n_obs, d)."""
    n = samples.shape[1] // 2
    t1 = (samples - y[:, None]).abs().mean(1)
    t2 = (samples[:, :n] - samples[:, n:2 * n]).abs().mean(1)
    return (t1 - 0.5 * t2).mean().item()


def select_noise():
    res = {}
    for kind in ("theta", "grid"):
        cf, xf = cond(kind, tr_fit), target(kind, tr_fit)
        cv, xv = cond(kind, tr_val).to(dev), target(kind, tr_val).to(dev)
        scores = {}
        for s in [float(v) for v in a.noise_grid.split(",")]:
            m = train_ccfm(cf, xf, a.cfm_steps, s)
            ns = 200
            with torch.no_grad():
                xs = m.sample(len(tr_val) * ns, c=cv.repeat_interleave(ns, 0), steps=32, device=dev)
            xs = xs.view(len(tr_val), ns, -1)
            q = torch.quantile(xs[:, :, 0], torch.tensor([0.01, 0.99], device=dev), dim=1)
            cover = ((xv[:, 0] >= q[0]) & (xv[:, 0] <= q[1])).float().mean().item()
            spread = xs.std(1).mean().item()
            scores[s] = dict(crps=crps(xs, xv), crps_return=crps(xs[:, :, :1], xv[:, :1]),
                             return_98_band_coverage=cover, mean_sample_sd=spread)
            log(kind, "noise", s, scores[s])
        best = min(scores, key=lambda s: scores[s]["crps"])
        res[kind] = dict(best=best, scores={str(k): v for k, v in scores.items()})
    json.dump(res, open(os.path.join(a.out, "risk_sigma.json"), "w"), indent=1)
    return res


def repair(iv):
    """Practitioner repair of invalid scenarios: calendar cummax of total variance at fixed x."""
    tau = tenor_days / 365.0
    w = np.maximum(iv, 1e-3) ** 2 * tau[:, None]
    w = np.maximum.accumulate(w, axis=-2)
    return np.sqrt(w / tau[:, None])


def var_es(d):
    d = d[np.isfinite(d)]
    if d.size < 20:
        return [np.nan] * (2 * len(ALPHAS))
    out = []
    for al in ALPHAS:
        q = np.quantile(d, 1 - al)
        out += [-q, -d[d <= q].mean()]
    return out


def run_part():
    f_sig = os.path.join(a.out, "risk_sigma.json")
    if not os.path.exists(f_sig):                                  # selection shipped with the code
        f_sig = os.path.join(os.path.dirname(os.path.abspath(__file__)), "risk_sigma.json")
    sig = json.load(open(f_sig))
    cfm = {}
    for kind in ("theta", "grid"):
        cfm[kind] = train_ccfm(cond(kind, tr), target(kind, tr), a.cfm_steps, sig[kind]["best"])
        log(f"trained {kind}-CFM with condition noise {sig[kind]['best']}")
    days = te[a.part::a.nparts]
    nB, nM = len(BOOKS), len(METHODS)
    VE = np.full((len(days), nB, nM, 2 * len(ALPHAS)), np.nan)
    REAL = np.full((len(days), nB), np.nan)
    VALID = np.full((len(days), 3), np.nan)
    rng = np.random.default_rng(1000 + a.part)
    ns = a.n_scen
    for b0 in range(0, len(days), a.day_batch):
        batch = days[b0:b0 + a.day_batch]
        with torch.no_grad():
            xs_t = cfm["theta"].sample(len(batch) * ns, c=cond("theta", batch).to(dev).repeat_interleave(ns, 0),
                                       steps=32, device=dev).cpu()
            xs_g = cfm["grid"].sample(len(batch) * ns, c=cond("grid", batch).to(dev).repeat_interleave(ns, 0),
                                      steps=32, device=dev).cpu()
            U1 = torch.as_tensor(U_all[batch], dtype=torch.float64).repeat_interleave(ns, 0) + \
                dUz.inv(xs_t[:, 1:]).double()
            iv_th_all = np.concatenate([surface_iv(model, U1[c0:c0 + 500].to(dev), kgrid, N=None, Nmax=512).cpu().numpy()
                                        for c0 in range(0, U1.shape[0], 500)])
        for jb, t in enumerate(batch):
            n = b0 + jb
            sl = slice(jb * ns, (jb + 1) * ns)
            ret_th = xs_t[sl, 0].numpy().astype(np.float64) * RET_SCALE
            iv_th = iv_th_all[sl]
            ret_gr = xs_g[sl, 0].numpy().astype(np.float64) * RET_SCALE
            iv_gr = (Y_all[t][None] + dYz.inv(xs_g[sl, 1:]).numpy()).reshape(-1, S_, K_).astype(np.float64)
            iv_gr = np.where(iv_gr > 1e-3, iv_gr, np.nan)
            chk = arbitrage.check(iv_gr, tenor_days, x_grid)["all"]
            iv_rs = iv_m[t][None] + (iv_th - iv_fit[t][None])          # sticky calibration residual
            VALID[n] = [arbitrage.check(iv_th, tenor_days, x_grid)["all"].mean(), chk.mean(),
                        arbitrage.check(iv_rs, tenor_days, x_grid)["all"].mean()]
            past = t_idx[t_idx < t][-500:]
            scale = np.sqrt(np.maximum(F[t, 2], 1e-4) / np.maximum(F[past, 2], 1e-4))
            pick = rng.choice(len(past), ns)
            ret_f = F[past + 1, 0][pick] * scale[pick]
            iv_f = iv_m[t][None] + (iv_m[past + 1] - iv_m[past])[pick] * scale[pick][:, None, None]
            keep = np.nan_to_num(iv_gr, nan=1e-3)
            for ib, book in enumerate(BOOKS.values()):
                REAL[n, ib] = pnl(book, t, iv_m[t + 1][None], np.array([F[t + 1, 0]]))[0]
                dists = [pnl(book, t, iv_th, ret_th, base=iv_fit[t]), pnl(book, t, iv_rs, ret_th),
                         pnl(book, t, keep, ret_gr),
                         pnl(book, t, iv_gr[chk], ret_gr[chk]) if chk.any() else np.array([np.nan]),
                         pnl(book, t, repair(keep), ret_gr), pnl(book, t, iv_f, ret_f)]
                for im, d in enumerate(dists):
                    VE[n, ib, im] = var_es(d)
        log(f"part {a.part}: {min(b0 + a.day_batch, len(days))}/{len(days)} days; "
            f"valid theta {np.nanmean(VALID[:b0 + len(batch), 0]):.4f} grid {np.nanmean(VALID[:b0 + len(batch), 1]):.4f}")
    np.savez_compressed(os.path.join(a.out, f"risk_part_{a.part}.npz"), days=days, VE=VE, REAL=REAL, VALID=VALID)


def kupiec(x, p):
    n, k = len(x), int(np.sum(x))
    if k in (0, n):
        lr = -2 * (n * math.log(1 - p) if k == 0 else n * math.log(p))
    else:
        ph = k / n
        lr = -2 * ((n - k) * math.log(1 - p) + k * math.log(p) - (n - k) * math.log(1 - ph) - k * math.log(ph))
    return float(lr), float(1 - chi2.cdf(lr, 1))


def christoffersen(x):
    x = np.asarray(x, int)
    n00 = np.sum((x[:-1] == 0) & (x[1:] == 0)); n01 = np.sum((x[:-1] == 0) & (x[1:] == 1))
    n10 = np.sum((x[:-1] == 1) & (x[1:] == 0)); n11 = np.sum((x[:-1] == 1) & (x[1:] == 1))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(len(x) - 1, 1)

    def ll(pp, a_, b_):
        return (a_ * math.log(1 - pp) if a_ and pp < 1 else 0) + (b_ * math.log(pp) if b_ and pp > 0 else 0)
    lr = max(-2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11)), 0.0)
    return float(lr), float(1 - chi2.cdf(lr, 1))


def merge():
    parts = [np.load(f) for f in sorted(glob.glob(os.path.join(a.out, "risk_part_*.npz")))]
    days = np.concatenate([p["days"] for p in parts])
    o = np.argsort(days)
    VE = np.concatenate([p["VE"] for p in parts])[o]
    REAL = np.concatenate([p["REAL"] for p in parts])[o]
    VALID = np.concatenate([p["VALID"] for p in parts])[o]
    f_sig = os.path.join(a.out, "risk_sigma.json")
    if not os.path.exists(f_sig):
        f_sig = os.path.join(os.path.dirname(os.path.abspath(__file__)), "risk_sigma.json")
    sig = json.load(open(f_sig))
    out = {"n_test_days": int(len(days)), "valid_rate_theta": float(np.nanmean(VALID[:, 0])),
           "valid_rate_grid": float(np.nanmean(VALID[:, 1])),
           "valid_rate_theta_resid": float(np.nanmean(VALID[:, 2])), "noise_selection": sig, "books": {}}
    for ib, b in enumerate(BOOKS):
        y = REAL[:, ib]
        out["books"][b] = {}
        for im, m in enumerate(METHODS):
            r = {}
            for ia, al in enumerate(ALPHAS):
                var, es = VE[:, ib, im, 2 * ia], VE[:, ib, im, 2 * ia + 1]
                okm = np.isfinite(var) & np.isfinite(y)
                hit = (-y[okm] > var[okm]).astype(int)
                q = -var[okm]
                tq = 1 - al
                r[f"{al}"] = dict(exceed_rate=float(hit.mean()), expected=tq, n=int(okm.sum()),
                                  kupiec_LR_p=kupiec(hit, tq), christoffersen_LR_p=christoffersen(hit),
                                  quantile_loss=float(np.mean((tq - (y[okm] < q)) * (y[okm] - q))),
                                  mean_VaR=float(np.mean(var[okm])), mean_ES=float(np.mean(es[okm])),
                                  ES_ratio_on_exceed=float(np.mean(-y[okm][hit == 1] / es[okm][hit == 1])) if hit.any() else None)
            out["books"][b][m] = r
        log(b, {m: (round(v["0.99"]["exceed_rate"], 4), round(v["0.99"]["quantile_loss"], 3))
                for m, v in out["books"][b].items()})
    json.dump(out, open(os.path.join(a.out, "risk_results.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(a.out, "risk_all.npz"), days=days[o], VE=VE, REAL=REAL, VALID=VALID)


if a.select:
    select_noise()
elif a.merge:
    merge()
else:
    run_part()
log("done")
