"""Phase 3 (WS5): one-day-ahead risk of NIFTY option books with the exact latent generator, plus formal tests.

New methods, merged with the Phase 1 methods on the same 554 out-of-sample days (results/risk/risk_all.npz):
  exact_LFM        conditional flow matching on (return, z_{t+1} - z_t), where z is the latent of the frozen
                   exact VAE (eSSVI x 2 decoder, results/generation_v2/ExactLFM_ESSVIx2_z6_complete_fm512.pt),
                   conditioned on (z_t, ret, rv5, rv22, VIX). Every scenario decodes to an exactly
                   arbitrage-free surface; the book is marked against the decoded surface of day t.
  essvi_theta_CFM  the same generator on the calibrated eSSVI x 2 parameter path (the analogue of Phase 1's
                   MRS-J theta_CFM); every scenario is again exactly arbitrage-free.
  *_resid          same scenarios with the day-t calibration residual kept (sticky residual).
  exact_pooled     equal-weight pool of exact_LFM and essvi_theta_CFM scenarios (500 + 500; forecast
                   combination, added after run 2 showed the two fail in opposite directions; still exact).
Generator, books, P&L and VaR / ES definitions are those of scripts/run_risk.py. Condition noise is selected on
the validation window (last 20% of the training period) by CRPS of the decoded next-day surface (vol pts) plus
the next-day return (%), not by CRPS in arbitrary latent units as in Phase 1: a first run with the latent
criterion picked the largest noise and over-dispersed the calendar-spread book (results/risk_v2/run1_latent_crps/).
The VAE latent path is also a weaker risk state than the calibrated path: decoding the realised daily latent
moves gives a 3M-1M calendar P&L with s.d. 33 vs 20 in the market (corr 0.29); the calibrated eSSVI x 2 path
gives s.d. 24 (corr 0.54), MRS-J 22 (corr 0.24). Run 2 (results/risk_v2/run2_grid_to_1/) selected the edge
of the 0-1 noise grid for both states, so the grid now extends to 3.

Merge adds, per book and level: Kupiec and Christoffersen tests, quantile loss, the joint VaR / ES FZ0 loss
(Fissler-Ziegel; Patton, Ziegel & Chen 2019), Diebold-Mariano tests of FZ0 against every other method
(Newey-West variance) and the Model Confidence Set (Hansen, Lunde & Nason 2011, T_max, block bootstrap).

Modes:  --select                         choose condition noise -> results/risk_v2/risk_sigma.json
        --part i --nparts n [--wait]     scenarios + VaR / ES for every n-th test day -> risk_part_i.npz
        --merge                          tests over all methods -> risk_results.json (CPU)
"""
import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol import arbitrage  # noqa: E402
from niftyvol.black import black_otm  # noqa: E402
from niftyvol.essvi import ESSVI  # noqa: E402
from niftyvol.exact_lfm import ExactVAE  # noqa: E402
from niftyvol.generative import CFM, CausalHistoryEncoder, Standardiser  # noqa: E402
from niftyvol.mixture import Mixture  # noqa: E402
from niftyvol.models import RDT  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n_scen", type=int, default=1000)
ap.add_argument("--cfm_steps", type=int, default=6000)
ap.add_argument("--noise_grid", default="0,0.1,0.25,0.5,1.0,1.5,2.0,3.0")
ap.add_argument("--vae", default="results/generation_v2/ExactLFM_ESSVIx2_z6_complete_fm512.pt")
ap.add_argument("--checkpoint", default=None, help="Path to trained history-conditioned CFM checkpoint")
ap.add_argument("--cond_history", action="store_true", help="enable 21-day causal temporal history conditioning")
ap.add_argument("--calib", default="results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz")
ap.add_argument("--mix", type=int, default=2)
ap.add_argument("--select", action="store_true")
ap.add_argument("--merge", action="store_true")
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--nparts", type=int, default=1)
ap.add_argument("--wait", action="store_true", help="wait for risk_sigma.json written by a parallel --select")
ap.add_argument("--day_batch", type=int, default=8)
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
if a.quick:
    a.n_scen, a.cfm_steps = 200, 400
OUT = ROOT / "results" / "risk_v2"
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT = np.datetime64("2024-07-01")
ALPHAS = (0.99, 0.975)
NEW = ("exact_LFM", "exact_LFM_resid", "essvi_theta_CFM", "essvi_theta_CFM_resid", "exact_pooled")
t_start = time.time()


def log(*x):
    print(f"[{time.time()-t_start:7.0f}s]", *x, flush=True)


# ------------------------------------------------------------------ data (as scripts/run_risk.py)
cal = np.load(ROOT / a.calib, allow_pickle=True)
dates, iv_fit, iv_mkt = cal["dates"], cal["iv_fit"], cal["iv_mkt"]
tenor_days, x_grid = cal["tenor_days"], cal["x_grid"]
feat = pd.read_parquet(ROOT / "data/processed/features_NIFTY.parquet").set_index("date").reindex(pd.to_datetime(dates))
F = feat[["ret", "rv5", "rv22", "vix"]].bfill().values.astype(np.float64)
spot = feat["spot"].values
S_, K_ = len(tenor_days), len(x_grid)
miss = ~np.isfinite(iv_mkt)
iv_m = np.where(miss, iv_fit, iv_mkt)
gap = np.diff(dates.astype("datetime64[D]").astype(np.int64))
ok = (gap <= (400 if a.quick else 5)) & np.all(np.isfinite(F[:-1]), 1) & np.isfinite(F[1:, 0])
t_idx = np.where(ok)[0]
is_test = dates[t_idx] >= SPLIT
tr, te = t_idx[~is_test], t_idx[is_test]
tr = tr[tr >= 20]
if a.quick:
    te = te[:24]
n_fit = int(0.8 * len(tr))
tr_fit, tr_val = tr[:n_fit], tr[n_fit:]
RET_SCALE = 0.01
tau = tenor_days / 365.0

BOOKS = {
    "short_1M_straddle": [(2, 5, +1, -1), (2, 5, -1, -1)],
    "risk_reversal_1W": [(0, 1, -1, +1), (0, 8, +1, -1)],
    "calendar_3M_1M": [(4, 5, +1, 1), (4, 5, -1, 1), (2, 5, +1, -1), (2, 5, -1, -1)],
    "tail_put_seller": [(i, 1, -1, -1) for i in range(S_)],
}


def interp_iv(iv, tau_q, k_q):
    """Identical to scripts/run_risk.py: linear in x within a slice, linear in total variance along tenor."""
    k_q = np.atleast_1d(np.asarray(k_q, float))
    n = max(iv.shape[0], k_q.shape[0])
    iv = np.broadcast_to(iv, (n,) + iv.shape[1:])
    k_q = np.broadcast_to(k_q, (n,))
    x_q = np.clip(k_q / np.sqrt(tau_q), x_grid[0], x_grid[-1])
    j = np.clip(np.searchsorted(x_grid, x_q) - 1, 0, K_ - 2)
    wx = (x_q - x_grid[j]) / (x_grid[j + 1] - x_grid[j])
    rows = np.arange(n)
    slice_iv = iv[rows, :, j] * (1 - wx)[:, None] + iv[rows, :, j + 1] * wx[:, None]
    w = slice_iv ** 2 * tau
    if tau_q <= tau[0]:
        wq = w[:, 0] * tau_q / tau[0]
    else:
        i = min(int(np.searchsorted(tau, tau_q)) - 1, S_ - 2)
        wt = min((tau_q - tau[i]) / (tau[i + 1] - tau[i]), 1.0)
        wq = w[:, i] * (1 - wt) + w[:, i + 1] * wt
    return np.sqrt(np.maximum(wq, 1e-10) / tau_q)


def book_value(book, iv_next, spot_next, strikes, tau_next, fwd_ratio):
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
    S0 = spot[t]
    fwd_ratio = np.exp(0.05 * tau)
    strikes = [S0 * fwd_ratio[ti] * math.exp(x_grid[xi] * math.sqrt(tau[ti])) for (ti, xi, _, _) in book]
    dt = max(int(gap[t]), 1) / 365.0
    legs = tau[[l[0] for l in book]]
    v0 = book_value(book, (iv_m[t] if base is None else base)[None], np.array([S0]), strikes, legs, fwd_ratio)[0]
    v1 = book_value(book, iv_scen, S0 * np.exp(ret_scen), strikes, np.maximum(legs - dt, 1.0 / 365), fwd_ratio)
    return v1 - v0


def var_es(d):
    d = d[np.isfinite(d)]
    if d.size < 20:
        return [np.nan] * (2 * len(ALPHAS))
    out = []
    for al in ALPHAS:
        q = np.quantile(d, 1 - al)
        out += [-q, -d[d <= q].mean()]
    return out


# ------------------------------------------------------------------ exact state variables of every day
def load_vae():
    blob = torch.load(ROOT / a.vae, map_location=dev, weights_only=False)
    base = ESSVI(tau)
    decoder = base if a.mix == 1 else Mixture(base, M=a.mix, level_index=base.N)
    k = torch.as_tensor(x_grid[None, :] * np.sqrt(tau)[:, None], dtype=RDT, device=dev)
    sd = blob["vae"]
    vae = ExactVAE(decoder, k, n_nodes=S_ * K_, u_mean=sd["u_mean"], u_std=sd["u_std"],
                   latent=blob["config"]["latent"]).to(dev)
    vae.load_state_dict(sd)
    return vae.eval(), np.asarray(blob["y_stats"]["mu"]), np.asarray(blob["y_stats"]["sd"])


def decode(kind, x):
    """Exact surfaces from latents (kind 'latent', VAE decoder) or eSSVI-mixture parameters (kind 'theta')."""
    out = []
    with torch.no_grad():
        for i in range(0, len(x), 2000):
            if kind == "latent":
                out.append(vae.decode_iv(torch.as_tensor(x[i:i + 2000], dtype=torch.float32, device=dev)).cpu().numpy())
            else:
                u = torch.as_tensor(x[i:i + 2000], dtype=RDT, device=dev)
                out.append(vae.decoder.surface_iv(u, vae.k).cpu().numpy())
    return np.concatenate(out)


if not a.merge:                                                           # the merge needs no model
    vae, ymu, ysd = load_vae()
    with torch.no_grad():
        yn = torch.as_tensor(((iv_m - ymu) / ysd).reshape(len(dates), -1), dtype=torch.float32, device=dev)
        Z = vae.encode(yn)[0].double().cpu().numpy()                      # (days, latent)
    STATE = {"latent": Z, "theta": np.asarray(cal["U"], np.float64)}     # theta: calibrated eSSVI x 2 parameters
    BASE = {k: decode(k, v) for k, v in STATE.items()}                     # exact model surface of every day
    for k in STATE:
        log(f"{k}: dim {STATE[k].shape[1]}, model-surface RMSE vs market (all days) "
            f"{np.sqrt(np.nanmean((BASE[k] - iv_mkt) ** 2)) * 100:.3f} vol pts")
    log(f"days {len(dates)}, train pairs {len(tr)} (fit {len(tr_fit)}, val {len(tr_val)}), test pairs {len(te)}")
    Fz = Standardiser(torch.as_tensor(F[tr], dtype=torch.float32))
    Sz = {k: Standardiser(torch.as_tensor(v[tr], dtype=torch.float32)) for k, v in STATE.items()}
    dSz = {k: Standardiser(torch.as_tensor(v[tr + 1] - v[tr], dtype=torch.float32)) for k, v in STATE.items()}
    X_all = torch.cat([Sz["latent"].fwd(torch.as_tensor(STATE["latent"], dtype=torch.float32)),
                       Fz.fwd(torch.as_tensor(F, dtype=torch.float32))], dim=1)  # (1900, 10)


def extract_history_batch(idx_array, hist_len=21):
    windows = [X_all[t - hist_len + 1 : t + 1] for t in idx_array]
    return torch.stack(windows, dim=0)


def cond(kind, idx):
    return torch.cat([Sz[kind].fwd(torch.as_tensor(STATE[kind][idx], dtype=torch.float32)),
                      Fz.fwd(torch.as_tensor(F[idx], dtype=torch.float32))], 1)


def target(kind, idx):
    r = torch.as_tensor(F[idx + 1, :1] / RET_SCALE, dtype=torch.float32)
    d = STATE[kind][idx + 1] - STATE[kind][idx]
    return torch.cat([r, dSz[kind].fwd(torch.as_tensor(d, dtype=torch.float32))], 1)


def scenarios(kind, gen, idx, ns, encoder=None):
    """(returns (len(idx)*ns,), exact next-day surfaces (len(idx)*ns, S, K)) for the days idx."""
    c_b = cond(kind, idx).to(dev)
    if encoder is not None:
        H_b = extract_history_batch(idx, hist_len=21).to(dev)
        h_b = encoder(H_b)
        c_b = torch.cat([c_b, h_b], dim=-1)
    with torch.no_grad():
        xs = gen.sample(len(idx) * ns, c=c_b.repeat_interleave(ns, 0), steps=32, device=dev).cpu()
    x1 = np.repeat(STATE[kind][idx], ns, 0) + dSz[kind].inv(xs[:, 1:]).double().numpy()
    return xs[:, 0].numpy().astype(np.float64) * RET_SCALE, decode(kind, x1)


def train_ccfm(c, x, steps, noise, seed=0):
    """Identical to scripts/run_risk.py (256 x 3, OneCycle 5e-4, EMA 0.999, condition noise)."""
    torch.manual_seed(seed)
    m = CFM(x.shape[1], hidden=256, depth=3, cond_dim=c.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
    c, x = c.to(dev), x.to(dev)
    ema = [p.detach().clone() for p in m.parameters()]
    for _ in range(steps):
        i = torch.randint(0, x.shape[0], (256,), device=dev)
        loss = m.loss(x[i], c[i] + noise * torch.randn_like(c[i]))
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


def crps_np(samples, y):
    """Sample CRPS averaged over observations and dimensions: samples (n_obs, n_s, d), y (n_obs, d)."""
    n = samples.shape[1] // 2
    t1 = np.abs(samples - y[:, None]).mean(1)
    t2 = np.abs(samples[:, :n] - samples[:, n:2 * n]).mean(1)
    return float(np.nanmean(t1 - 0.5 * t2))


def select_noise():
    """Condition noise per state variable, chosen on the validation window by CRPS of what the books consume:
    the next-day surface (vol points, all nodes) plus the next-day return (%). Latent units are arbitrary, so
    a latent-space CRPS (the Phase 1 criterion) cannot see over-dispersed decoded surfaces."""
    res, ns = {}, 100
    y_iv = iv_mkt[tr_val + 1].reshape(len(tr_val), -1) * 100
    y_r = F[tr_val + 1, :1] * 100
    for kind in STATE:
        cf, xf = cond(kind, tr_fit), target(kind, tr_fit)
        scores = {}
        for s in [float(v) for v in a.noise_grid.split(",")]:
            m = train_ccfm(cf, xf, a.cfm_steps, s)
            r, iv = scenarios(kind, m, tr_val, ns)
            iv = iv.reshape(len(tr_val), ns, -1) * 100
            r = r.reshape(len(tr_val), ns, 1) * 100
            q = np.quantile(r[:, :, 0], [0.01, 0.99], axis=1)
            scores[s] = dict(crps_surface_volpts=crps_np(iv, y_iv), crps_return_pct=crps_np(r, y_r),
                             return_98_band_coverage=float(np.mean((y_r[:, 0] >= q[0]) & (y_r[:, 0] <= q[1]))),
                             surface_sample_sd_volpts=float(np.nanmean(iv.std(1))))
            scores[s]["score"] = scores[s]["crps_surface_volpts"] + scores[s]["crps_return_pct"]
            log(kind, "noise", s, {k_: round(v_, 4) for k_, v_ in scores[s].items()})
        best = min(scores, key=lambda s_: scores[s_]["score"])
        res[kind] = dict(best=best, scores={str(k_): v_ for k_, v_ in scores.items()})
    json.dump(res, open(OUT / "risk_sigma.json", "w"), indent=1)
    return res


def run_part():
    f_sig = OUT / "risk_sigma.json"
    while a.wait and not f_sig.exists():
        time.sleep(20)
    sig = json.load(open(f_sig)) if f_sig.exists() else {}
    gens = {}
    history_encoder = None

    if a.checkpoint:
        ckpt_path = ROOT / a.checkpoint if not os.path.isabs(a.checkpoint) else Path(a.checkpoint)
        log(f"loading history-conditioned checkpoint: {ckpt_path}")
        blob = torch.load(ckpt_path, map_location=dev, weights_only=False)
        cfg = blob.get("config", {})
        hist_hidden = cfg.get("hist_hidden", 64)
        hist_layers = cfg.get("hist_layers", 2)
        if "encoder" in blob:
            history_encoder = CausalHistoryEncoder(input_dim=10, hidden_dim=hist_hidden, num_layers=hist_layers).to(dev)
            history_encoder.load_state_dict(blob["encoder"])
            history_encoder.eval()
            log(f"loaded CausalHistoryEncoder (hidden={hist_hidden}, layers={hist_layers})")

        sig_latent = sig.get("latent", {}).get("best", 1.0)
        with torch.no_grad():
            H_tr = extract_history_batch(tr, hist_len=21).to(dev)
            h_tr = history_encoder(H_tr)
        c_lat_tr = torch.cat([cond("latent", tr).to(dev), h_tr], dim=-1)
        gens["latent"] = train_ccfm(c_lat_tr, target("latent", tr), a.cfm_steps, sig_latent)
        log(f"trained latent CFM with 21-day history conditioning and condition noise {sig_latent}")

        sig_theta = sig.get("theta", {}).get("best", 1.0)
        gens["theta"] = train_ccfm(cond("theta", tr), target("theta", tr), a.cfm_steps, sig_theta)
        log(f"trained theta CFM with condition noise {sig_theta}")
    else:
        for kind in STATE:
            gens[kind] = train_ccfm(cond(kind, tr), target(kind, tr), a.cfm_steps, sig[kind]["best"])
            log(f"trained {kind} CFM with condition noise {sig[kind]['best']}")
    days = te[a.part::a.nparts]
    VE = np.full((len(days), len(BOOKS), len(NEW), 2 * len(ALPHAS)), np.nan)
    VALID = np.full((len(days), len(NEW)), np.nan)
    ns = a.n_scen
    for b0 in range(0, len(days), a.day_batch):
        batch = days[b0:b0 + a.day_batch]
        out = {
            "latent": scenarios("latent", gens["latent"], batch, ns, encoder=history_encoder),
            "theta": scenarios("theta", gens["theta"], batch, ns, encoder=None)
        }
        for jb, t in enumerate(batch):
            n = b0 + jb
            sl = slice(jb * ns, (jb + 1) * ns)
            POOL = [[] for _ in BOOKS]
            for ik, kind in enumerate(STATE):                              # NEW order: kind, kind_resid
                ret, iv_ex = out[kind][0][sl], out[kind][1][sl]
                iv_rs = iv_m[t][None] + (iv_ex - BASE[kind][t][None])
                VALID[n, 2 * ik] = arbitrage.check(iv_ex, tenor_days, x_grid)["all"].mean()
                VALID[n, 2 * ik + 1] = arbitrage.check(iv_rs, tenor_days, x_grid)["all"].mean()
                for ib, book in enumerate(BOOKS.values()):
                    d_ex = pnl(book, t, iv_ex, ret, base=BASE[kind][t])
                    POOL[ib].append(d_ex[: ns // 2])                       # equal-weight pool of the exact generators
                    VE[n, ib, 2 * ik] = var_es(d_ex)
                    VE[n, ib, 2 * ik + 1] = var_es(pnl(book, t, iv_rs, ret))
            for ib in range(len(BOOKS)):
                VE[n, ib, 4] = var_es(np.concatenate(POOL[ib]))
            VALID[n, 4] = 0.5 * (VALID[n, 0] + VALID[n, 2])
        log(f"part {a.part}: {min(b0 + a.day_batch, len(days))}/{len(days)} days; valid "
            + " ".join(f"{m} {np.nanmean(VALID[:b0 + len(batch), i]):.4f}" for i, m in enumerate(NEW)))
    np.savez_compressed(OUT / f"risk_part_{a.part}.npz", days=days, VE=VE, VALID=VALID)


# ------------------------------------------------------------------ tests (CPU, numpy only)
def chi2_1_sf(x):
    return math.erfc(math.sqrt(max(x, 0.0) / 2.0))


def kupiec(x, p):
    n, k = len(x), int(np.sum(x))
    if k in (0, n):
        lr = -2 * (n * math.log(1 - p) if k == 0 else n * math.log(p))
    else:
        ph = k / n
        lr = -2 * ((n - k) * math.log(1 - p) + k * math.log(p) - (n - k) * math.log(1 - ph) - k * math.log(ph))
    return float(lr), chi2_1_sf(lr)


def christoffersen(x):
    x = np.asarray(x, int)
    n00 = np.sum((x[:-1] == 0) & (x[1:] == 0)); n01 = np.sum((x[:-1] == 0) & (x[1:] == 1))
    n10 = np.sum((x[:-1] == 1) & (x[1:] == 0)); n11 = np.sum((x[:-1] == 1) & (x[1:] == 1))
    p01 = n01 / max(n00 + n01, 1); p11 = n11 / max(n10 + n11, 1); p = (n01 + n11) / max(len(x) - 1, 1)

    def ll(pp, a_, b_):
        return (a_ * math.log(1 - pp) if a_ and pp < 1 else 0) + (b_ * math.log(pp) if b_ and pp > 0 else 0)
    lr = max(-2 * (ll(p, n00 + n10, n01 + n11) - ll(p01, n00, n01) - ll(p11, n10, n11)), 0.0)
    return float(lr), chi2_1_sf(lr)


def fz0(y, var, es, alpha):
    """FZ0 loss of Patton, Ziegel & Chen (2019) in P&L space: q = -VaR, e = -ES (both < 0 required)."""
    p = 1 - alpha
    q, e = -var, np.minimum(-es, -1e-8)
    q = np.minimum(q, -1e-8)
    return -((y <= q) * (q - y)) / (p * e) + q / e + np.log(-e) - 1


def nw_var(d, lag=None):
    n = len(d)
    lag = int(np.floor(n ** (1 / 3))) if lag is None else lag
    d = d - d.mean()
    v = d @ d / n
    for h in range(1, lag + 1):
        v += 2 * (1 - h / (lag + 1)) * (d[h:] @ d[:-h]) / n
    return v


def dm_test(la, lb):
    """Diebold-Mariano on loss differential la - lb; negative statistic = method a has lower loss."""
    d = la - lb
    s = d.mean() / math.sqrt(max(nw_var(d), 1e-300) / len(d))
    return float(s), float(math.erfc(abs(s) / math.sqrt(2)))


def mcs(L, names, alpha=0.10, B=2000, block=5, seed=0):
    """Model Confidence Set, T_max statistic with a moving-block bootstrap. L: (n, m) losses."""
    rng = np.random.default_rng(seed)
    n = L.shape[0]
    nb = int(np.ceil(n / block))
    idx = [np.concatenate([np.arange(s, s + block) % n for s in rng.integers(0, n, nb)])[:n] for _ in range(B)]
    alive, pvals, p_run = list(range(L.shape[1])), {}, 0.0
    while len(alive) > 1:
        Ls = L[:, alive]
        dbar = Ls.mean(0) - Ls.mean()
        boot = np.stack([Ls[i].mean(0) - Ls[i].mean() for i in idx]) - dbar
        sd = np.sqrt((boot ** 2).mean(0)) + 1e-12
        t = dbar / sd
        tmax_b = (boot / sd).max(1)
        p = float((tmax_b >= t.max()).mean())
        p_run = max(p_run, p)
        worst = alive[int(np.argmax(t))]
        if p >= alpha:
            break
        pvals[names[worst]] = p_run
        alive.remove(worst)
    for j in alive:
        pvals[names[j]] = 1.0
    return {"in_set": [names[j] for j in alive], "p_values": pvals}


def merge():
    old = np.load(ROOT / "results/risk/risk_all.npz")
    old_methods = ("theta_CFM", "theta_CFM_resid", "grid_CFM_keep", "grid_CFM_discard", "grid_CFM_repair", "FHS")
    parts = [np.load(f) for f in sorted(glob.glob(str(OUT / "risk_part_*.npz")))]
    days = np.concatenate([p["days"] for p in parts])
    o = np.argsort(days)
    days, VEn, VALID = days[o], np.concatenate([p["VE"] for p in parts])[o], np.concatenate([p["VALID"] for p in parts])[o]
    if not np.array_equal(days, old["days"]):
        raise SystemExit("test days differ from Phase 1 (results/risk/risk_all.npz)")
    VE = np.concatenate([old["VE"], VEn], 2)
    REAL = old["REAL"]
    methods = list(old_methods) + list(NEW)
    out = {"n_test_days": int(len(days)), "valid_rate": {m: float(np.nanmean(VALID[:, i])) for i, m in enumerate(NEW)},
           "valid_rate_phase1": {"theta": float(np.nanmean(old["VALID"][:, 0])), "grid": float(np.nanmean(old["VALID"][:, 1])),
                                 "theta_resid": float(np.nanmean(old["VALID"][:, 2]))},
           "noise_selection": json.load(open(OUT / "risk_sigma.json")), "books": {}}
    for ib, b in enumerate(BOOKS):
        y = REAL[:, ib]
        out["books"][b] = {}
        for ia, al in enumerate(ALPHAS):
            r_al = {"methods": {}}
            Lfz = {}
            for im, m in enumerate(methods):
                var, es = VE[:, ib, im, 2 * ia], VE[:, ib, im, 2 * ia + 1]
                okm = np.isfinite(var) & np.isfinite(es) & np.isfinite(y)
                hit = (-y[okm] > var[okm]).astype(int)
                q, tq = -var[okm], 1 - al
                Lfz[m] = (okm, fz0(y, np.nan_to_num(var), np.nan_to_num(es), al))
                r_al["methods"][m] = dict(
                    exceed_rate=float(hit.mean()), n=int(okm.sum()), kupiec_LR_p=kupiec(hit, tq),
                    christoffersen_LR_p=christoffersen(hit),
                    quantile_loss=float(np.mean((tq - (y[okm] < q)) * (y[okm] - q))),
                    fz0=float(Lfz[m][1][okm].mean()), mean_VaR=float(var[okm].mean()), mean_ES=float(es[okm].mean()))
            common = np.all([Lfz[m][0] for m in methods], 0)
            r_al["n_common"] = int(common.sum())
            r_al["dm_fz0_vs_exact_LFM"] = {m: dm_test(Lfz["exact_LFM"][1][common], Lfz[m][1][common])
                                           for m in methods if m != "exact_LFM"}
            for ref in NEW[1:]:
                r_al[f"dm_fz0_vs_{ref}"] = {m: dm_test(Lfz[ref][1][common], Lfz[m][1][common]) for m in methods if m != ref}
            r_al["mcs_fz0_90"] = mcs(np.stack([Lfz[m][1][common] for m in methods], 1), methods)
            out["books"][b][str(al)] = r_al
        r99 = out["books"][b]["0.99"]["methods"]
        log(b, {m: (round(v["exceed_rate"], 4), round(v["kupiec_LR_p"][1], 3), round(v["fz0"], 3)) for m, v in r99.items()},
            "MCS:", out["books"][b]["0.975"]["mcs_fz0_90"]["in_set"])
    json.dump(out, open(OUT / "risk_results.json", "w"), indent=1)
    np.savez_compressed(OUT / "risk_all_v2.npz", days=days, VE=VE, REAL=REAL, VALID=VALID, methods=np.array(methods))


if a.select:
    select_noise()
elif a.merge:
    merge()
else:
    run_part()
log("done")
