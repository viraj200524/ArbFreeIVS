"""Panel-calibrate the structural families to every NIFTY or SPY surface and write diagnostics.

Families (niftyvol.models.make_model):
  MRSJ  — Markov-modulated Merton jump diffusion (ours, true martingale)
  NJZB  — Ning et al. (2023) CTMC regime-switching diffusion with per-maturity normalisation
  DEJD, GMJD, CGMY — Ning et al. (2023, Sec. 3.2) Levy additive families: double-exponential JD,
          two-normal Gaussian-mixture JD, CGMY/KoBoL; per-maturity-segment parameters

Every family uses the same objective (IV MSE + gamma * temporal smoothness, niftyvol.calibrate) and the
same multistart initialisation, so calibration RMSEs are comparable. Ning et al. regularise with a
Wasserstein density penalty instead; that deviation is documented in the paper.

Runs locally (paths from the repo root) or on Kaggle (the staged repo mirrors the workspace).

Outputs (in --out, default results/calibration for NIFTY and results/spy for SPY):
  calib_<MODEL>_g<gamma>.npz   U (T,D), fitted IV (T,S,K), market IV, dates, names, history
  calib_summary_<MODEL><tag>.json  RMSE by tenor / period, parameter-path roughness, static battery of
                               fitted surfaces, and a continuum calendar test on a common k-grid

--split_panels (default for SPY) calibrates the training and test periods as two separate panels, so
the smoothness penalty never couples a training-day parameter vector to test-period data.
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
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol.models import make_model, cos_otm, RDT                 # noqa: E402
from niftyvol.calibrate import multistart_init, panel_calibrate, evaluate_fit  # noqa: E402
from niftyvol import arbitrage, protocol                             # noqa: E402

SPLITS = {"nifty": np.datetime64("2024-07-01"), "spy": np.datetime64("2022-01-01")}


def find(rel, pattern):
    p = ROOT / rel
    if p.exists():
        return str(p)
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise FileNotFoundError(f"{p} / {pattern}")
    return hits[0]


ap = argparse.ArgumentParser()
ap.add_argument("--market", default="nifty", choices=["nifty", "spy"])
ap.add_argument("--models", default="MRSJ,NJZB")
ap.add_argument("--gammas", default="1e-3")
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--N", type=int, default=None)
ap.add_argument("--Nmax", type=int, default=512)
ap.add_argument("--chunk", type=int, default=96)
ap.add_argument("--min_nodes", type=int, default=45, help="NIFTY: minimum observed nodes per day")
ap.add_argument("--n_starts", type=int, default=128)
ap.add_argument("--out", default=None)
ap.add_argument("--quick", action="store_true", help="use 120 days for a smoke test")
ap.add_argument("--split_panels", type=int, default=None, help="1: separate train/test panels (default: 1 for SPY, 0 for NIFTY)")
ap.add_argument("--device", default=None)
ap.add_argument("--tag", default="")
ap.add_argument("--eval_chunk", type=int, default=32, help="days per batch when pricing fitted surfaces (GPU memory)")
ap.add_argument("--resume", action="store_true", help="reuse calib_<MODEL>_g<gamma>_U.npz if present (skip fitting)")
a = ap.parse_args()
split_panels = bool(a.split_panels if a.split_panels is not None else a.market == "spy")
dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)

if a.market == "nifty":
    z = np.load(find("data/processed/surfaces_NIFTY.npz", "/kaggle/input/**/surfaces_NIFTY.npz"), allow_pickle=True)
    iv, dates = z["iv"], z["dates"]
    tenor_days, x_grid = z["tenor_days"], z["x_grid"]
    keep = np.isfinite(iv).sum((1, 2)) >= a.min_nodes
    keep &= np.nanmax(np.where(np.isfinite(iv), iv, 0), (1, 2)) < 2.5
    iv, dates = iv[keep], dates[keep]
    tenors = torch.as_tensor(tenor_days / 365.0, dtype=RDT)
    k_np = x_grid[None] * np.sqrt(tenor_days / 365.0)[:, None]
    out = Path(a.out or ROOT / "results" / "calibration")
else:
    z = np.load(find("data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz",
                     "/kaggle/input/**/vol_surface_spy_bajalica.npz"), allow_pickle=True)
    iv = np.transpose(z["cube"], (2, 1, 0)).astype(np.float64) / 100.0     # (days, tenors, moneyness)
    dates = np.asarray(z["asof_dates"]).astype("datetime64[D]")
    tenor_days, x_grid = np.asarray(z["tenor_days"], float), np.asarray(z["m_grid"], float)
    tenors = torch.as_tensor(tenor_days / 365.0, dtype=RDT)
    k_np = np.log(x_grid)[None].repeat(len(tenor_days), 0)
    out = Path(a.out or ROOT / "results" / "spy")
out.mkdir(parents=True, exist_ok=True)
if a.quick:
    sel = np.linspace(0, len(dates) - 1, 120).astype(int)
    iv, dates = iv[sel], dates[sel]
k = torch.as_tensor(k_np, dtype=RDT).to(dev)
is_test = dates >= SPLITS[a.market]
print(f"[{a.market}] days {len(dates)}; {dates[0]} .. {dates[-1]}; test {is_test.sum()}; missing nodes "
      f"{np.isnan(iv).mean():.3%}; split panels {split_panels}; device {dev}", flush=True)


def battery(ivf):
    if a.market == "nifty":
        return arbitrage.summarise(arbitrage.check(ivf, tenor_days, x_grid))
    return {kk: float(v.mean()) for kk, v in protocol.battery_discrete(ivf, tenor_days / 365.0, x_grid).items()}


rng = np.random.default_rng(0)
for mname in a.models.split(","):
    model = make_model(mname, tenors)
    summary = {}
    sub = rng.choice(np.where(~is_test)[0], size=min(64, (~is_test).sum()), replace=False)
    iv_mean = np.nanmean(iv[sub], 0)
    u0, t_ms = None, 0.0
    for g in [float(x) for x in a.gammas.split(",")]:
        panels = [~is_test, is_test] if split_panels else [np.ones(len(dates), bool)]
        U = torch.zeros(len(dates), model.dim, dtype=RDT)
        hist_fit, hist_smooth, secs = [], [], 0.0
        ufile = out / f"calib_{mname}_g{g:g}_U.npz"
        if a.resume and ufile.exists():
            U = torch.as_tensor(np.load(ufile)["U"], dtype=RDT)
            print(f"[{mname}] resumed fitted parameters from {ufile.name}", flush=True)
            panels = []
        elif u0 is None:
            t0 = time.time()
            u0, r0, allr = multistart_init(model, iv_mean, k, n_starts=a.n_starts, steps=300, device=dev)
            t_ms = time.time() - t0
            print(f"[{mname}] dim {model.dim}; multistart best RMSE on mean surface {r0*100:.2f} vol pts "
                  f"(median start {np.median(allr)*100:.2f}) in {t_ms:.0f}s", flush=True)
        for pm in panels:
            if not pm.any():
                continue
            Up, hist = panel_calibrate(model, iv[pm], k, dates[pm], u0, gamma=g, steps=a.steps, N=a.N,
                                       Nmax=a.Nmax, device=dev, chunk=a.chunk, log_every=25)
            U[torch.as_tensor(pm)] = Up.cpu()
            hist_fit.append(hist["fit"]), hist_smooth.append(hist["smooth"])
            secs += hist["time"][-1]
        tag = f"{mname}_g{g:g}"
        # checkpoint the fitted parameters before any evaluation (an evaluation failure must not lose hours of fitting)
        np.savez_compressed(out / f"calib_{tag}_U.npz", U=U.numpy(), dates=dates, names=np.array(model.names))
        torch.cuda.empty_cache() if dev.startswith("cuda") else None
        ivf, err = evaluate_fit(model, U, iv, k, N=None, chunk=a.eval_chunk, device=dev)
        np.savez_compressed(out / f"calib_{tag}.npz", U=U.numpy(), iv_fit=ivf, iv_mkt=iv,
                            dates=dates, names=np.array(model.names), tenor_days=tenor_days, x_grid=x_grid,
                            hist_fit=np.array(hist_fit), hist_smooth=np.array(hist_smooth),
                            split_panels=split_panels, market=a.market)
        m = np.isfinite(err)
        rm = lambda e, mm: float(np.sqrt(np.nanmean(np.where(mm, e, np.nan) ** 2)) * 100)
        day_rmse = np.sqrt(np.nanmean(np.where(m, err, np.nan) ** 2, (1, 2)))
        s = dict(
            market=a.market, family=mname, dim=model.dim, gamma=g, steps=a.steps, split_panels=split_panels,
            rmse_all=rm(err, m), rmse_train=rm(err[~is_test], m[~is_test]), rmse_test=rm(err[is_test], m[is_test]),
            rmse_by_tenor={str(int(round(td))): rm(err[:, i], m[:, i]) for i, td in enumerate(tenor_days)},
            mae_all=float(np.nanmean(np.abs(err)) * 100),
            day_rmse_median=float(np.nanmedian(day_rmse) * 100),
            day_rmse_p50_p90_p99=[float(v) * 100 for v in np.nanpercentile(day_rmse, [50, 90, 99])],
            roughness=float(np.mean(np.abs(np.diff(U.numpy(), axis=0)))),
            param_std=float(np.mean(U.numpy().std(0))),
            calib_seconds=secs, multistart_seconds=t_ms,
        )
        s["fitted_grid_battery"] = battery(ivf)
        kc = torch.linspace(-0.25, 0.15, 81, dtype=RDT)
        kC = kc[None].repeat(len(tenors), 1).to(dev)
        worst, frac_bad, n_ok = [], 0, 0
        with torch.no_grad():
            for st in range(0, U.shape[0], a.eval_chunk):
                th = model.unpack(U[st:st + 128].to(dev))
                p = cos_otm(model, th, kC, N=1024).cpu().numpy()
                valid = p > 1e-7
                dif = np.diff(p, axis=1)
                v = valid[:, 1:] & valid[:, :-1]
                bad = (dif < -1e-9) & v
                frac_bad += bad.any((1, 2)).sum()
                n_ok += p.shape[0]
                worst.append(np.where(v, dif, 0).min((1, 2)))
        worst = np.concatenate(worst)
        s["continuum_calendar_violation_rate"] = float(frac_bad / n_ok)
        s["continuum_calendar_worst"] = float(worst.min())
        summary[tag] = s
        print(json.dumps({tag: s}, indent=1), flush=True)
    sfile = out / f"calib_summary_{'SPY_' if a.market == 'spy' else ''}{mname}{a.tag}.json"
    with open(sfile, "w") as f:
        json.dump(summary, f, indent=1)
    print("wrote", sfile, flush=True)
print("MARKET grid battery:", json.dumps(battery(iv)), flush=True)
