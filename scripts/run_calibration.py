"""Kaggle GPU job: panel-calibrate MRS-J and NJZB to every NIFTY surface and write diagnostics.

Outputs (in --out):
  calib_<MODEL>_g<gamma>.npz   U (T,D), fitted IV (T,S,K), market IV, dates, names, history
  calib_summary.json           RMSE by tenor / period, parameter-path roughness, arbitrage battery
                               of fitted surfaces, and a continuum calendar test on a common k-grid
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch


def find(pattern):
    hits = glob.glob(pattern, recursive=True)
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


ap = argparse.ArgumentParser()
ap.add_argument("--models", default="MRSJ,NJZB")
ap.add_argument("--gammas", default="1e-3")
ap.add_argument("--steps", type=int, default=1200)
ap.add_argument("--N", type=int, default=None)
ap.add_argument("--min_nodes", type=int, default=45)
ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--quick", action="store_true", help="use 120 days for a smoke test")
ap.add_argument("--device", default=None)
ap.add_argument("--tag", default="")
a = ap.parse_args()

code_root = os.path.dirname(os.path.dirname(find("/kaggle/input/**/niftyvol/models.py")))
sys.path.insert(0, code_root)
from niftyvol.models import MRSJ, NJZB, cos_otm, RDT          # noqa: E402
from niftyvol.calibrate import multistart_init, panel_calibrate, evaluate_fit  # noqa: E402
from niftyvol import arbitrage                                   # noqa: E402

dev = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_dtype(torch.float64)
z = np.load(find("/kaggle/input/**/surfaces_NIFTY.npz"), allow_pickle=True)
iv, dates = z["iv"], z["dates"]
tenor_days, x_grid = z["tenor_days"], z["x_grid"]
keep = np.isfinite(iv).sum((1, 2)) >= a.min_nodes
keep &= np.nanmax(np.where(np.isfinite(iv), iv, 0), (1, 2)) < 2.5
iv, dates = iv[keep], dates[keep]
if a.quick:
    sel = np.linspace(0, len(dates) - 1, 120).astype(int)          # spread over the whole sample
    iv, dates = iv[sel], dates[sel]
print(f"days kept {len(dates)} of {keep.size}; {dates[0]} .. {dates[-1]}; missing nodes {np.isnan(iv).mean():.3%}")

tenors = torch.as_tensor(tenor_days / 365.0, dtype=RDT)
k = (torch.as_tensor(x_grid, dtype=RDT)[None] * torch.sqrt(tenors)[:, None]).to(dev)
split = np.datetime64("2024-07-01")
is_test = dates >= split

rng = np.random.default_rng(0)
summary = {}
for mname in a.models.split(","):
    model = MRSJ(tenors) if mname == "MRSJ" else NJZB(tenors)
    sub = rng.choice(np.where(~is_test)[0], size=min(64, (~is_test).sum()), replace=False)
    iv_mean = np.nanmean(iv[sub], 0)
    t0 = time.time()
    u0, r0, allr = multistart_init(model, iv_mean, k, n_starts=128, steps=300, device=dev)
    print(f"[{mname}] multistart best RMSE on mean surface {r0*100:.2f} vol pts "
          f"(median start {np.median(allr)*100:.2f}) in {time.time()-t0:.0f}s", flush=True)
    for g in [float(x) for x in a.gammas.split(",")]:
        U, hist = panel_calibrate(model, iv, k, dates, u0, gamma=g, steps=a.steps, N=a.N, device=dev,
                                  chunk=96, log_every=25)
        ivf, err = evaluate_fit(model, U, iv, k, N=None, device=dev)
        tag = f"{mname}_g{g:g}"
        np.savez_compressed(os.path.join(a.out, f"calib_{tag}.npz"), U=U.cpu().numpy(), iv_fit=ivf, iv_mkt=iv,
                            dates=dates, names=np.array(model.names), tenor_days=tenor_days, x_grid=x_grid,
                            hist_fit=np.array(hist["fit"]), hist_smooth=np.array(hist["smooth"]))
        m = np.isfinite(err)
        rm = lambda e, mm: float(np.sqrt(np.nanmean(np.where(mm, e, np.nan) ** 2)) * 100)
        s = dict(
            rmse_all=rm(err, m), rmse_train=rm(err[~is_test], m[~is_test]), rmse_test=rm(err[is_test], m[is_test]),
            rmse_by_tenor={str(td): rm(err[:, i], m[:, i]) for i, td in enumerate(tenor_days)},
            rmse_by_x={f"{x:+.2f}": rm(err[:, :, j], m[:, :, j]) for j, x in enumerate(x_grid)},
            mae_all=float(np.nanmean(np.abs(err)) * 100),
            day_rmse_p50_p90_p99=[float(v) * 100 for v in np.nanpercentile(np.sqrt(np.nanmean(err ** 2, (1, 2))), [50, 90, 99])],
            roughness=float(np.mean(np.abs(np.diff(U.cpu().numpy(), axis=0)))),
            param_std=float(np.mean(U.cpu().numpy().std(0))),
            calib_seconds=hist["time"][-1],
        )
        res = arbitrage.check(ivf, tenor_days, x_grid)
        s["fitted_grid_battery"] = arbitrage.summarise(res)
        # continuum calendar test: every tenor priced on the SAME log-moneyness grid
        kc = torch.linspace(-0.25, 0.15, 81, dtype=RDT)
        kC = kc[None].repeat(len(tenors), 1).to(dev)
        worst, frac_bad, n_ok = [], 0, 0
        with torch.no_grad():
            for st in range(0, U.shape[0], 256):
                th = model.unpack(U[st:st + 256].to(dev))
                p = cos_otm(model, th, kC, N=1024).cpu().numpy()          # OTM prices, same k across tenors
                valid = p > 1e-7
                dif = np.diff(p, axis=1)                                   # later - earlier tenor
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

with open(os.path.join(a.out, f"calib_summary{a.tag}.json"), "w") as f:
    json.dump(summary, f, indent=1)
# input audit of the market grids themselves, for reference
res = arbitrage.check(iv, tenor_days, x_grid)
print("MARKET grid battery (calibrated days):", json.dumps(arbitrage.summarise(res)))
