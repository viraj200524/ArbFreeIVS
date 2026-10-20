"""Panel calibration of the global eSSVI decoder to every NIFTY (or SPY) surface, on the local GPU.

Same objective as the MRS-J panel calibration: mean squared IV error over valid nodes plus
gamma * ||u_t - u_{t-1}||^2 / gap. eSSVI is closed form, so all days fit jointly in minutes.
Output: results/calibration/calib_ESSVI_g<gamma>.npz and calib_summary_ESSVI.json (NIFTY), or the
--market spy variant under results/spy/.

    python scripts/calibrate_essvi.py --market nifty --gamma 1e-3
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol.essvi import ESSVI, RDT  # noqa: E402
from niftyvol.mixture import Mixture  # noqa: E402
from niftyvol import arbitrage, protocol  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--market", default="nifty", choices=["nifty", "spy"])
ap.add_argument("--gamma", type=float, default=1e-3)
ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--lr", type=float, default=0.02)
ap.add_argument("--mix", type=int, default=1, help="number of eSSVI components (mixture of martingales)")
ap.add_argument("--init_from", default=None, help="single-eSSVI calibration npz used to warm-start a mixture")
a = ap.parse_args()
print('RETROSPECTIVE PANEL CALIBRATION: the symmetric temporal penalty can use future '
      'observations. Do not use these fits as causal forecast inputs.', flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()

if a.market == "nifty":
    z = np.load(ROOT / "data/processed/surfaces_NIFTY.npz", allow_pickle=True)
    iv, dates, tenor_days, x = z["iv"], z["dates"], z["tenor_days"], z["x_grid"]
    keep = np.isfinite(iv).sum((1, 2)) >= 45
    iv, dates = iv[keep], dates[keep]
    tau = tenor_days / 365.0
    k = x[None, :] * np.sqrt(tau)[:, None]                        # (T, K) log-moneyness per tenor
    split = np.datetime64("2024-07-01")
    out_dir = ROOT / "results" / "calibration"
else:
    sys.path.insert(0, str(ROOT.parent / "baselines_src" / "ivs_path_generation" / "src"))
    from constructor_surface_cube import load_cube_npz
    sc = load_cube_npz(ROOT / "data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz")
    iv = np.transpose(sc.cube, (2, 1, 0)) / 100.0
    dates = np.asarray(sc.asof_dates).astype("datetime64[ns]")
    tenor_days, x = np.asarray(sc.tenor_days, float), np.asarray(sc.m_grid, float)
    tau = tenor_days / 365.0
    k = np.log(x)[None, :].repeat(len(tau), 0)
    split = np.datetime64("2023-01-01")
    out_dir = ROOT / "results" / "spy"
out_dir.mkdir(parents=True, exist_ok=True)
print(f"{a.market}: {len(dates)} days, grid {iv.shape[1]}x{iv.shape[2]}, device {dev}")

base = ESSVI(tau)
model = base if a.mix == 1 else Mixture(base, M=a.mix, level_index=base.N)
y = torch.as_tensor(iv, dtype=RDT, device=dev)
mask = torch.isfinite(y)
y = torch.nan_to_num(y)
kt = torch.as_tensor(k, dtype=RDT, device=dev)

# initial point: ATM total variance per tenor, rho -0.5, c 0.5
atm = int(np.argmin(np.abs(k[0])))
w_atm = np.nan_to_num(iv[:, :, np.argmin(np.abs(k), 1)[0]] ** 2 * tau[None], nan=0.01)
w_atm = np.maximum.accumulate(np.maximum(w_atm, 1e-5), axis=1)
U0 = np.zeros((len(dates), base.dim))
U0[:, :base.N] = math.atanh(-0.5 / 0.999)
U0[:, base.N] = np.log(w_atm[:, 0])
U0[:, base.N + 1:2 * base.N] = np.log(np.maximum(np.diff(w_atm, axis=1), 1e-6))
U0[:, :base.N] = math.atanh(-0.5 / 0.999) if a.mix == 1 else U0[:, :base.N]
U0 = U0[:, :base.dim]
if a.mix > 1:
    if a.init_from:
        U0 = np.load(a.init_from, allow_pickle=True)["U"]
    parts = [U0]
    rng = np.random.default_rng(0)
    for m in range(1, a.mix):
        um = U0 + 0.05 * rng.standard_normal(U0.shape)
        um[:, base.N] = math.log(math.expm1(0.3))      # level increment over the previous component
        parts.append(um)
    U0 = np.concatenate(parts + [np.full((len(U0), a.mix - 1), -1.0)], 1)
U = torch.tensor(U0, dtype=RDT, device=dev, requires_grad=True)
gaps = np.diff(np.asarray(dates).astype("datetime64[D]").astype(np.int64)).astype(float)
gap_w = torch.as_tensor(1.0 / np.clip(gaps, 1, 10), dtype=RDT, device=dev)
opt = torch.optim.Adam([U], lr=a.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.02)
for it in range(a.steps):
    opt.zero_grad()
    e = torch.where(mask, model.surface_iv(U, kt) - y, torch.zeros_like(y))
    fit = ((e ** 2).sum((1, 2)) / mask.sum((1, 2)).clamp(min=1)).mean()
    smooth = (gap_w[:, None] * (U[1:] - U[:-1]) ** 2).sum() / len(U)
    (fit + a.gamma * smooth).backward()
    opt.step()
    sched.step()
    if it % 500 == 0 or it == a.steps - 1:
        print(f"step {it:5d}  RMSE {math.sqrt(fit.item())*100:.3f} vol pts  smooth {smooth.item():.3e}", flush=True)

with torch.no_grad():
    ivf = model.surface_iv(U, kt).cpu().numpy()
err = ivf - iv
test = np.asarray(dates) >= split
rm = lambda e: float(np.sqrt(np.nanmean(e ** 2)) * 100)
summ = dict(market=a.market, gamma=a.gamma, rmse_all=rm(err), rmse_train=rm(err[~test]), rmse_test=rm(err[test]),
            rmse_by_tenor={str(int(round(t))): rm(err[:, i]) for i, t in enumerate(tenor_days)},
            day_rmse_p50_p90_p99=[float(v) * 100 for v in np.nanpercentile(np.sqrt(np.nanmean(err ** 2, (1, 2))), [50, 90, 99])],
            roughness=float(np.mean(np.abs(np.diff(U.detach().cpu().numpy(), axis=0)))), seconds=time.time() - t0)
if a.market == "nifty":
    summ["fitted_grid_battery"] = arbitrage.summarise(arbitrage.check(ivf, tenor_days, x))
else:
    summ["fitted_compliance"] = protocol.compliance(ivf, tau, x)
tag = f"{a.market.upper()}_ESSVI{'' if a.mix == 1 else f'x{a.mix}'}_g{a.gamma:g}"
np.savez_compressed(out_dir / f"calib_{tag}.npz", U=U.detach().cpu().numpy(), iv_fit=ivf, iv_mkt=iv, dates=dates,
                    tenor_days=tenor_days, x_grid=x, names=np.array(model.names))
json.dump(summ, open(out_dir / f"calib_summary_{tag}.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
