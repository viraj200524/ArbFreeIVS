"""Dataset statistics, input static-arbitrage audit, and conditioning features for NIFTY.

Writes data/processed/audit_NIFTY.json and data/processed/features_NIFTY.parquet.
  * raw quotes: per-slice discrete price tests (monotone, convex, bounds) on traded OTM quotes
  * SVI slices: fit RMSE, Durrleman butterfly on the quoted range
  * gridded surfaces: full battery from niftyvol.arbitrage (complete days only)
  * features: log return, 5/22-day realised vol, India VIX, all known at the close of day t
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol import arbitrage                      # noqa: E402
from niftyvol.surface import durrleman_g            # noqa: E402

P = ROOT / "data" / "processed"
q = pd.read_parquet(P / "quotes_NIFTY.parquet")
sl = pd.read_parquet(P / "slices_NIFTY.parquet")
z = np.load(P / "surfaces_NIFTY.npz", allow_pickle=True)
iv, ext, dates = z["iv"], z["extrap"], z["dates"]
tenor_days, x_grid = z["tenor_days"], z["x_grid"]
out = {}

# ------------------------------------------------------------ coverage
out["n_days"] = int(len(dates))
out["date_range"] = [str(dates[0])[:10], str(dates[-1])[:10]]
out["n_quotes"] = int(len(q))
out["n_contracts_traded"] = float(q["contracts"].sum())
out["n_slices"] = int(len(sl))
out["quotes_per_slice_median"] = float(sl["n"].median())
out["days_complete_grid"] = int(np.all(np.isfinite(iv), (1, 2)).sum())
out["node_missing_rate_by_tenor"] = {str(t): float(np.isnan(iv[:, i]).mean()) for i, t in enumerate(tenor_days)}
fin = np.isfinite(iv)
out["node_extrapolated_rate_by_tenor"] = {str(t): float(ext[:, i][fin[:, i]].mean()) for i, t in enumerate(tenor_days)}
out["node_extrapolated_rate_by_x"] = {f"{x:+.2f}": float(ext[:, :, j][fin[:, :, j]].mean()) for j, x in enumerate(x_grid)}
out["svi_rmse_volpts_p50_p90"] = [float(v) * 100 for v in sl["rmse"].quantile([0.5, 0.9])]
dte = pd.cut(q["days"], [2, 7, 14, 30, 60, 120, 400])
out["quotes_by_dte"] = {str(k): int(v) for k, v in q.groupby(dte, observed=False).size().items()}

# ------------------------------------------------------------ raw-quote audit (discrete, price space)
q = q.sort_values(["date", "expiry", "kappa"])
p = q["close"] / (q["D"] * q["F"])
q["c"] = np.where(q["opt_type"] == "CE", p, p + 1 - q["kappa"])        # forward-normalised call
viol = dict(bounds=0, spread=0, butterfly=0, any=0)
n_sl = 0
for _, g in q.groupby(["date", "expiry"]):
    if len(g) < 3:
        continue
    n_sl += 1
    kap, c = g["kappa"].values, g["c"].values
    kap, idx = np.unique(kap, return_index=True)
    c = c[idx]
    b = np.any(c < np.maximum(1 - kap, 0) - 1e-9) or np.any(c > 1 + 1e-9)
    s = np.diff(c) / np.diff(kap)
    sp = np.any(s > 1e-9) or np.any(s < -1 - 1e-9)
    fl = np.any(np.diff(np.concatenate([[(c[0] - 1) / kap[0]], s])) < -1e-9)
    viol["bounds"] += b
    viol["spread"] += sp
    viol["butterfly"] += fl
    viol["any"] += b or sp or fl
out["raw_slice_violation_rate"] = {k: v / n_sl for k, v in viol.items()}
out["raw_slices_tested"] = n_sl

# ------------------------------------------------------------ SVI butterfly on quoted range
bad = 0
for r in sl.itertuples():
    kk = np.linspace(r.kmin, r.kmax, 50)
    bad += np.any(durrleman_g((r.a, r.b, r.rho, r.m, r.s), kk) < -1e-9)
out["svi_slice_butterfly_violation_rate"] = bad / len(sl)

# ------------------------------------------------------------ gridded surfaces
full = np.all(np.isfinite(iv), (1, 2))
res = arbitrage.check(iv[full], tenor_days, x_grid)
out["grid_battery_complete_days"] = arbitrage.summarise(res)
out["grid_battery_by_year"] = {}
yrs = dates[full].astype("datetime64[Y]").astype(int) + 1970
for y in np.unique(yrs):
    out["grid_battery_by_year"][str(y)] = {k: float(v[yrs == y].mean()) for k, v in res.items()}
out["iv_summary_volpts"] = {"atm_1M_mean": float(np.nanmean(iv[:, 2, 5]) * 100),
                            "atm_1M_p01_p99": [float(np.nanpercentile(iv[:, 2, 5], p)) * 100 for p in (1, 99)]}

# ------------------------------------------------------------ features
ind = pd.read_parquet(ROOT / "data/raw/index_close.parquet")
px = ind.pivot_table(index="date", columns="index", values="close").sort_index()
f = pd.DataFrame(index=px.index)
f["ret"] = np.log(px["NIFTY 50"]).diff()
f["rv5"] = f["ret"].rolling(5).std() * np.sqrt(252)
f["rv22"] = f["ret"].rolling(22).std() * np.sqrt(252)
f["vix"] = px["INDIA VIX"] / 100
f["spot"] = px["NIFTY 50"]
f = f.reindex(pd.to_datetime(dates)).ffill()
f.index.name = "date"
f.reset_index().to_parquet(P / "features_NIFTY.parquet", index=False)
out["corr_vix_atm1M"] = float(np.corrcoef(f["vix"].values[np.isfinite(iv[:, 2, 5])],
                                          iv[:, 2, 5][np.isfinite(iv[:, 2, 5])])[0, 1])

with open(P / "audit_NIFTY.json", "w") as fh:
    json.dump(out, fh, indent=1)
print(json.dumps(out, indent=1))
