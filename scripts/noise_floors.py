"""Bootstrap noise floor of every protocol metric (a perfect generator resampling the real set), NIFTY and
SPY, at the sample sizes used in the benchmarks (5,000). CPU only. Output: results/noise_floors.json"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol import metrics, protocol  # noqa: E402

out = {}
z = np.load(ROOT / "results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz")
iv, d = z["iv_mkt"], z["dates"]
real = iv[(d < np.datetime64("2024-07-01")) & np.all(np.isfinite(iv), (1, 2))].astype(float)
rng, rows = np.random.default_rng(0), {}
for r in range(20):                                    # NIFTY results use metrics.full_report (x = log-moneyness grid)
    for k, v in metrics.full_report(real, real[rng.integers(0, len(real), 5000)], z["x_grid"]).items():
        rows.setdefault(k, []).append(v)
out["NIFTY"] = {k: (float(np.mean(v)), float(np.std(v))) for k, v in rows.items() if np.isscalar(v[0])}
s = np.load(ROOT / "results/spy/calib_SPY_ESSVIx2_g3e-05.npz")
out["SPY"] = protocol.bootstrap_noise_floor(s["iv_mkt"].astype(float), 5000, 20, m=s["x_grid"].astype(float),
                                            tau=s["tenor_days"].astype(float) / 365)
for k, v in out.items():
    print(k, {m: f"{a:.3f}±{b:.3f}" for m, (a, b) in v.items()})
json.dump(out, open(ROOT / "results/noise_floors.json", "w"), indent=1)
