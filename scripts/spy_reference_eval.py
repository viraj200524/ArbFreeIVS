"""Reference-aware evaluation of every SPY generator (CPU, numpy only, uses saved samples).

Two questions the plain protocol (generated vs real cube) cannot answer:
  1. Conditional one-step generators (VolGAN, Jin-Agarwal DDPM, Han et al. ASD) condition on every real day
     and emit the next one, so their samples are close to perturbed copies of real surfaces. The
     'persistence' reference (sample for day t+1 = real day t) shows what copying yesterday scores.
  2. Only 16.6% of the real SPY cube is free of static arbitrage, so an exact generator cannot match it.
     Every method is also scored against the arbitrage-free projection of the cube (the eSSVI x 3 panel
     calibration, 100% valid), i.e. the closest arbitrage-free version of the same market history
     (eSSVI x 3, 0.38 vol pts from the market).
All methods use the same n (2,000 saved samples; references are drawn with the same n) and 5 draws of the
reference subsample. Output: results/spy/reference_eval.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol import protocol  # noqa: E402

cal = np.load(ROOT / "results/spy/calib_SPY_ESSVIx3_g3e-05.npz")
real, proj = cal["iv_mkt"].astype(float), cal["iv_fit"].astype(float)     # reference: eSSVI x 3 (closest AF fit)
proj2 = np.load(ROOT / "results/spy/calib_SPY_ESSVIx2_g3e-05.npz")["iv_fit"].astype(float)
m, tau = cal["x_grid"].astype(float), cal["tenor_days"].astype(float) / 365.0
N = 2000
rng = np.random.default_rng(0)

methods = {
    "persistence (real day t as sample for t+1)": real[:-1][rng.integers(0, len(real) - 1, N)],
    "eSSVIx3 projection (bootstrap; the AF reference itself)": proj[rng.integers(0, len(proj), N)],
    "eSSVIx2 projection (bootstrap)": proj2[rng.integers(0, len(proj2), N)],
    "Exact LFM (ours, z6)": np.load(ROOT / "results/spy/gen_SPY_ExactLFM_ESSVIx2_z6.npz")["iv"],
    "Exact LFM (ours, z6, flow 512x6)": np.load(ROOT / "results/spy/gen_SPY_ExactLFM_ESSVIx2_z6_fm512.npz")["iv"],
    "Exact LFM (ours, eSSVIx3, z6, flow 512x6)": np.load(ROOT / "results/spy/gen_SPY_ExactLFM_ESSVIx3_z6_fm512.npz")["iv"],
    "Bajalica LFM (official)": np.load(ROOT / "results/spy/bajalica_lfm/samples.npz")["iv"],
    "Jin-Agarwal DDPM (official, conditional)": np.load(ROOT / "results/spy/diffusion/samples_ddpm.npz")["iv"],
}
# VolGAN's saved samples from the 4 Oct run are the first 2,000 of a day-major array (5 draws for each of the
# first 400 days, i.e. 2020-21 only), so they are not representative; baselines/run_volgan.py now saves a
# random subset. Its protocol metrics (5 x 5,000, results/spy/volgan/metrics.json) are unaffected.
for tag, name in (("asd/samples_ASD_base.npz", "Han et al. ASD (official, conditional)"),
                  ("asd_lora/samples_ASD_LoRA.npz", "Han et al. ASD + LoRA (official, conditional)")):
    p = ROOT / "results/spy" / tag
    if p.exists():
        methods[name] = np.load(p)["iv"]

KEYS = ("W1", "SWD", "MMD", "Q99", "W1_level", "W1_term", "W1_skew", "W1_curvature")
out = {}
for name, g in methods.items():
    g = np.asarray(g, float)[:N]
    row = {}
    for ref_name, ref in (("vs_real", real), ("vs_projection", proj)):
        reps = [protocol.report(ref[np.random.default_rng(r).integers(0, len(ref), N)], g, m, tau) for r in range(5)]
        for k in KEYS:
            row[f"{ref_name}_{k}"] = [float(np.mean([x[k] for x in reps])), float(np.std([x[k] for x in reps]))]
    row.update({k: float(v) for k, v in protocol.compliance(g, tau, m).items() if k in ("discrete_all", "bajalica_all")})
    out[name] = row
    print(f"{name:48s} real W1 {row['vs_real_W1'][0]:.3f} SWD {row['vs_real_SWD'][0]:.3f} Q99 {row['vs_real_Q99'][0]:.2f} | "
          f"proj W1 {row['vs_projection_W1'][0]:.3f} SWD {row['vs_projection_SWD'][0]:.3f} Q99 {row['vs_projection_Q99'][0]:.2f} | "
          f"valid {row['discrete_all']:.1f}%", flush=True)
json.dump(out, open(ROOT / "results/spy/reference_eval.json", "w"), indent=1)
