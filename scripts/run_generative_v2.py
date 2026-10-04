"""Unconditional generation with the new exact decoders (WS1/WS3), on the local GPU.

Decoders: global eSSVI and mixture-of-eSSVI (calibrated by scripts/calibrate_essvi.py). Density model:
flow matching (optionally minibatch-OT coupled) on standardised parameters. Scored against the same
complete NIFTY training surfaces and with the same metric definitions as results/generation/gen_results.json
(numpy implementations from niftyvol.protocol; shape factors on the x-grid as in niftyvol.metrics).

    python scripts/run_generative_v2.py --calib results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz --mix 2 --ot
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol.essvi import ESSVI, RDT          # noqa: E402
from niftyvol.mixture import Mixture           # noqa: E402
from niftyvol.generative import Standardiser   # noqa: E402
from niftyvol.training import train_cfm, train_vae, save_model  # noqa: E402
from niftyvol import arbitrage, protocol       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--calib", required=True)
ap.add_argument("--mix", type=int, default=1)
ap.add_argument("--ot", action="store_true")
ap.add_argument("--density", default="cfm", choices=["cfm", "vae"])
ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--n_gen", type=int, default=5000)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--tag", default=None)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()

z = np.load(a.calib, allow_pickle=True)
U_all, dates, iv_mkt = z["U"], z["dates"], z["iv_mkt"]
tenor_days, x = z["tenor_days"], z["x_grid"]
tau = tenor_days / 365.0
train = dates < np.datetime64("2024-07-01")
real = iv_mkt[train & np.all(np.isfinite(iv_mkt), (1, 2))]
base = ESSVI(tau)
model = base if a.mix == 1 else Mixture(base, M=a.mix, level_index=base.N)
k = torch.as_tensor(x[None, :] * np.sqrt(tau)[:, None], dtype=RDT, device=dev)

U = torch.as_tensor(U_all[train], dtype=torch.float32, device=dev)
st = Standardiser(U)
Z = st.fwd(U)
if a.density == "cfm":
    net = train_cfm(Z, a.steps, device=dev, ot=a.ot)
else:
    net = train_vae(Z, 8, 8000, device=dev)
tag = a.tag or f"ESSVI{'' if a.mix == 1 else f'x{a.mix}'}_{a.density.upper()}{'_OT' if a.ot else ''}"
out = ROOT / "results" / "generation_v2"
out.mkdir(parents=True, exist_ok=True)
save_model(out / f"{tag}.pt", net, a.density, dict(dim=U.shape[1], hidden=256, depth=4, latent=8,
           decoder=f"ESSVI x{a.mix}", ot=a.ot, tenor_days=tenor_days.tolist(), x_grid=x.tolist()), {"u": st})
print(f"trained {tag} in {time.time()-t0:.0f}s", flush=True)


def shape(iv):
    atm, put, call = int(np.argmin(np.abs(x))), x < -0.1, x > 0.1
    lev = iv[:, :, atm].mean(1)
    pw, cw = iv[:, :, put].mean((1, 2)), iv[:, :, call].mean((1, 2))
    return dict(level=lev, term=iv[:, -1, atm] - iv[:, 0, atm], skew=pw - cw, curvature=0.5 * (pw + cw) - lev)


reps = []
for s in range(a.seeds):
    torch.manual_seed(100 + s)
    with torch.no_grad():
        zz = net.sample(a.n_gen, device=dev, steps=64) if a.density == "cfm" else net.sample(a.n_gen, device=dev)
        u = st.inv(zz).double()
        g = np.concatenate([model.surface_iv(u[i:i + 1000], k).cpu().numpy() for i in range(0, a.n_gen, 1000)])
    ok = np.all(np.isfinite(g), (1, 2))
    g = g[ok]
    r = dict(W1=protocol.w1(real, g) * 100, SWD=protocol.swd(real, g) * 100, MMD=protocol.mmd_rbf(real, g) * 1e3)
    r.update({q: v * 100 for q, v in protocol.quantile_errors(real, g, qs=(0.01, 0.99)).items()})
    sa, sb = shape(real), shape(g)
    r.update({f"W1_{n}": protocol.w1(sa[n], sb[n]) * 100 for n in sa})
    bat = arbitrage.summarise(arbitrage.check(g, tenor_days, x))
    r.update({f"pass_{n}": v * 100 for n, v in bat.items()})
    r["band_coverage_98"] = float(np.mean((real >= np.quantile(g, 0.01, 0)) & (real <= np.quantile(g, 0.99, 0))))
    reps.append(r)
    print("seed", s, {n: round(v, 3) for n, v in r.items() if n in ("W1", "SWD", "MMD", "Q99", "W1_curvature", "pass_all")}, flush=True)
    if s == 0:
        np.savez_compressed(out / f"gen_{tag}.npz", iv=g[:2000])
agg = {n: [float(np.mean([r[n] for r in reps])), float(np.std([r[n] for r in reps]))] for n in reps[0]}
agg["minutes"] = (time.time() - t0) / 60
res_file = out / "gen_results_v2.json"
allres = json.load(open(res_file)) if res_file.exists() else {}
allres[tag] = agg
json.dump(allres, open(res_file, "w"), indent=1)
print(json.dumps({tag: {n: [round(v[0], 3), round(v[1], 3)] for n, v in agg.items() if isinstance(v, list)}}, indent=1))
