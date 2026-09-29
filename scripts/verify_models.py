"""Load every exported model in models/, sample it and check it reproduces the benchmark.

For each unconditional model: 5,000 samples x 3 seeds -> IV surfaces (priced through the COS engine for the
parameter-space models) -> marginal W1 to the market training surfaces and the share passing the
discrete static-arbitrage battery. Conditional models: one-day-ahead samples for the last training day.
Neural networks run on the GPU when CUDA is available. The float64 COS pricer runs on PRICE_DEV, which
defaults to the CPU: on consumer GPUs (e.g. RTX 3050, FP64 at 1/64 of FP32) pricing 2,000 surfaces took
94 s on the GPU vs 25 s on the CPU. Set PRICE_DEV = DEV on a GPU with full-rate FP64 (A100/H100).
Output: results/models_verification.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol.training import load_model            # noqa: E402
from niftyvol.models import MRSJ, NJZB, surface_iv, RDT  # noqa: E402
from niftyvol import arbitrage                       # noqa: E402


def w1(a, b):
    """Exact Wasserstein-1 between two 1-d empirical distributions (no scipy)."""
    a, b = np.sort(a), np.sort(b)
    v = np.sort(np.concatenate([a, b]))
    fa = np.searchsorted(a, v[:-1], "right") / len(a)
    fb = np.searchsorted(b, v[:-1], "right") / len(b)
    return float(np.sum(np.abs(fa - fb) * np.diff(v)))


DEV = "cuda" if torch.cuda.is_available() else "cpu"      # neural networks
PRICE_DEV = "cpu"                                         # float64 COS pricer (see docstring)
print("device", DEV, torch.cuda.get_device_name(0) if DEV == "cuda" else "")
torch.manual_seed(0)
cal = np.load(ROOT / "results/calibration/calib_MRSJ_g0.001.npz", allow_pickle=True)
dates, iv_mkt = cal["dates"], cal["iv_mkt"]
tenor_days, x = cal["tenor_days"], cal["x_grid"]
train = dates < np.datetime64("2024-07-01")
real = iv_mkt[train & np.all(np.isfinite(iv_mkt), (1, 2))]
bench = json.load(open(ROOT / "results/generation/gen_results.json"))
tenors = torch.as_tensor(tenor_days / 365.0, dtype=RDT)
k = (torch.as_tensor(x, dtype=RDT)[None] * torch.sqrt(tenors)[:, None]).to(PRICE_DEV)
n = 5000
SEEDS = (0, 1, 2)
out = {}


def report(name, draw, bkey):
    """draw() -> IV samples (n, S, K); repeated for every seed."""
    t0, W, P = time.time(), [], []
    for sd in SEEDS:
        torch.manual_seed(sd)
        iv = draw()
        ok = np.all(np.isfinite(iv), (1, 2))
        W.append(w1(real.ravel(), iv[ok].ravel()) * 100)
        P.append(arbitrage.summarise(arbitrage.check(iv[ok], tenor_days, x))["all"] * 100)
    out[name] = dict(W1_mean=round(float(np.mean(W)), 3), W1_sd=round(float(np.std(W)), 3),
                     pass_pct_mean=round(float(np.mean(P)), 2),
                     benchmark_W1=[round(v, 3) for v in bench[bkey]["W1"]],
                     benchmark_pass_pct=[round(v, 2) for v in bench[bkey]["arb_all"]],
                     n_samples=n, seeds=len(SEEDS), seconds=round(time.time() - t0, 1))
    print(name, out[name], flush=True)


for fam, M in (("MRSJ", MRSJ), ("NJZB", NJZB)):
    for kind in ("CFM", "VAE"):
        m, cfg, st = load_model(ROOT / f"models/theta_{kind}_{fam}.pt", device=DEV)

        def draw(m=m, cfg=cfg, st=st, kind=kind, M=M):
            with torch.no_grad():
                z = m.sample(n, steps=cfg.get("sample_steps", 64), device=DEV) if kind == "CFM" else m.sample(n, device=DEV)
                u = st["u"].inv(z).double().to(PRICE_DEV)
                return np.concatenate([surface_iv(M(tenors), u[i:i + 500], k).cpu().numpy() for i in range(0, n, 500)])
        report(f"theta_{kind}_{fam}", draw, f"theta_{kind}_{fam}")

S_, K_ = len(tenor_days), len(x)
gv, _, gst = load_model(ROOT / "models/grid_VAE_penalty.pt", device=DEV)
lf, lcfg, lst = load_model(ROOT / "models/grid_latentFM.pt", device=DEV)
gc, gcfg, gst2 = load_model(ROOT / "models/grid_CFM.pt", device=DEV)
with torch.no_grad():
    report("grid_VAE_penalty", lambda: gst["y"].inv(gv.sample(n, device=DEV)).reshape(-1, S_, K_).double().cpu().numpy(), "grid_VAE_penalty")
    report("grid_latentFM", lambda: gst["y"].inv(gv.decode(lst["latent"].inv(lf.sample(n, steps=lcfg["sample_steps"], device=DEV))))
           .reshape(-1, S_, K_).double().cpu().numpy(), "grid_latentFM_Brooks")
    report("grid_CFM", lambda: gst2["y"].inv(gc.sample(n, steps=gcfg["sample_steps"], device=DEV)).reshape(-1, S_, K_).double().cpu().numpy(),
           "grid_CFM")

# conditional theta model: one-day-ahead scenarios for the last training day
import pandas as pd  # noqa: E402
feat = pd.read_parquet(ROOT / "data/processed/features_NIFTY.parquet").set_index("date").reindex(pd.to_datetime(dates))
F = feat[["ret", "rv5", "rv22", "vix"]].values
t = int(np.where(train)[0][-1])
cm, cfg, cst = load_model(ROOT / "models/cond_theta_CFM_MRSJ.pt", device=DEV)
c = torch.cat([cst["state"].fwd(torch.as_tensor(cal["U"][t:t + 1], dtype=torch.float32)),
               cst["features"].fwd(torch.as_tensor(F[t:t + 1], dtype=torch.float32))], 1).repeat(1000, 1).to(DEV)
with torch.no_grad():
    xs = cm.sample(1000, c=c, steps=cfg["sample_steps"], device=DEV).cpu()
ret = xs[:, 0].numpy() * cfg["ret_scale"]
u1 = torch.as_tensor(cal["U"][t], dtype=RDT)[None] + cst["delta"].inv(xs[:, 1:]).double()
with torch.no_grad():
    iv1 = np.concatenate([surface_iv(MRSJ(tenors), u1[i:i + 250].to(PRICE_DEV), k).cpu().numpy() for i in range(0, 1000, 250)])
out["cond_theta_CFM_MRSJ"] = dict(day=str(dates[t])[:10], ret_quantiles_pct=[round(float(v) * 100, 2) for v in np.quantile(ret, [0.01, 0.5, 0.99])],
                                  atm_1M_quantiles_volpts=[round(float(v) * 100, 2) for v in np.quantile(iv1[:, 2, 5], [0.01, 0.5, 0.99])],
                                  atm_1M_today=round(float(cal["iv_fit"][t, 2, 5]) * 100, 2),
                                  pass_pct=round(arbitrage.summarise(arbitrage.check(iv1, tenor_days, x))["all"] * 100, 2))
print("cond_theta_CFM_MRSJ", out["cond_theta_CFM_MRSJ"])
out["device"] = {"networks": torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", "pricer": PRICE_DEV}
(ROOT / "results" / "models_verification.json").write_text(json.dumps(out, indent=1))
