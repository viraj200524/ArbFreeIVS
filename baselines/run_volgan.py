"""Official VolGAN (Vuletic & Cont 2025, github.com/milenavuletic/VolGAN) on the SPY cube.

Uses the authors' Generator, Discriminator, GradientMatching, TrainLoopNoVal, penalty and smallBS
functions unchanged; only the data loading is replaced (their SPXData reads OptionMetrics files and
downloads prices from Yahoo). Condition / target exactly as in their DataPreprocesssing:
  condition_t = (sqrt(252) r_{t-1}, sqrt(252) r_{t-2}, 21-day realised vol_{t-1}, log IV_{t-1})
  target_t    = (sqrt(252) r_t, log IV_t - log IV_{t-1})
Training settings from their VolGAN-example.py (noise 32, lr 1e-4, batch 100, n_grad 25) with
hidden_dim 32 for the 16 x 32 = 512-node grid (their example used 16 for an 80-node grid).

Unconditional evaluation (as in Bajalica et al., who compare against VolGAN and VolGAN Raw): every
training day is used as a condition, 5 surfaces per day -> ~5,000 samples per seed.
  VolGAN Raw  : the raw samples
  VolGAN      : per day, 50 candidates re-weighted by exp(-beta * arbitrage penalty) (their
                VolGAN_sample), beta = 1 / median penalty, 5 draws
Run on Kaggle through kaggle/k_job. Output: results/spy/volgan/{metrics.json, samples_*.npz}
"""
import argparse
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "baselines_src" / "VolGAN"))
sys.path.insert(0, str(ROOT.parent / "baselines_src" / "ivs_path_generation" / "src"))
import scipy  # noqa: E402

for _n in ("arange", "array", "exp"):                 # removed from the scipy namespace in SciPy >= 1.12;
    if not hasattr(scipy, _n):                        # their VolGAN.py still does `from scipy import arange, ...`
        setattr(scipy, _n, getattr(np, _n))
import VolGAN  # noqa: E402
from constructor_surface_cube import load_cube_npz  # noqa: E402
from niftyvol import protocol  # noqa: E402

def _smallBS_tensor(m, tau, sigma, r):
    """Device-safe copy of VolGAN.smallBS_tensor (identical formula; theirs builds the Normal on the CPU,
    which fails for CUDA inputs)."""
    ncdf = lambda v: 0.5 * torch.erfc(-v / np.sqrt(2.0))
    d1 = (-torch.log(m) + tau * (r + 0.5 * sigma * sigma)) / (sigma * torch.sqrt(tau))
    d2 = d1 - sigma * torch.sqrt(tau)
    price = ncdf(d1) - m * ncdf(d2) * torch.exp(-r * tau)
    price[price <= 0] = 10 ** (-10)
    return price


VolGAN.smallBS_tensor = _smallBS_tensor

# Their TrainLoopNoVal stores per-batch diagnostics as GPU views (`fake[0].detach()`, `condition[0].detach()`),
# each of which keeps its whole parent tensor alive; on this 512-node grid that grows to ~15 GB by epoch
# ~3,600. The lists are never returned, so they are copied to the CPU instead (training is unchanged).
_src = inspect.getsource(VolGAN.TrainLoopNoVal)
_src = _src.replace("fake[0].detach()", "fake[0].detach().cpu()").replace("condition[0].detach()", "condition[0].detach().cpu()")
assert _src.count(".detach().cpu()") == 2
exec(compile(_src, VolGAN.__file__, "exec"), VolGAN.__dict__)

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=10000)
ap.add_argument("--n_grad", type=int, default=25)
ap.add_argument("--hidden", type=int, default=32)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--per_day", type=int, default=5)
ap.add_argument("--candidates", type=int, default=50)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
out = ROOT / "results" / "spy" / "volgan"
out.mkdir(parents=True, exist_ok=True)

sc = load_cube_npz(ROOT / "data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz")
cube = np.transpose(sc.cube, (2, 1, 0)) / 100.0                       # (dates, tau, m) decimals
dates = pd.to_datetime(np.asarray(sc.asof_dates))
m, tenor_days = np.asarray(sc.m_grid, float), np.asarray(sc.tenor_days, float)
tau = tenor_days / 365.0
lt, lk = len(tau), len(m)
px = pd.read_csv(ROOT / "data/external/spy_optionsdx/cube/spy_underlying.csv", index_col=0, parse_dates=True)["close"]
px = px.reindex(dates).ffill().values
log_rtn = np.r_[0.0, np.diff(np.log(px))]
surf = cube.reshape(len(cube), -1)                                     # tau-major = their entangle_kt layout
rv = np.array([np.sqrt(252 / 21) * np.sqrt(np.sum(log_rtn[i - 21:i] ** 2)) for i in range(22, len(log_rtn))])
log_iv_t, log_iv_tm1 = np.log(surf[22:]), np.log(surf[21:-1])
cond = np.concatenate([np.sqrt(252) * log_rtn[21:-1, None], np.sqrt(252) * log_rtn[20:-2, None], rv[:, None], log_iv_tm1], 1)
true = np.concatenate([np.sqrt(252) * log_rtn[22:, None], log_iv_t - log_iv_tm1], 1)
cond_t = torch.tensor(cond, dtype=torch.float, device=dev)
true_t = torch.tensor(true, dtype=torch.float, device=dev)
print(f"pairs {len(cond)}, grid {lt}x{lk}, device {dev}", flush=True)

taus, ms = np.meshgrid(tau, m)
torch.manual_seed(0)
noise_dim = 32
gen = VolGAN.Generator(noise_dim=noise_dim, cond_dim=cond.shape[1], hidden_dim=a.hidden, output_dim=true.shape[1]).to(dev)
disc = VolGAN.Discriminator(in_dim=cond.shape[1] + true.shape[1], hidden_dim=a.hidden).to(dev)
gen_opt = torch.optim.RMSprop(gen.parameters(), lr=1e-4)
disc_opt = torch.optim.RMSprop(disc.parameters(), lr=1e-4)
crit = nn.BCELoss().to(dev)
gen, gen_opt, disc, disc_opt, crit, alpha, beta = VolGAN.GradientMatching(
    gen, gen_opt, disc, disc_opt, crit, cond_t, true_t, m, tau, ms, taus, a.n_grad, 1e-4, 1e-4, 100, noise_dim, dev, lk=lk, lt=lt)
gen, gen_opt, disc, disc_opt, crit = VolGAN.TrainLoopNoVal(
    alpha, beta, gen, gen_opt, disc, disc_opt, crit, cond_t, true_t, m, tau, ms, taus, a.epochs, 1e-4, 1e-4, 100, noise_dim, dev, lk=lk, lt=lt)
torch.save(gen.state_dict(), out / "generator.pt")
print(f"trained in {(time.time()-t0)/60:.1f} min", flush=True)

mP_t, mP_k, mPb_K = VolGAN.penalty_mutau_tensor(m, tenor_days, dev)
m_t = torch.tensor(ms, dtype=torch.float, device=dev)
t_t = torch.tensor(taus, dtype=torch.float, device=dev)


@torch.no_grad()
def draw(n_per_day, seed):
    """Samples (n_days, n_per_day, tau, m) and their arbitrage penalties (n_days, n_per_day)."""
    g = torch.Generator(device=dev).manual_seed(seed)
    gen.eval()
    S, P = [], []
    for _ in range(n_per_day):
        z = torch.randn((len(cond_t), noise_dim), device=dev, generator=g)
        fake = gen(z, cond_t)
        s = torch.exp(fake[:, 1:] + cond_t[:, 3:]).reshape(-1, lt, lk)              # (days, tau, m)
        C = VolGAN.smallBS_tensor(m_t[None].expand(len(s), -1, -1), t_t[None].expand(len(s), -1, -1),
                                  s.permute(0, 2, 1), 0)
        _, _, _, tot = VolGAN.arbitrage_penalty_tensor(C, mP_t[None].expand(len(s), -1, -1),
                                                       mP_k[None].expand(len(s), -1, -1), mPb_K[None].expand(len(s), -1, -1))
        S.append(s.cpu().numpy())
        P.append(tot.cpu().numpy())
    return np.stack(S, 1), np.stack(P, 1)


real = cube
res = {"VolGAN_raw": [], "VolGAN_reweighted": []}
for sd in range(a.seeds):
    raw, _ = draw(a.per_day, 100 + sd)
    raw = raw.reshape(-1, lt, lk)
    cand, pen = draw(a.candidates, 200 + sd)
    beta_rw = 1.0 / max(np.median(pen), 1e-12)
    w = np.exp(-beta_rw * (pen - pen.min(1, keepdims=True)))
    w /= w.sum(1, keepdims=True)
    rng = np.random.default_rng(sd)
    pick = np.stack([rng.choice(a.candidates, a.per_day, p=w[i]) for i in range(len(w))])
    rw = np.take_along_axis(cand, pick[:, :, None, None], axis=1).reshape(-1, lt, lk)
    for name, g in (("VolGAN_raw", raw), ("VolGAN_reweighted", rw)):
        r = protocol.report(real, g, m, tau)
        r.update(protocol.compliance(g, tau, m))
        res[name].append(r)
        print(sd, name, {k: round(v, 3) for k, v in r.items() if k in ("W1", "SWD", "MMD", "Q99", "discrete_all", "bajalica_all")}, flush=True)
        if sd == 0:
            keep = np.random.default_rng(0).permutation(len(g))[:2000]    # samples are day-major: subsample at random
            np.savez_compressed(out / f"samples_{name}.npz", iv=g[keep])
agg = {n: {k: [float(np.mean([r[k] for r in rs])), float(np.std([r[k] for r in rs]))] for k in rs[0]} for n, rs in res.items()}
agg["minutes"] = (time.time() - t0) / 60
json.dump(agg, open(out / "metrics.json", "w"), indent=1)
print(json.dumps({n: {k: round(v[0], 3) for k, v in r.items() if k in ("W1", "SWD", "MMD", "Q99", "discrete_all")}
                  for n, r in agg.items() if isinstance(r, dict)}, indent=1))
