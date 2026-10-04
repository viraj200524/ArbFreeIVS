"""Official conditional DDPM of Jin & Agarwal (github.com/Austinjinc/diffusion-paper-code) on the SPY cube.

Uses the authors' ConditionalUnet, cosine schedule, v-prediction loss, ArbitragePenalties (smile convexity +
total-variance calendar, SNR-weighted), EMA and Trainer unchanged. Adaptations for the Bajalica et al. grid
(16 tenors x 32 moneyness, here laid out as their (moneyness, ttm) = (32, 16)):
  * their U-Net pools / upsamples with stride 3, so the log-normalised surface is edge-padded to (33, 18) and
    the generated surface is cropped back; the padded ttm column repeats the last tenor (zero calendar penalty);
  * their sampler hard-codes a 9 x 9 shape, so `_sample_ddpm` is re-implemented for the padded shape with the
    identical posterior update;
  * scalar condition = their four EWMA trend / volatility features of SPY returns (same alphas); their fifth
    feature, the VIX return, is replaced by the return of the cube's own 30-day ATM vol (no VIX file offline).
Conditioning surfaces as theirs: today's surface plus its 5- and 20-day EWMAs; target = tomorrow's surface.
Chronological 80 / 10 / 10 split, as theirs, for training / validation.

Unconditional evaluation, as for VolGAN (Bajalica et al. protocol): every day is used as a condition,
`--per_day` surfaces each, against the full real cube; `--seeds` sampling seeds.
Run on Kaggle through kaggle/k_job. Output: results/spy/diffusion/{metrics.json, samples_ddpm.npz, model}
"""
import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "baselines_src" / "diffusion-paper-code"))
sys.path.insert(0, str(ROOT.parent / "baselines_src" / "ivs_path_generation" / "src"))
from iv_ddpm.data_loader import TimeSeriesDataset  # noqa: E402
from iv_ddpm.diffusion import Trainer  # noqa: E402
from iv_ddpm.model import ConditionalUnet  # noqa: E402
from constructor_surface_cube import load_cube_npz  # noqa: E402
from niftyvol import protocol  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=int, default=400)
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--per_day", type=int, default=5)
ap.add_argument("--max_cond", type=int, default=0, help="smoke tests only: limit the conditioning days")
a = ap.parse_args()
os.environ.setdefault("SLURM_JOB_ID", "0")                # disables their tqdm bars in the logs
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
out = ROOT / "results" / "spy" / "diffusion"
out.mkdir(parents=True, exist_ok=True)
os.chdir(out)                                    # their Trainer writes models/<run>/ and results/<run>/ here
torch.manual_seed(42)
np.random.seed(42)

sc = load_cube_npz(ROOT / "data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz")
cube = np.transpose(sc.cube, (2, 1, 0)) / 100.0                       # (dates, tau, m) decimals
dates = pd.to_datetime(np.asarray(sc.asof_dates))
m, tenor_days = np.asarray(sc.m_grid, float), np.asarray(sc.tenor_days, float)
tau = tenor_days / 365.0
n, lt, lk = cube.shape
H, W = 33, 18                                                         # padded (moneyness, ttm)

# their scalar features (00_acquire_data.py), VIX return -> 30-day ATM vol return of the cube
px = pd.read_csv(ROOT / "data/external/spy_optionsdx/cube/spy_underlying.csv", index_col=0, parse_dates=True)["close"]
px = px.reindex(dates).ffill()
ret = px.pct_change().fillna(0.0)
atm = pd.Series(cube[:, np.argmin(abs(tenor_days - 30)), np.argmin(abs(m - 1.0))], index=dates)
scal = np.stack([ret.ewm(alpha=0.156, adjust=False).mean(), ret.ewm(alpha=0.118, adjust=False).mean(),
                 (ret ** 2).ewm(alpha=0.3, adjust=False).mean() * 100, (ret ** 2).ewm(alpha=0.15, adjust=False).mean() * 100,
                 atm.pct_change().fillna(0.0)], 1).astype(np.float64)

# their data pipeline (data_loader.get_dataloaders) on the padded (m, ttm) layout
surf = np.transpose(cube, (0, 2, 1))                                  # (dates, m, tau)
surf = np.pad(surf, ((0, 0), (0, H - lk), (0, W - lt)), mode="edge")
flat = pd.DataFrame(surf.reshape(n, -1))
ema_s = flat.ewm(span=5, adjust=False).mean().values.reshape(n, H, W)
ema_l = flat.ewm(span=20, adjust=False).mean().values.reshape(n, H, W)
tr_end, va_end = int(n * 0.8), int(n * 0.8) + int(n * 0.1)
mu = np.log(surf[:tr_end] + 1e-8).mean(0)
sd = np.log(surf[:tr_end] + 1e-8).std(0)
sd[sd == 0] = 1.0
norm = lambda x: torch.from_numpy((np.log(x + 1e-8) - mu) / sd).float().unsqueeze(1)
S, Es, El = norm(surf), norm(ema_s), norm(ema_l)
s_mu, s_sd = scal[:tr_end].mean(0), scal[:tr_end].std(0) + 1e-12
Z = torch.from_numpy((scal - s_mu) / s_sd).float()
ds = lambda i, j: TimeSeriesDataset(S[i:j], Es[i:j], El[i:j], Z[i:j], np.asarray(dates[i:j]))
train_loader = DataLoader(ds(0, tr_end), batch_size=64, shuffle=True)
val_loader = DataLoader(ds(tr_end, va_end), batch_size=64, shuffle=False)
ttm_pad = np.r_[tau, np.repeat(tau[-1], W - lt)]
print(f"days {n}, train {tr_end}, val {va_end - tr_end}, padded grid {H}x{W}, device {dev}", flush=True)

# their default configuration (run_hyper_search.get_config), longer training
cfg = SimpleNamespace(run_name="spy_ddpm", device=dev, c_in=4, c_out=1, n_scalars=5, enc_channels=16,
                      bottle_channels=30, emb_dim=20, noise_steps=500, EMA_beta=0.995, sampler="ddpm",
                      epochs=a.epochs, batch_size=64, lr=a.lr, arbitrage_threshold=0.005, plot_every=10 ** 9, n_samples=1)
os.makedirs(f"models/{cfg.run_name}", exist_ok=True)
os.makedirs(f"results/{cfg.run_name}", exist_ok=True)


class GridTrainer(Trainer):
    def _sample_ddpm(self, cond_surface, cond_ema_short, cond_ema_long, scalars, generator=None):
        """Their stable DDPM sampler (EMA model, v-prediction) for an (H, W) grid instead of 9 x 9."""
        k = cond_surface.shape[0]
        self.ema_model.eval()
        with torch.no_grad():
            x_t = torch.randn((k, self.cfg.c_out, H, W), device=self.device, generator=generator)
            for i in reversed(range(1, self.cfg.noise_steps)):
                t = torch.full((k,), i, device=self.device, dtype=torch.long)
                v = self.ema_model(torch.cat([cond_surface, cond_ema_short, cond_ema_long, x_t], 1), t, scalars)
                alpha_t = self.alpha[t][:, None, None, None]
                ah_t = self.alpha_hat[t][:, None, None, None]
                beta_t = self.beta[t][:, None, None, None]
                ah_prev = self.alpha_hat[t - 1][:, None, None, None]
                pred_x0 = torch.sqrt(ah_t) * x_t - torch.sqrt(1. - ah_t) * v
                mean = (torch.sqrt(ah_prev) * beta_t / (1. - ah_t)) * pred_x0 + \
                       (torch.sqrt(alpha_t) * (1. - ah_prev) / (1. - ah_t)) * x_t
                noise = torch.randn(x_t.shape, device=self.device, generator=generator) if i > 1 else torch.zeros_like(x_t)
                x_t = mean + torch.sqrt((beta_t * (1. - ah_prev)) / (1. - ah_t)) * noise
        return x_t


trainer = GridTrainer(ConditionalUnet(cfg), train_loader, val_loader, cfg, None,
                      {"mean": mu, "std": sd}, m, ttm_pad)
best = trainer.fit()
trainer.ema_model.load_state_dict(torch.load(f"models/{cfg.run_name}/best_loss_model.pt", map_location=dev))
print(f"trained in {(time.time()-t0)/60:.1f} min, best val loss {best:.4f}", flush=True)

real = cube
cond = [x[:-1][:a.max_cond or None].to(dev) for x in (S, Es, El, Z)]                       # condition on every day t -> t+1
res = []
for s in range(a.seeds):
    g = torch.Generator(device=dev).manual_seed(100 + s)
    gen = []
    for _ in range(a.per_day):
        x = trainer._sample_ddpm(*cond, generator=g).squeeze(1).cpu().numpy()
        iv = np.exp(x * sd + mu)[:, :lk, :lt]                          # crop the padding, (days, m, tau)
        gen.append(np.transpose(iv, (0, 2, 1)))                       # (days, tau, m)
    gen = np.concatenate(gen)
    r = protocol.report(real, gen, m, tau)
    r.update(protocol.compliance(gen, tau, m))
    res.append(r)
    print(s, {k: round(v, 3) for k, v in r.items() if k in ("W1", "SWD", "MMD", "Q99", "discrete_all", "bajalica_all")}, flush=True)
    if s == 0:
        np.savez_compressed("samples_ddpm.npz", iv=gen[:2000])
agg = {"JinAgarwal_DDPM": {k: [float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res]))] for k in res[0]},
       "minutes": (time.time() - t0) / 60, "epochs": a.epochs, "best_val_loss": float(best)}
json.dump(agg, open("metrics.json", "w"), indent=1)
print(json.dumps({k: round(v[0], 3) for k, v in agg["JinAgarwal_DDPM"].items()
                  if k in ("W1", "SWD", "MMD", "Q99", "discrete_all")}, indent=1))
