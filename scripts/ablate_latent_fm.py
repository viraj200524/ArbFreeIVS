"""Ablation of the latent flow model of a trained exact LFM (decoder frozen), on the local GPU.

Loads the exact VAE of results/generation_v2/<tag>.pt, encodes the training surfaces, then trains several
flow-matching variants on the latent codes and scores the decoded samples (W1, SWD, level W1, Q99).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent / "baselines_src" / "ivs_path_generation" / "src"))
from niftyvol.essvi import ESSVI, RDT                     # noqa: E402
from niftyvol.mixture import Mixture                      # noqa: E402
from niftyvol.exact_lfm import ExactVAE                   # noqa: E402
from niftyvol.generative import CFM, Standardiser         # noqa: E402
from niftyvol.training import _ema_train                  # noqa: E402
from niftyvol import protocol                             # noqa: E402
from volsurface_latentFM.temporal_fm_trigo import ConditionalVelocityMLP, TemporalLatentFlowMatchTrigo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--calib", default=str(ROOT / "results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz"))
ap.add_argument("--model", default=str(ROOT / "results/generation_v2/ExactLFM_ESSVIx2_z6.pt"))
ap.add_argument("--latent", type=int, default=6)
a = ap.parse_args()
dev = "cuda"
z = np.load(a.calib, allow_pickle=True)
dates, iv = z["dates"], z["iv_mkt"]
td, x = z["tenor_days"], z["x_grid"]
tau = td / 365.0
tr = dates < np.datetime64("2024-07-01")
full = np.all(np.isfinite(iv), (1, 2))
real = iv[tr & full]
base = ESSVI(tau)
dec = Mixture(base, 2, level_index=base.N)
k = torch.as_tensor(x[None] * np.sqrt(tau)[:, None], dtype=RDT, device=dev)
ck = torch.load(a.model, weights_only=False)
U = torch.as_tensor(z["U"][tr], dtype=torch.float32)
vae = ExactVAE(dec, k, 54, U.mean(0), U.std(0).clamp(min=1e-3), latent=a.latent).to(dev)
vae.load_state_dict(ck["vae"])
vae.eval()
Y = iv[tr]
ymu, ysd = np.nanmean(Y, 0), np.nanstd(Y, 0)
yn = torch.as_tensor((np.where(np.isfinite(Y), Y, ymu) - ymu) / ysd, dtype=torch.float32, device=dev).reshape(len(Y), -1)
with torch.no_grad():
    mu, _ = vae.encode(yn)
lst = Standardiser(mu)
Z = lst.fwd(mu)
lev = lambda s: s[:, :, int(np.argmin(np.abs(x)))].mean(1)


def score(zs, name, t0):
    with torch.no_grad():
        g = np.concatenate([vae.decode_iv(lst.inv(zs[i:i + 1000])).cpu().numpy() for i in range(0, len(zs), 1000)])
    r = dict(W1=protocol.w1(real, g) * 100, SWD=protocol.swd(real, g, n_proj=100) * 100,
             level=protocol.w1(lev(real), lev(g)) * 100, Q99=protocol.quantile_errors(real, g, qs=(0.99,))["Q99"] * 100,
             minutes=(time.time() - t0) / 60)
    print(name, {k_: round(v, 3) for k_, v in r.items()}, flush=True)
    return r


res = {}
torch.manual_seed(0)
# perfect latent generator: bootstrap of the real codes (autoencoder floor at n = 5000)
res["bootstrap_codes"] = score(Z[torch.randint(0, len(Z), (5000,), device=dev)], "bootstrap_codes", time.time())

# (a) Bajalica et al. recipe: trigonometric path, MLP (64,128,64), lr 1e-4, batch 64, 1,200 epochs, 100 Euler steps
t0 = time.time()
torch.manual_seed(0)
net = ConditionalVelocityMLP(z_dim=a.latent, context_lags=0, hidden=(64, 128, 64), t_emb_dim=32).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
for ep in range(1200):
    perm = torch.randperm(len(Z), device=dev)
    for i in range(0, len(Z), 64):
        tgt = Z[perm[i:i + 64]]
        s = torch.rand(len(tgt), device=dev)
        xs, vt = TemporalLatentFlowMatchTrigo._trigo_interpolate(torch.randn_like(tgt), tgt, s)
        loss = F.mse_loss(net(xs, s, torch.zeros(len(tgt), 0, device=dev)), vt)
        opt.zero_grad()
        loss.backward()
        opt.step()
with torch.no_grad():
    xx = torch.randn(5000, a.latent, device=dev)
    for i in range(100):
        xx = xx + net(xx, torch.full((5000,), i / 100, device=dev), torch.zeros(5000, 0, device=dev)) / 100
res["trig_bajalica_recipe"] = score(xx, "trig_bajalica_recipe", t0)

# (b) our CFM, longer / larger
for name, kw in [("cfm_256x4_60k", dict(hidden=256, depth=4, steps=60000, lr=5e-4)),
                 ("cfm_512x6_40k", dict(hidden=512, depth=6, steps=40000, lr=3e-4))]:
    t0 = time.time()
    torch.manual_seed(0)
    m = CFM(a.latent, hidden=kw["hidden"], depth=kw["depth"]).to(dev)
    m = _ema_train(m, lambda: m.loss(Z[torch.randint(0, len(Z), (256,), device=dev)]), kw["steps"], kw["lr"], {})
    res[name] = score(m.sample(5000, device=dev, steps=128), name, t0)
json.dump(res, open(ROOT / "results/generation_v2/ablate_latent_fm.json", "w"), indent=1)
