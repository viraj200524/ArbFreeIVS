"""Official latent flow-matching baseline (Bajalica et al. 2026, arXiv:2608.00616) on our data.

Uses the authors' own code from github.com/DusBaja/ivs_path_generation (cloned next to this repo in
../baselines_src/ivs_path_generation): the arbitrage-regularised VAE `IVS_AE` and the trigonometric
flow-matching velocity network. Their repository ships the *temporal* model; the unconditional model of
the paper is the same construction with no history context and the latent code itself as target, run
with the paper's hyperparameters:
  VAE: z=6, enc (256,128,64), dec (64,128,256), beta 0.01 (warm-up 200), lambda_cal 0.03,
       lambda_but 0.002, lr 2e-3, batch 64, 1,200 epochs; normaliser = 4%/96% quantiles -> [-1, 1]
  FM : velocity MLP (64,128,64), time embedding 32, lr 1e-4, batch 64, 1,200 epochs, 100 Euler steps
Networks run on the local GPU. Output: results/spy/bajalica_lfm/{samples.npz, metrics.json}

    python baselines/run_bajalica_lfm.py --cube data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz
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
EXT = ROOT.parent / "baselines_src" / "ivs_path_generation" / "src"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXT))
from volsurface_latentFM.ivs_autoencoder import IVS_AE, fit_normalizer, normalize, denormalize  # noqa: E402
from volsurface_latentFM.temporal_fm_trigo import ConditionalVelocityMLP, TemporalLatentFlowMatchTrigo  # noqa: E402
from constructor_surface_cube import load_cube_npz  # noqa: E402
from niftyvol import protocol  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cube", default=str(ROOT / "data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz"))
ap.add_argument("--out", default=str(ROOT / "results/spy/bajalica_lfm"))
ap.add_argument("--epochs", type=int, default=1200)
ap.add_argument("--n_gen", type=int, default=5000)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--train_end", default=None, help="optional chronological split date (YYYY-MM-DD)")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
t0 = time.time()
print("device", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")

sc = load_cube_npz(a.cube)
cube = np.transpose(sc.cube, (2, 1, 0))                     # (dates, tenor, moneyness), IV in %
dates = np.asarray(sc.asof_dates).astype("datetime64[D]")
m_grid, tenor_days = np.asarray(sc.m_grid, float), np.asarray(sc.tenor_days, float)
tau = tenor_days / 365.0
ok = np.all(np.isfinite(cube), (1, 2))
cube, dates = cube[ok], dates[ok]
train = np.ones(len(cube), bool) if a.train_end is None else dates < np.datetime64(a.train_end)
X = torch.tensor(cube[train].reshape(train.sum(), -1), dtype=torch.float32)
lo, hi = fit_normalizer(X)
Xn = normalize(X, lo, hi)
print(f"surfaces {len(cube)} (train {train.sum()}), grid {cube.shape[1]}x{cube.shape[2]}, lo/hi {lo:.2f}/{hi:.2f}")

torch.manual_seed(0)
ae = IVS_AE(x_dim=Xn.shape[1], z_dim=6, beta=0.01, lambda_cal=0.03, lambda_but=0.002)
ae.fit(Xn.numpy(), m_grid, tau, n_epochs=a.epochs, batch_size=64, lr=2e-3, warmup_epochs=200,
       patience=10 ** 9, print_every=200, lo=float(lo), hi=float(hi), device=dev)
z = torch.tensor(ae.encode(Xn.numpy(), device=dev), dtype=torch.float32)

torch.manual_seed(0)
net = ConditionalVelocityMLP(z_dim=6, context_lags=0, hidden=(64, 128, 64), t_emb_dim=32).to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
empty = torch.zeros(64, 0, device=dev)
zd = z.to(dev)
for ep in range(1, a.epochs + 1):
    perm = torch.randperm(len(zd), device=dev)
    for i in range(0, len(zd), 64):
        tgt = zd[perm[i:i + 64]]
        s = torch.rand(len(tgt), device=dev)
        x_s, v_t = TemporalLatentFlowMatchTrigo._trigo_interpolate(torch.randn_like(tgt), tgt, s)
        loss = F.mse_loss(net(x_s, s, empty[:len(tgt)]), v_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
    if ep % 200 == 0:
        print(f"  FM epoch {ep} loss {loss.item():.5f}", flush=True)

ae.save(str(out / "ivs_ae.pt"), surf_lo=float(lo), surf_hi=float(hi))
torch.save(net.state_dict(), out / "latent_fm.pt")


@torch.no_grad()
def sample(n, seed, steps=100):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn(n, 6, device=dev, generator=g)
    ctx = torch.zeros(n, 0, device=dev)
    for i in range(steps):
        s = torch.full((n,), i / steps, device=dev)
        x = x + net(x, s, ctx) / steps
    return denormalize(ae.decode(x.cpu().numpy(), device=dev), lo.to(dev), hi.to(dev)).cpu().numpy().reshape(n, *cube.shape[1:])


real = cube[train] / 100.0
reps, gens = [], []
for s in range(a.seeds):
    g = sample(a.n_gen, 1000 + s) / 100.0
    gens.append(g)
    r = protocol.report(real, g, m_grid, tau)
    r.update(protocol.compliance(g, tau, m_grid))
    reps.append(r)
    print("seed", s, {k: round(v, 4) for k, v in r.items() if k in ("W1", "SWD", "Q99", "bajalica_all", "discrete_all")}, flush=True)

agg = {k: [float(np.mean([r[k] for r in reps])), float(np.std([r[k] for r in reps]))] for k in reps[0]}
agg["real_data_compliance"] = protocol.compliance(real, tau, m_grid)
agg["noise_floor"] = protocol.bootstrap_noise_floor(real, n_gen=a.n_gen, reps=10)
agg["minutes"] = (time.time() - t0) / 60
json.dump(agg, open(out / "metrics.json", "w"), indent=1)
np.savez_compressed(out / "samples.npz", iv=gens[0][:2000], m_grid=m_grid, tenor_days=tenor_days)
print(json.dumps({k: v for k, v in agg.items() if k in ("W1", "SWD", "MMD", "Q99", "bajalica_all", "discrete_all",
                                                        "real_data_compliance", "noise_floor")}, indent=1))
