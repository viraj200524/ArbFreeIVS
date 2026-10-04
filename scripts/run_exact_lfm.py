"""Train and evaluate exact latent flow matching (niftyvol/exact_lfm.py) on the local GPU.

    python scripts/run_exact_lfm.py --calib results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz --mix 2
Same protocol as run_generative_v2.py (NIFTY training surfaces, 5 seeds x 5,000 samples).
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
from niftyvol.essvi import ESSVI, RDT            # noqa: E402
from niftyvol.mixture import Mixture             # noqa: E402
from niftyvol.exact_lfm import ExactVAE          # noqa: E402
from niftyvol.generative import Standardiser     # noqa: E402
from niftyvol.training import train_cfm, save_model  # noqa: E402
from niftyvol import arbitrage, protocol         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--calib", required=True)
ap.add_argument("--mix", type=int, default=2)
ap.add_argument("--latent", type=int, default=6)
ap.add_argument("--epochs", type=int, default=1200)
ap.add_argument("--anchor", type=float, default=0.01)
ap.add_argument("--fm_steps", type=int, default=20000)
ap.add_argument("--ot", action="store_true")
ap.add_argument("--n_gen", type=int, default=5000)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--tag", default=None)
ap.add_argument("--train_seed", type=int, default=0, help="seed of VAE and flow training (sampling seeds are separate)")
ap.add_argument("--market", default="nifty", choices=["nifty", "spy"])
ap.add_argument("--complete_only", action="store_true", help="train only on surfaces with every grid node (as the grid baselines)")
ap.add_argument("--fm_hidden", type=int, default=256)
ap.add_argument("--fm_depth", type=int, default=4)
ap.add_argument("--fm_lr", type=float, default=1e-3)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
torch.manual_seed(a.train_seed)
np.random.seed(a.train_seed)

z = np.load(a.calib, allow_pickle=True)
U_all, dates, iv_mkt = z["U"], z["dates"], z["iv_mkt"]
tenor_days, x = z["tenor_days"], z["x_grid"]
tau = tenor_days / 365.0
if a.market == "nifty":
    train = dates < np.datetime64("2024-07-01")
    kgrid = x[None, :] * np.sqrt(tau)[:, None]
else:                                    # Bajalica et al. protocol: train and evaluate on every surface
    train = np.ones(len(dates), bool)
    kgrid = np.log(x)[None, :].repeat(len(tau), 0)
real = iv_mkt[train & np.all(np.isfinite(iv_mkt), (1, 2))]
if a.complete_only:
    train = train & np.all(np.isfinite(iv_mkt), (1, 2))
base = ESSVI(tau)
dec = base if a.mix == 1 else Mixture(base, M=a.mix, level_index=base.N)
k = torch.as_tensor(kgrid, dtype=RDT, device=dev)

Y = iv_mkt[train]
mask = np.isfinite(Y)
ymu = np.nanmean(Y, 0)
ysd = np.nanstd(Y, 0)
Yf = np.where(mask, Y, ymu)
yn = torch.as_tensor((Yf - ymu) / ysd, dtype=torch.float32, device=dev).reshape(len(Y), -1)
iv_t = torch.as_tensor(Yf, dtype=RDT, device=dev)
m_t = torch.as_tensor(mask, device=dev)
ysd_t = torch.as_tensor(ysd, dtype=RDT, device=dev)
Ua = torch.as_tensor(U_all[train], dtype=torch.float32, device=dev)
vae = ExactVAE(dec, k, n_nodes=yn.shape[1], u_mean=Ua.mean(0), u_std=Ua.std(0).clamp(min=1e-3),
               latent=a.latent).to(dev)
opt = torch.optim.Adam(vae.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
n = len(yn)
for ep in range(1, a.epochs + 1):
    perm = torch.randperm(n, device=dev)
    beta = vae.beta * min(1.0, ep / 200)
    tot = recs = 0.0
    for i in range(0, n, 64):
        b = perm[i:i + 64]
        loss, rec, kl = vae.loss(yn[b], iv_t[b], m_t[b], None, ysd_t, u_anchor=Ua[b], anchor_w=a.anchor, beta=beta)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 5.0)
        opt.step()
        tot += loss.item()
        recs += rec.item()
    sched.step()
    if ep % 100 == 0 or ep == 1:
        print(f"epoch {ep:5d}  loss {tot/(n/64):.4f}  recon (std units, summed over nodes) {recs/(n/64):.4f}  "
              f"{time.time()-t0:.0f}s", flush=True)

with torch.no_grad():
    mu, _ = vae.encode(yn)
    rec_iv = vae.decode_iv(mu).cpu().numpy()
rmse = float(np.sqrt(np.nanmean(np.where(mask, rec_iv - Y, np.nan) ** 2)) * 100)
print(f"reconstruction RMSE through the exact decoder: {rmse:.3f} vol pts", flush=True)

lst = Standardiser(mu)
fm = train_cfm(lst.fwd(mu), a.fm_steps, hidden=a.fm_hidden, depth=a.fm_depth, lr=a.fm_lr, device=dev, ot=a.ot, seed=a.train_seed)
tag = a.tag or f"ExactLFM_ESSVIx{a.mix}_z{a.latent}{'_OT' if a.ot else ''}"
out = ROOT / "results" / ("generation_v2" if a.market == "nifty" else "spy")
out.mkdir(parents=True, exist_ok=True)
torch.save({"vae": vae.state_dict(), "latent_std": {"mu": lst.mu.cpu(), "sd": lst.sd.cpu()}, "fm": fm.state_dict(),
            "config": vars(a), "y_stats": {"mu": ymu, "sd": ysd}}, out / f"{tag}.pt")


def shape(iv):
    atm, put, call = int(np.argmin(np.abs(x))), x < -0.1, x > 0.1
    lev = iv[:, :, atm].mean(1)
    pw, cw = iv[:, :, put].mean((1, 2)), iv[:, :, call].mean((1, 2))
    return dict(level=lev, term=iv[:, -1, atm] - iv[:, 0, atm], skew=pw - cw, curvature=0.5 * (pw + cw) - lev)


reps = []
for s in range(a.seeds):
    torch.manual_seed(100 + s)
    with torch.no_grad():
        zz = lst.inv(fm.sample(a.n_gen, device=dev, steps=128))
        g = np.concatenate([vae.decode_iv(zz[i:i + 1000]).cpu().numpy() for i in range(0, a.n_gen, 1000)])
    g = g[np.all(np.isfinite(g), (1, 2))]
    if a.market == "nifty":
        r = dict(W1=protocol.w1(real, g) * 100, SWD=protocol.swd(real, g) * 100, MMD=protocol.mmd_rbf(real, g) * 1e3)
        r.update({q: v * 100 for q, v in protocol.quantile_errors(real, g, qs=(0.01, 0.99)).items()})
        sa, sb = shape(real), shape(g)
        r.update({f"W1_{nm}": protocol.w1(sa[nm], sb[nm]) * 100 for nm in sa})
        r.update({f"pass_{nm}": v * 100 for nm, v in arbitrage.summarise(arbitrage.check(g, tenor_days, x)).items()})
    else:
        r = protocol.report(real, g, x, tau)
        r.update(protocol.compliance(g, tau, x))
        r["pass_all"] = r["discrete_all"]
    r["band_coverage_98"] = float(np.mean((real >= np.quantile(g, 0.01, 0)) & (real <= np.quantile(g, 0.99, 0))))
    reps.append(r)
    print("seed", s, {nm: round(v, 3) for nm, v in r.items() if nm in ("W1", "SWD", "MMD", "Q01", "Q99", "W1_level", "pass_all")}, flush=True)
    if s == 0:
        np.savez_compressed(out / f"gen_{tag}.npz", iv=g[:2000])
agg = {nm: [float(np.mean([r[nm] for r in reps])), float(np.std([r[nm] for r in reps]))] for nm in reps[0]}
agg["recon_rmse_volpts"] = rmse
agg["minutes"] = (time.time() - t0) / 60
res_file = out / "gen_results_v2.json"
allres = json.load(open(res_file)) if res_file.exists() else {}
allres[tag] = agg
json.dump(allres, open(res_file, "w"), indent=1)
print(json.dumps({tag: {nm: [round(v[0], 3), round(v[1], 3)] for nm, v in agg.items() if isinstance(v, list)}}, indent=1))
