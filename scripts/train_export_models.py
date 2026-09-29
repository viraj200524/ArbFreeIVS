"""Kaggle GPU job: retrain every density model with the benchmark settings and export the weights.

Unconditional (run_generative.py settings, training period < 2024-07-01):
  theta_VAE_{MRSJ,NJZB}.pt, theta_CFM_{MRSJ,NJZB}.pt   parameter-space models
  grid_VAE_penalty.pt, grid_latentFM.pt, grid_CFM.pt   grid baselines
Conditional one-day-ahead (run_risk.py settings, condition noise from risk_sigma.json):
  cond_theta_CFM_MRSJ.pt, cond_grid_CFM.pt
Each file holds the state dict, the architecture config and the standardisation statistics needed to
map samples back to parameters / surfaces (see niftyvol.training.load_model and notebooks/).
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


code_root = os.path.dirname(os.path.dirname(find("/kaggle/input/**/niftyvol/models.py")))
sys.path.insert(0, code_root)
from niftyvol.models import RDT                                                   # noqa: E402
from niftyvol.generative import Standardiser, arbitrage_penalty                   # noqa: E402
from niftyvol.training import train_vae, train_cfm, train_ccfm, save_model, write_manifest  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = "/kaggle/working/models"
os.makedirs(OUT, exist_ok=True)
SPLIT = np.datetime64("2024-07-01")
t0 = time.time()
manifest = {}


def log(*x):
    print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)


cal = {n: np.load(find(f"/kaggle/input/**/calib_{n}_g0.001.npz"), allow_pickle=True) for n in ("MRSJ", "NJZB")}
dates, iv_mkt, iv_fit = cal["MRSJ"]["dates"], cal["MRSJ"]["iv_mkt"], cal["MRSJ"]["iv_fit"]
tenor_days, x_grid = cal["MRSJ"]["tenor_days"], cal["MRSJ"]["x_grid"]
train = dates < SPLIT
full = np.all(np.isfinite(iv_mkt), (1, 2))
S_, K_ = len(tenor_days), len(x_grid)
common = dict(train_end="2024-06-30", tenor_days=tenor_days.tolist(), x_grid=x_grid.tolist())

# ------------------------------------------------------------------ theta-space, unconditional
for name in ("MRSJ", "NJZB"):
    U = torch.as_tensor(cal[name]["U"][train], dtype=torch.float32, device=dev)
    st = Standardiser(U)
    Z = st.fwd(U)
    latent = 8 if name == "MRSJ" else 15
    vae = train_vae(Z, latent, 8000, device=dev)
    save_model(f"{OUT}/theta_VAE_{name}.pt", vae, "vae",
               dict(dim=U.shape[1], latent=latent, hidden=256, beta=0.1, family=name, space="theta", **common), {"u": st})
    cfm = train_cfm(Z, 20000, device=dev)
    save_model(f"{OUT}/theta_CFM_{name}.pt", cfm, "cfm",
               dict(dim=U.shape[1], hidden=256, depth=4, family=name, space="theta", sample_steps=64, **common), {"u": st})
    manifest[f"theta_VAE_{name}"] = manifest[f"theta_CFM_{name}"] = f"{name} parameters, {U.shape[1]} dims"
    log("theta models", name)

# ------------------------------------------------------------------ grid baselines
real = iv_mkt[train & full]
Y = torch.as_tensor(real, dtype=torch.float32, device=dev).reshape(len(real), -1)
gst = Standardiser(Y)
YZ = gst.fwd(Y)
tenors = torch.as_tensor(tenor_days / 365.0, dtype=RDT)
kf = (torch.as_tensor(x_grid, dtype=RDT)[None] * torch.sqrt(tenors)[:, None]).float().to(dev)
tf = tenors.float().to(dev)


def pen(xr):
    ivr = gst.inv(xr).reshape(-1, S_, K_)
    fly, calp, spr = arbitrage_penalty(ivr, tf, kf)
    return 1.0 * fly + 1e3 * calp + 1e2 * spr


gvae = train_vae(YZ, 6, 8000, beta=0.01, pen=pen, device=dev)
save_model(f"{OUT}/grid_VAE_penalty.pt", gvae, "vae", dict(dim=54, latent=6, hidden=256, beta=0.01, space="grid", **common),
           {"y": gst})
with torch.no_grad():
    mu, _ = gvae.encode(YZ)
lst = Standardiser(mu)
lcfm = train_cfm(lst.fwd(mu), 20000, hidden=128, depth=3, device=dev)
save_model(f"{OUT}/grid_latentFM.pt", lcfm, "cfm",
           dict(dim=6, hidden=128, depth=3, space="grid_latent", decoder="grid_VAE_penalty.pt", sample_steps=100, **common),
           {"latent": lst, "y": gst})
gcfm = train_cfm(YZ, 20000, device=dev)
save_model(f"{OUT}/grid_CFM.pt", gcfm, "cfm", dict(dim=54, hidden=256, depth=4, space="grid", sample_steps=64, **common),
           {"y": gst})
manifest.update(grid_VAE_penalty="54-node IV grid", grid_latentFM="6-d latent of grid_VAE_penalty", grid_CFM="54-node IV grid")
log("grid models")

# ------------------------------------------------------------------ conditional (risk study)
feat = pd.read_parquet(find("/kaggle/input/**/features_NIFTY.parquet")).set_index("date").reindex(pd.to_datetime(dates))
F = feat[["ret", "rv5", "rv22", "vix"]].values.astype(np.float64)
U_all = cal["MRSJ"]["U"]
iv_m = np.where(np.isfinite(iv_mkt), iv_mkt, iv_fit)
Y_all = iv_m.reshape(len(dates), -1)
gap = np.diff(dates.astype("datetime64[D]").astype(np.int64))
ok = (gap <= 5) & np.all(np.isfinite(F[:-1]), 1) & np.isfinite(F[1:, 0])
t_idx = np.where(ok)[0]
tr = t_idx[dates[t_idx] < SPLIT]
sig = json.load(open(find("/kaggle/input/**/scripts/risk_sigma.json")))
f32 = lambda a_: torch.as_tensor(a_, dtype=torch.float32)
Fz, Uz, Yz = Standardiser(f32(F[tr])), Standardiser(f32(U_all[tr])), Standardiser(f32(Y_all[tr]))
dUz, dYz = Standardiser(f32(U_all[tr + 1] - U_all[tr])), Standardiser(f32(Y_all[tr + 1] - Y_all[tr]))
for kind, Sz, dz, A in (("theta", Uz, dUz, U_all), ("grid", Yz, dYz, Y_all)):
    c = torch.cat([Sz.fwd(f32(A[tr])), Fz.fwd(f32(F[tr]))], 1)
    x = torch.cat([f32(F[tr + 1, :1] / 0.01), dz.fwd(f32(A[tr + 1] - A[tr]))], 1)
    m = train_ccfm(c, x, 6000, sig[kind]["best"], device=dev)
    fn = "cond_theta_CFM_MRSJ.pt" if kind == "theta" else "cond_grid_CFM.pt"
    save_model(f"{OUT}/{fn}", m, "cfm",
               dict(dim=x.shape[1], hidden=256, depth=3, cond_dim=c.shape[1], space=f"cond_{kind}", cond_noise=sig[kind]["best"],
                    ret_scale=0.01, cond_layout=f"[standardised {'u_t' if kind == 'theta' else 'surface_t'}, (ret, rv5, rv22, vix)]",
                    target_layout="[ret_{t+1}/0.01, standardised change]", sample_steps=32, **common),
               {"state": Sz, "features": Fz, "delta": dz})
    manifest[fn[:-3]] = f"one-day-ahead joint (return, {kind} change), condition noise {sig[kind]['best']}"
    log("conditional", kind)

write_manifest(OUT, manifest)
log("done", sorted(os.listdir(OUT)))
