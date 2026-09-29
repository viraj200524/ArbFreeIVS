"""Kaggle GPU job: unconditional generation (task T2) on one protocol for every method.

Methods (representation x density model):
  theta-space (M4, exact by construction):  {NJZB, MRSJ} x {VAE, CFM}
  grid-space  (M1, soft penalty):           GridVAE+penalty, Latent-FM (Brooks et al. 2026), Grid-CFM
  reference:                                calibrated MRSJ / NJZB surfaces (projection floor)

Every method is trained on the same training days (< 2024-07-01), sampled 5 x 5000 times with
different seeds, and scored against the market training surfaces with the same metric suite and
the same static-arbitrage battery. Output: gen_results.json and per-method sample files.
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch


def find(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        raise FileNotFoundError(pattern)
    return hits[0]


ap = argparse.ArgumentParser()
ap.add_argument("--n_gen", type=int, default=5000)
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--cfm_steps", type=int, default=20000)
ap.add_argument("--vae_steps", type=int, default=8000)
ap.add_argument("--gamma", default="0.001")
ap.add_argument("--out", default="/kaggle/working")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
if a.quick:
    a.n_gen, a.seeds, a.cfm_steps, a.vae_steps = 500, 1, 500, 500

code_root = os.path.dirname(os.path.dirname(find("/kaggle/input/**/niftyvol/models.py")))
sys.path.insert(0, code_root)
from niftyvol.models import MRSJ, NJZB, surface_iv, RDT                       # noqa: E402
from niftyvol.generative import VAE, CFM, Standardiser, arbitrage_penalty      # noqa: E402
from niftyvol import arbitrage, metrics                                        # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
SPLIT = np.datetime64("2024-07-01")
results, t_start = {}, time.time()


def log(*x):
    print(f"[{time.time()-t_start:7.0f}s]", *x, flush=True)


# ------------------------------------------------------------------ data
cal = {}
for name in ("MRSJ", "NJZB"):
    f = find(f"/kaggle/input/**/calib_{name}_g{float(a.gamma):g}.npz")
    cal[name] = np.load(f, allow_pickle=True)
z = cal["MRSJ"]
dates, iv_mkt = z["dates"], z["iv_mkt"]
tenor_days, x_grid = z["tenor_days"], z["x_grid"]
train = dates < SPLIT
full = np.all(np.isfinite(iv_mkt), (1, 2))
real = iv_mkt[train & full]                              # evaluation target: complete training surfaces
log(f"train days {train.sum()} (complete {len(real)}), test days {(~train).sum()}")

tenors = torch.as_tensor(tenor_days / 365.0, dtype=RDT)
k = (torch.as_tensor(x_grid, dtype=RDT)[None] * torch.sqrt(tenors)[:, None]).to(dev)
tau_f = tenors.float().to(dev)
k_f = k.float()


def score(name, gens, extra=None):
    """gens: list of (n, S, K) IV arrays, one per seed."""
    reps = []
    for g in gens:
        r = metrics.full_report(real, g, x_grid)
        bat = arbitrage.summarise(arbitrage.check(g, tenor_days, x_grid))
        r.update({f"arb_{k_}": v * 100 for k_, v in bat.items()})
        r["frac_nonfinite"] = float(np.mean(~np.all(np.isfinite(g), (1, 2))) * 100)
        reps.append(r)
    keys = reps[0].keys()
    agg = {k_: (float(np.mean([r[k_] for r in reps])), float(np.std([r[k_] for r in reps]))) for k_ in keys}
    if extra:
        agg.update(extra)
    results[name] = agg
    log(name, {k_: round(v[0], 3) for k_, v in agg.items() if isinstance(v, tuple) and k_ in
               ("W1", "SWD", "MMD", "Q01", "Q99", "arb_all", "arb_durrleman_fd", "arb_calendar")})
    with open(os.path.join(a.out, "gen_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)


def price_theta(model, U, chunk=200):
    out = []
    for s in range(0, U.shape[0], chunk):
        with torch.no_grad():
            out.append(surface_iv(model, U[s:s + chunk].to(dev).double(), k, N=None, Nmax=1024).cpu().numpy())
    return np.concatenate(out)


def continuum_calendar(model, U, chunk=200):
    """Share of samples whose call prices decrease in maturity somewhere on a COMMON k-grid
    (the calendar condition proper, no grid interpolation involved)."""
    from niftyvol.models import cos_otm
    kc = torch.linspace(-0.25, 0.15, 81, dtype=RDT)[None].repeat(len(tenors), 1).to(dev)
    bad = []
    with torch.no_grad():
        for s0 in range(0, U.shape[0], chunk):
            p = cos_otm(model, model.unpack(U[s0:s0 + chunk].to(dev).double()), kc, N=1024).cpu().numpy()
            v = (p[:, 1:] > 1e-7) & (p[:, :-1] > 1e-7)
            bad.append(((np.diff(p, axis=1) < -1e-9) & v).any((1, 2)))
    return float(np.concatenate(bad).mean() * 100)


# ------------------------------------------------------------------ reference: projection floor
for name, M in (("MRSJ", MRSJ), ("NJZB", NJZB)):
    ivf = cal[name]["iv_fit"][train & full]
    score(f"ref_calibrated_{name}", [ivf])


# ------------------------------------------------------------------ theta-space models
def train_vae(X, latent, steps, beta=0.1, lr=1e-3, bs=256, pen=None, dim_hidden=256):
    torch.manual_seed(0)
    vae = VAE(X.shape[1], latent=latent, hidden=dim_hidden, depth=3, beta=beta).to(dev)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        xb = X[torch.randint(0, X.shape[0], (bs,), device=dev)]
        b_eff = beta * min(1.0, it / (0.2 * steps) + 1e-3)          # KL warm-up
        loss, rec, kl, xr = vae.loss(xb, beta=b_eff)
        if pen is not None:
            loss = loss + pen(xr)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sch.step()
        if it % max(1, steps // 5) == 0:
            log(f"  vae it {it} rec {rec.item():.4f} kl {kl.item():.3f}")
    return vae.eval()


def train_cfm(X, steps, lr=1e-3, bs=256, hidden=256, depth=4):
    torch.manual_seed(0)
    cfm = CFM(X.shape[1], hidden=hidden, depth=depth).to(dev)
    opt = torch.optim.AdamW(cfm.parameters(), lr=lr, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.05)
    ema = [p.detach().clone() for p in cfm.parameters()]
    for it in range(steps):
        xb = X[torch.randint(0, X.shape[0], (bs,), device=dev)]
        loss = cfm.loss(xb)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cfm.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for e, p in zip(ema, cfm.parameters()):
                e.mul_(0.999).add_(p.detach(), alpha=0.001)
        if it % max(1, steps // 5) == 0:
            log(f"  cfm it {it} loss {loss.item():.4f}")
    with torch.no_grad():
        for e, p in zip(ema, cfm.parameters()):
            p.copy_(e)
    return cfm.eval()


timing = {}
for name, M in (("MRSJ", MRSJ), ("NJZB", NJZB)):
    model = M(tenors)
    U = torch.as_tensor(cal[name]["U"][train], dtype=torch.float32, device=dev)
    st = Standardiser(U)
    Z = st.fwd(U)
    latent = 8 if name == "MRSJ" else 15                   # NJZB: Ning et al. use 15 latents
    t0 = time.time()
    vae = train_vae(Z, latent, a.vae_steps)
    timing[f"theta_VAE_{name}_train_s"] = time.time() - t0
    t0 = time.time()
    cfm = train_cfm(Z, a.cfm_steps)
    timing[f"theta_CFM_{name}_train_s"] = time.time() - t0
    for dm_name, dm in (("VAE", vae), ("CFM", cfm)):
        gens = []
        for s in range(a.seeds):
            torch.manual_seed(100 + s)
            t0 = time.time()
            zs = dm.sample(a.n_gen, device=dev) if dm_name == "VAE" else dm.sample(a.n_gen, device=dev, steps=64)
            Us = st.inv(zs).double()
            g = price_theta(model, Us)
            timing[f"theta_{dm_name}_{name}_gen_price_s"] = time.time() - t0
            gens.append(g)
            if s == 0:
                cc = continuum_calendar(model, Us[:2000])
                timing[f"theta_{dm_name}_{name}_continuum_calendar_violation_pct"] = cc
                log(f"  continuum calendar violations {name} {dm_name}: {cc:.2f}%")
                np.savez_compressed(os.path.join(a.out, f"gen_theta_{dm_name}_{name}.npz"), iv=g[:2000],
                                    U=Us[:2000].cpu().numpy())
        score(f"theta_{dm_name}_{name}", gens)


# ------------------------------------------------------------------ grid-space baselines
Y = torch.as_tensor(real, dtype=torch.float32, device=dev).reshape(len(real), -1)
gst = Standardiser(Y)
YZ = gst.fwd(Y)
S_, K_ = len(tenor_days), len(x_grid)


def make_pen(lam_fly=1.0, lam_cal=1e3, lam_spr=1e2):
    def pen(xr):
        ivr = gst.inv(xr).reshape(-1, S_, K_)
        fly, calp, spr = arbitrage_penalty(ivr, tau_f, k_f)
        return lam_fly * fly + lam_cal * calp + lam_spr * spr
    return pen


def grid_samples(decode_fn, n):
    with torch.no_grad():
        return gst.inv(decode_fn(n)).reshape(-1, S_, K_).cpu().numpy().astype(np.float64)


# (1) grid VAE with arbitrage penalty (Ackerer-style penalty on a Bergeron-style VAE)
gvae = train_vae(YZ, 6, a.vae_steps, beta=0.01, pen=make_pen())
score("grid_VAE_penalty", [grid_samples(lambda n: gvae.sample(n, device=dev), a.n_gen)
                           for _ in range(a.seeds)])

# (2) latent flow matching (Brooks et al. 2026): arbitrage-regularised VAE (d=6) + CFM on latents
with torch.no_grad():
    mu, _ = gvae.encode(YZ)
lst = Standardiser(mu)
lcfm = train_cfm(lst.fwd(mu), a.cfm_steps, hidden=128, depth=3)
gens = []
for s in range(a.seeds):
    torch.manual_seed(200 + s)
    gens.append(grid_samples(lambda n: gvae.decode(lst.inv(lcfm.sample(n, device=dev, steps=100))), a.n_gen))
np.savez_compressed(os.path.join(a.out, "gen_grid_LFM.npz"), iv=gens[0][:2000])
score("grid_latentFM_Brooks", gens)

# (3) flow matching directly on the 54-point grid, no penalty
gcfm = train_cfm(YZ, a.cfm_steps)
gens = []
for s in range(a.seeds):
    torch.manual_seed(300 + s)
    gens.append(grid_samples(lambda n: gcfm.sample(n, device=dev, steps=64), a.n_gen))
score("grid_CFM", gens)

results["timing"] = timing
results["n_real"] = int(len(real))
with open(os.path.join(a.out, "gen_results.json"), "w") as fh:
    json.dump(results, fh, indent=1)
log("done")
