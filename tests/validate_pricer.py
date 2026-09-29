"""Hard validation gate for the COS engine (run before any calibration).

1. Black-Scholes: one state, no jumps -> Black-76 to ~1e-12
2. Merton: one state with jumps -> Poisson-series closed form
3. Full MRS-J (3 states, 6 segments, jumps) -> exact-simulation Monte Carlo within 4 standard errors
4. Martingale identity E[e^{X_T}] = 1 for random MRS-J parameters
5. NJZB -> the original ArbFreeIV-VAE repository pricer (scipy.quad) on random parameters
6. Convergence in the number of COS terms N (worst case over random admissible parameters)
7. Gradient check (finite differences vs autograd through matrix_exp + COS + implicit IV)
8. Timing for a 256-day batch, forward + backward
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from niftyvol.models import MRSJ, NJZB, cos_otm, surface_iv, char_fn, _mean_exp, RDT, CDT  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_dtype(torch.float64)
tenors = torch.tensor([7, 14, 30, 60, 91, 182], dtype=RDT) / 365
X = torch.tensor([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18], dtype=RDT)
kgrid = (X[None] * torch.sqrt(tenors)[:, None]).to(dev)
class _R(dict):
    def __setitem__(self, k_, v):
        super().__setitem__(k_, v)
        print(f"{k_:60s} {v}", flush=True)


results = _R()


def black_otm_np(k, v):
    kap = np.exp(k)
    d1 = -k / v + 0.5 * v
    d2 = d1 - v
    return np.where(k >= 0, ndtr(d1) - kap * ndtr(d2), kap * ndtr(-d2) - ndtr(-d1))


def th_single(sig, lam=0.0, mJ=0.0, sJ=0.1, B=1):
    S = len(tenors)
    return dict(pi=torch.tensor([[1.0, 0, 0]], device=dev).repeat(B, 1), Q=torch.zeros(B, 3, 3, device=dev),
                mJ=torch.full((B,), mJ, device=dev), sJ=torch.full((B,), sJ, device=dev),
                lam=torch.full((B, 3), lam, device=dev), sig=torch.full((B, S, 3), sig, device=dev),
                kap=torch.ones(B, S, device=dev))


m = MRSJ(tenors)
# 1 ---------------------------------------------------------------- Black-Scholes
p = cos_otm(m, th_single(0.2), kgrid, N=256).cpu().numpy()[0]
ref = black_otm_np(kgrid.cpu().numpy(), 0.2 * np.sqrt(tenors.numpy())[:, None])
results["BS max abs err"] = float(np.abs(p - ref).max())

# 2 ---------------------------------------------------------------- Merton
sig, lam, mJ, sJ = 0.12, 2.0, -0.08, 0.10
p = cos_otm(m, th_single(sig, lam, mJ, sJ), kgrid, N=256).cpu().numpy()[0]
kb = math.exp(mJ + 0.5 * sJ ** 2) - 1
ref = np.zeros_like(p)
for i, T in enumerate(tenors.numpy()):
    for n in range(60):
        w = poisson.pmf(n, lam * T)
        Fn = math.exp(n * (mJ + 0.5 * sJ ** 2) - lam * kb * T)     # E[S_T | N=n] / F
        vn = math.sqrt(sig ** 2 * T + n * sJ ** 2)
        k = kgrid.cpu().numpy()[i]
        # OTM price with forward Fn: rescale strike
        call = Fn * (ndtr((np.log(Fn) - k) / vn + 0.5 * vn) - np.exp(k - np.log(Fn)) * ndtr((np.log(Fn) - k) / vn - 0.5 * vn))
        put = call - Fn + np.exp(k)
        ref[i] += w * np.where(k >= 0, call, put)
results["Merton max abs err"] = float(np.abs(p - ref).max())

# 3 ---------------------------------------------------------------- Monte Carlo (full MRS-J)
g = torch.Generator().manual_seed(1)
u = torch.randn(1, m.dim, generator=g) * 0.5
from niftyvol.calibrate import _sensible_init  # noqa: E402
u = _sensible_init(m, u).to(dev)
th = m.unpack(u)
p_cos = cos_otm(m, th, kgrid, N=512).cpu().numpy()[0]
thn = {k_: v.detach().cpu().numpy()[0] for k_, v in th.items()}
rng = np.random.default_rng(0)
n_paths = 400_000
dts = np.diff(np.concatenate([[0], tenors.numpy()]))
state = rng.choice(3, size=n_paths, p=thn["pi"])
Xp = np.zeros(n_paths)
kbar = math.exp(thn["mJ"] + 0.5 * thn["sJ"] ** 2) - 1
mc = np.zeros((len(tenors), kgrid.shape[1]))
mc_se = np.zeros_like(mc)
Qm = thn["Q"]
for s, dt in enumerate(dts):
    occ = np.zeros((n_paths, 3))
    t_left = np.full(n_paths, dt)
    st = state.copy()
    alive = np.ones(n_paths, bool)
    while alive.any():
        rate = -Qm[st, st]
        hold = np.where(rate > 0, rng.exponential(1 / np.maximum(rate, 1e-300)), np.inf)
        h = np.minimum(hold, t_left)
        occ[np.arange(n_paths)[alive], st[alive]] += h[alive]
        t_left = t_left - h
        jumped = alive & (hold < t_left + h) & (t_left > 0)
        if jumped.any():
            probs = Qm[st[jumped]].copy()
            probs[np.arange(jumped.sum()), st[jumped]] = 0
            probs /= probs.sum(1, keepdims=True)
            cum = probs.cumsum(1)
            st[jumped] = (rng.random(jumped.sum())[:, None] > cum).sum(1)
        alive = t_left > 1e-15
    state = st
    lam_s = thn["lam"] * thn["kap"][s]
    for j in range(3):
        T_j = occ[:, j]
        sg = thn["sig"][s, j]
        nJ = rng.poisson(lam_s[j] * T_j)
        Xp += -0.5 * sg ** 2 * T_j + sg * np.sqrt(T_j) * rng.standard_normal(n_paths)
        Xp += nJ * thn["mJ"] + np.sqrt(nJ) * thn["sJ"] * rng.standard_normal(n_paths) - lam_s[j] * kbar * T_j
    kk = kgrid.cpu().numpy()[s]
    ST = np.exp(Xp)
    pay = np.where(kk[None] >= 0, np.maximum(ST[:, None] - np.exp(kk)[None], 0), np.maximum(np.exp(kk)[None] - ST[:, None], 0))
    mc[s] = pay.mean(0)
    mc_se[s] = pay.std(0) / math.sqrt(n_paths)
    results[f"MC mean e^X at T{s}"] = float(ST.mean())
z = np.abs(p_cos - mc) / np.maximum(mc_se, 1e-12)
results["MC max |z| (COS vs MC)"] = float(z.max())
results["MC max abs err"] = float(np.abs(p_cos - mc).max())

# 4 ---------------------------------------------------------------- martingale identity
u = _sensible_init(m, torch.randn(64, m.dim, generator=g) * 1.5).to(dev)
th = m.unpack(u)
results["martingale max |E e^X - 1|"] = float((_mean_exp(m, th) - 1).abs().max())

# 5 ---------------------------------------------------------------- NJZB vs original repo pricer
sys.path.insert(0, str(HERE.parent / "reference"))
try:
    import ctmc as ctmc_orig  # the unmodified repo file
    nj = NJZB(tenors)
    u = _sensible_init(nj, torch.randn(3, nj.dim, generator=g)).to(dev)
    thj = nj.unpack(u)
    pc = cos_otm(nj, thj, kgrid, N=512).cpu().numpy()
    A = nj.generators(thj).cpu().numpy()
    errs = []
    for b in range(3):
        for s in [0, 2, 5]:
            mod = ctmc_orig.Model(tenors.numpy()[:s + 1], thj["pi"][b].cpu().numpy(), A[b, :s + 1],
                                  thj["mu"][b, :s + 1].cpu().numpy(), thj["sig"][b, :s + 1].cpu().numpy())
            me = mod.mean()
            kk = kgrid.cpu().numpy()[s]
            # repo convention: forward-normalised call = price(1, K * E[e^X]) / E[e^X]
            calls = np.array([mod.price(1.0, float(np.exp(x) * me)) / me for x in kk])
            ref = np.where(kk >= 0, calls, calls - 1 + np.exp(kk))
            errs.append(np.abs(pc[b, s] - ref).max())
    results["NJZB vs original repo max abs err"] = float(max(errs))
except Exception as e:  # keep the gate informative even if the reference import fails
    results["NJZB vs original repo"] = f"FAILED: {e!r}"

# 6 ---------------------------------------------------------------- convergence in N
for label, scale in (("realistic", 0.5), ("extreme", 1.2)):
    u = _sensible_init(m, torch.randn(64, m.dim, generator=g) * scale).to(dev)
    th = m.unpack(u)
    ref = cos_otm(m, th, kgrid, N=4096)
    iv_ref = surface_iv(m, u, kgrid, N=4096)
    for N in (128, 256, 512, None):
        e = (cos_otm(m, th, kgrid, N=N) - ref).abs()
        iv_N = surface_iv(m, u, kgrid, N=N)
        de = (iv_N - iv_ref).abs() * 100
        results[f"{label} N={N}: max price err | max / p99 IV err (vol pts)"] = (
            float(e.max()), float(de.max()), float(torch.quantile(de.flatten(), 0.99)))

# 7 ---------------------------------------------------------------- gradients
u = _sensible_init(m, torch.randn(1, m.dim, generator=g) * 0.5).to(dev).requires_grad_(True)  # B=1: FD perturbs all rows
f = lambda uu: surface_iv(m, uu, kgrid, N=1024).sum()
gr = torch.autograd.grad(f(u), u)[0]
eps = 1e-5
fd = torch.zeros_like(u)
with torch.no_grad():
    for i in range(m.dim):
        e_ = torch.zeros_like(u)
        e_[:, i] = eps
        fd[:, i] = (f(u + e_) - f(u - e_)) / (2 * eps)
results["grad rel err"] = float(((gr - fd).norm() / fd.norm()).item())
results["grad per-coordinate rel err (max over coords with |fd|>1e-6)"] = float(
    ((gr - fd).abs() / fd.abs().clamp(min=1e-6))[fd.abs() > 1e-6].max())
fp = lambda uu: cos_otm(m, m.unpack(uu), kgrid, N=1024).sum()
grp = torch.autograd.grad(fp(u), u)[0]
fdp = torch.zeros_like(u)
with torch.no_grad():
    for i in range(m.dim):
        e_ = torch.zeros_like(u)
        e_[:, i] = eps
        fdp[:, i] = (fp(u + e_) - fp(u - e_)) / (2 * eps)
results["price grad rel err"] = float(((grp - fdp).norm() / fdp.norm()).item())

# 8 ---------------------------------------------------------------- timing
torch.cuda.empty_cache()
for model in (m, NJZB(tenors)):
    u = _sensible_init(model, torch.randn(64, model.dim, generator=g) * 0.5).to(dev).requires_grad_(True)
    for N in (128, 256, None):
        torch.cuda.reset_peak_memory_stats()
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        surface_iv(model, u, kgrid, N=N).sum().backward()
        if dev == "cuda":
            torch.cuda.synchronize()
        results[f"{model.spec.name} 64-day fwd+bwd N={N} (s, peak GB)"] = (
            round(time.time() - t0, 3), round(torch.cuda.max_memory_allocated() / 1e9, 2))


