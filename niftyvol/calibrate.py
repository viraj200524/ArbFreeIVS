"""Panel calibration: every trading day's parameter vector is fitted in one GPU optimisation.

    min_U  sum_t  mean_{i,j in valid(t)} (sigma_model(u_t)_{ij} - sigma_mkt(t)_{ij})^2
         + gamma * sum_t ||u_t - u_{t-1}||^2 / (gap_t)
         + rho * sum_t ||u_t - u_bar||^2

The classical approach solves one non-convex problem per day, warm-started at the previous day,
which is serial by construction. Here the temporal coupling is an explicit penalty, so all days
are optimised jointly and in parallel; gamma trades fit for parameter-path smoothness and is
ablated, not asserted.
"""
import math
import time

import numpy as np
import torch

from .models import surface_iv, RDT


def multistart_init(model, iv_mean, k, n_starts=128, steps=300, lr=0.05, N=256, seed=0, device="cuda",
                    chunk=32):
    """Fit one parameter vector to an average surface from many random starts (in chunks)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    y = torch.as_tensor(iv_mean, dtype=RDT, device=device)[None]
    mask = torch.isfinite(y)
    y = torch.nan_to_num(y)
    best_u, rmses = None, []
    for c0 in range(0, n_starts, chunk):
        U = _sensible_init(model, torch.randn(chunk, model.dim, generator=g, dtype=RDT)).to(device)
        U.requires_grad_(True)
        opt = torch.optim.Adam([U], lr=lr)
        for it in range(steps):
            opt.zero_grad()
            iv = surface_iv(model, U, k, N=N)
            err = torch.where(mask, iv - y, torch.zeros_like(iv))
            loss_i = torch.nan_to_num((err ** 2).sum((-1, -2)) / mask.sum(), nan=1.0)
            loss_i.sum().backward()
            U.grad = torch.nan_to_num(U.grad)
            opt.step()
        with torch.no_grad():
            iv = surface_iv(model, U, k, N=None, Nmax=1024)
            err = torch.where(mask, iv - y, torch.zeros_like(iv))
            r = torch.nan_to_num(torch.sqrt((err ** 2).sum((-1, -2)) / mask.sum()), nan=9.9)
        rmses.append(r.cpu())
        j = int(torch.argmin(r))
        if best_u is None or r[j] < best_r:
            best_u, best_r = U[j].detach().clone(), r[j].item()
        torch.cuda.empty_cache()
    return best_u, best_r, torch.cat(rmses).numpy()


def _sensible_init(model, U):
    """Shift random starts into a financially plausible region (vols 5-40%, modest jumps)."""
    U = U.clone()
    if hasattr(model, "sensible_init"):                                 # Levy additive families
        return model.sensible_init(U)
    if model.spec.name == "MRSJ":
        b = model.blocks
        i = 0
        for name, n in b.items():
            if name == "sig":
                U[:, i:i + n] = U[:, i:i + n] * 0.5 + math.log(0.06)
            elif name == "lam":
                U[:, i:i + n] = U[:, i:i + n] * 0.8 + math.log(1.0)
            elif name == "jump":
                U[:, i] = U[:, i] * 0.3 - 0.2            # mean jump ~ -10%
                U[:, i + 1] = U[:, i + 1] * 0.3 + math.log(0.08)
            elif name == "q":
                U[:, i:i + n] = U[:, i:i + n] * 0.8 + math.log(2.0)
            elif name == "kap":
                U[:, i:i + n] = U[:, i:i + n] * 0.3
            i += n
    else:
        S, d = model.spec.n_seg, model.spec.n_states
        U[:, :S * d] = U[:, :S * d] * 0.3 - 1.5
        U[:, S * d:2 * S * d] = U[:, S * d:2 * S * d] * 0.3 + math.log(0.15)
        U[:, 2 * S * d:] = U[:, 2 * S * d:] * 0.5 + math.log(2.0)
    return U


def panel_calibrate(model, iv_mkt, k, dates, u0, gamma=1e-3, rho=0.0, steps=1500, lr=0.03, chunk=96,
                    N=None, Nmax=512, device="cuda", log_every=50, U_init=None):
    """iv_mkt (T, S, K) with NaNs for missing nodes. Returns U (T, D) and a history dict."""
    T = iv_mkt.shape[0]
    y_all = torch.as_tensor(iv_mkt, dtype=RDT, device=device)
    m_all = torch.isfinite(y_all)
    y_all = torch.nan_to_num(y_all)
    gaps = np.diff(np.asarray(dates).astype("datetime64[D]").astype(np.int64)).astype(float)
    gap_w = torch.as_tensor(1.0 / np.clip(gaps, 1, 10), dtype=RDT, device=device)
    if U_init is None:
        U = u0.to(device)[None].repeat(T, 1).clone()
    else:
        U = torch.as_tensor(U_init, dtype=RDT, device=device).clone()
    U.requires_grad_(True)
    opt = torch.optim.Adam([U], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr * 0.02)
    hist = dict(step=[], fit=[], smooth=[], time=[])
    t0 = time.time()
    for it in range(steps):
        opt.zero_grad()
        fit_tot = 0.0
        for s in range(0, T, chunk):
            sl = slice(s, min(s + chunk, T))
            iv = surface_iv(model, U[sl], k, N=N, Nmax=Nmax)
            e = torch.where(m_all[sl], iv - y_all[sl], torch.zeros_like(iv))
            per_day = (e ** 2).sum((-1, -2)) / m_all[sl].sum((-1, -2)).clamp(min=1)
            per_day = torch.nan_to_num(per_day, nan=0.1, posinf=0.1)
            loss = per_day.sum() / T
            loss.backward()
            fit_tot += loss.item()
        dU = U[1:] - U[:-1]
        smooth = (gap_w[:, None] * dU ** 2).sum() / T
        reg = gamma * smooth
        if rho > 0:
            reg = reg + rho * ((U - U.mean(0, keepdim=True).detach()) ** 2).sum() / T
        reg.backward()
        U.grad = torch.nan_to_num(U.grad)
        torch.nn.utils.clip_grad_norm_([U], 10.0 * math.sqrt(T))
        opt.step()
        sched.step()
        if it % log_every == 0 or it == steps - 1:
            hist["step"].append(it), hist["fit"].append(fit_tot), hist["smooth"].append(smooth.item())
            hist["time"].append(time.time() - t0)
            print(f"[{model.spec.name}] step {it:5d}  fit-MSE {fit_tot:.3e} (RMSE {math.sqrt(fit_tot)*100:.2f} vol pts)"
                  f"  smooth {smooth.item():.3e}  {time.time()-t0:.0f}s", flush=True)
    return U.detach(), hist


@torch.no_grad()
def evaluate_fit(model, U, iv_mkt, k, N=None, chunk=512, device="cuda"):
    """Per-day, per-node model IV and errors."""
    out = []
    for s in range(0, U.shape[0], chunk):
        out.append(surface_iv(model, U[s:s + chunk].to(device), k, N=N).cpu().numpy())
    iv = np.concatenate(out)
    err = iv - iv_mkt
    return iv, err
