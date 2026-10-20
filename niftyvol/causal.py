"""Time boundaries and independent daily calibration for forecasting research."""
import math
import numpy as np
import torch
from .essvi import ESSVI
from .mixture import Mixture


def pair_splits(dates, features, history=21, test_start='2024-07-01', validation_fraction=.2):
    """Purge pairs crossing either boundary; require a complete causal history."""
    dates = np.asarray(dates).astype('datetime64[D]')
    if len(dates) < history + 3 or np.any(np.diff(dates).astype(int) <= 0):
        raise ValueError('Need ordered unique dates and enough history')
    gap = np.diff(dates).astype(int)
    finite = np.isfinite(features).all(1)
    idx = np.array([t for t in range(history-1, len(dates)-1)
                    if gap[t-history+1:t+1].max() <= 5 and finite[t-history+1:t+2].all()], dtype=int)
    boundary = np.datetime64(test_start)
    train = idx[dates[idx+1] < boundary]
    test = idx[dates[idx] >= boundary]
    if len(train) < 10 or not len(test):
        raise ValueError('Insufficient training or test pairs')
    val_start = dates[train[int((1-validation_fraction)*len(train))]]
    fit = train[dates[train+1] < val_start]
    val = train[dates[train] >= val_start]
    return fit, val, train, test, str(val_start)


def independent_calibrate(iv, tenor_days, x_grid, mix=2, steps=1500, device='cpu'):
    """Fit each date independently: no neighbour penalty or shared optimizer state.

    The sum of row losses (not a changing panel average), row-local initialisers,
    and fixed iteration count make a prefix invariant to later observations.
    """
    y = np.asarray(iv, float)
    tau = np.asarray(tenor_days)/365.
    base = ESSVI(tau)
    decoder = base if mix == 1 else Mixture(base, mix, level_index=base.N)
    n, nt, _ = y.shape
    atm = int(np.argmin(np.abs(x_grid)))
    w = np.maximum.accumulate(np.maximum(np.nan_to_num(y[:, :, atm]**2*tau, nan=.01), 1e-5), axis=1)
    u0 = np.zeros((n, base.dim))
    u0[:, :nt] = math.atanh(-.5/.999)
    u0[:, nt] = np.log(w[:, 0])
    u0[:, nt+1:2*nt] = np.log(np.maximum(np.diff(w, axis=1), 1e-6))
    if mix > 1:
        parts = [u0.copy()]
        for _ in range(1, mix):
            other = u0.copy(); other[:, nt] = math.log(math.expm1(.3)); parts.append(other)
        u0 = np.concatenate(parts+[np.full((n, mix-1), -1.)], axis=1)
    u = torch.tensor(u0, dtype=torch.float64, device=device, requires_grad=True)
    k = torch.tensor(np.asarray(x_grid)[None]*np.sqrt(tau)[:, None], dtype=torch.float64, device=device)
    target = torch.tensor(np.nan_to_num(y), dtype=torch.float64, device=device)
    mask = torch.tensor(np.isfinite(y), device=device)
    opt = torch.optim.Adam([u], lr=.02)
    for _ in range(steps):
        errors = torch.where(mask, decoder.surface_iv(u, k)-target, 0.)
        loss = ((errors**2).sum((1,2))/mask.sum((1,2)).clamp(min=1)).sum()
        opt.zero_grad(); loss.backward(); opt.step()
    return u.detach().cpu().numpy()
