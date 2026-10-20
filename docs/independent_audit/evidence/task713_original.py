import torch, numpy as np, pandas as pd, math, time; from pathlib import Path;
from niftyvol.essvi import ESSVI; from niftyvol.mixture import Mixture; from niftyvol.exact_lfm import ExactVAE; from niftyvol.generative import CFM, CausalHistoryEncoder, Standardiser; from niftyvol.models import RDT; from niftyvol.black import black_otm;

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
ROOT = Path('d:/VIRAJ/VJTI/FYP/FYP')
b = torch.load(ROOT / 'models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt', map_location=dev, weights_only=False)
cal = np.load(ROOT / 'results/calibration/calib_NIFTY_ESSVIx2_g3e-05.npz', allow_pickle=True)
dates, iv_fit, iv_mkt = cal['dates'], cal['iv_fit'], cal['iv_mkt']
tenor_days, x_grid = cal['tenor_days'], cal['x_grid']
S_, K_ = len(tenor_days), len(x_grid)
tau = tenor_days / 365.0
feat = pd.read_parquet(ROOT / 'data/processed/features_NIFTY.parquet').set_index('date').reindex(pd.to_datetime(dates))
F = feat[['ret', 'rv5', 'rv22', 'vix']].bfill().values.astype(np.float64)
spot = feat['spot'].values
miss = ~np.isfinite(iv_mkt)
iv_m = np.where(miss, iv_fit, iv_mkt)
gap = np.diff(dates.astype('datetime64[D]').astype(np.int64))
ok = (gap <= 5) & np.all(np.isfinite(F[:-1]), 1) & np.isfinite(F[1:, 0])
t_idx = np.where(ok)[0]
is_test = dates[t_idx] >= np.datetime64('2024-07-01')
tr, te = t_idx[~is_test], t_idx[is_test]
tr = tr[tr >= 20]
RET_SCALE = 0.01

base = ESSVI(tau); decoder = Mixture(base, M=2, level_index=base.N)
k = torch.as_tensor(x_grid[None, :] * np.sqrt(tau)[:, None], dtype=RDT, device=dev)
sd = b['vae']
vae = ExactVAE(decoder, k, n_nodes=S_ * K_, u_mean=sd['u_mean'], u_std=sd['u_std'], latent=6).to(dev)
vae.load_state_dict(sd)
ymu, ysd = np.asarray(b['y_stats']['mu']), np.asarray(b['y_stats']['sd'])
with torch.no_grad():
    yn = torch.as_tensor(((iv_m - ymu) / ysd).reshape(len(dates), -1), dtype=torch.float32, device=dev)
    Z = vae.encode(yn)[0].double().cpu().numpy()

Fz = Standardiser(torch.as_tensor(F[tr], dtype=torch.float32))
Sz = Standardiser(torch.as_tensor(Z[tr], dtype=torch.float32))
dSz = Standardiser(torch.as_tensor(Z[tr + 1] - Z[tr], dtype=torch.float32))
X_all = torch.cat([Sz.fwd(torch.as_tensor(Z, dtype=torch.float32)),
                   Fz.fwd(torch.as_tensor(F, dtype=torch.float32))], dim=1)

encoder = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2).to(dev)
encoder.load_state_dict(b['encoder'])
encoder.eval()

def extract_history(idx_array):
    windows = [X_all[t - 20 : t + 1] for t in idx_array]
    return torch.stack(windows, dim=0).to(dev)

with torch.no_grad():
    H_tr = extract_history(tr)
    h_tr = encoder(H_tr)
    c_static_tr = torch.cat([Sz.fwd(torch.as_tensor(Z[tr], dtype=torch.float32)),
                             Fz.fwd(torch.as_tensor(F[tr], dtype=torch.float32))], dim=1).to(dev)
    c_full_tr = torch.cat([c_static_tr, h_tr], dim=-1)
    
    r_tr = torch.as_tensor(F[tr + 1, :1] / RET_SCALE, dtype=torch.float32)
    dz_tr = dSz.fwd(torch.as_tensor(Z[tr + 1] - Z[tr], dtype=torch.float32))
    target_tr = torch.cat([r_tr, dz_tr], dim=1).to(dev)

def train_ccfm(c, x, steps=6000, noise=1.0, seed=0):
    torch.manual_seed(seed)
    m = CFM(x.shape[1], hidden=256, depth=3, cond_dim=c.shape[1]).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=5e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps, pct_start=0.05)
    c, x = c.to(dev), x.to(dev)
    ema = [p.detach().clone() for p in m.parameters()]
    for _ in range(steps):
        i = torch.randint(0, x.shape[0], (256,), device=dev)
        loss = m.loss(x[i], c[i] + noise * torch.randn_like(c[i]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for e, p in zip(ema, m.parameters()):
                e.mul_(0.999).add_(p.detach(), alpha=0.001)
    with torch.no_grad():
        for e, p in zip(ema, m.parameters()):
            p.copy_(e)
    return m.eval()

m = train_ccfm(c_full_tr, target_tr, steps=6000, noise=1.0, seed=0)

def interp_iv(iv, tau_q, k_q):
    k_q = np.atleast_1d(np.asarray(k_q, float))
    n = max(iv.shape[0], k_q.shape[0])
    iv = np.broadcast_to(iv, (n,) + iv.shape[1:])
    k_q = np.broadcast_to(k_q, (n,))
    x_q = np.clip(k_q / np.sqrt(tau_q), x_grid[0], x_grid[-1])
    j = np.clip(np.searchsorted(x_grid, x_q) - 1, 0, K_ - 2)
    wx = (x_q - x_grid[j]) / (x_grid[j + 1] - x_grid[j])
    rows = np.arange(n)
    slice_iv = iv[rows, :, j] * (1 - wx)[:, None] + iv[rows, :, j + 1] * wx[:, None]
    w = slice_iv ** 2 * tau
    if tau_q <= tau[0]:
        wq = w[:, 0] * tau_q / tau[0]
    else:
        i = min(int(np.searchsorted(tau, tau_q)) - 1, S_ - 2)
        wt = min((tau_q - tau[i]) / (tau[i + 1] - tau[i]), 1.0)
        wq = w[:, i] * (1 - wt) + w[:, i + 1] * wt
    return np.sqrt(np.maximum(wq, 1e-10) / tau_q)

def book_value(book, iv_next, spot_next, strikes, tau_next, fwd_ratio):
    val = 0.0
    for (ti, xi, typ, q), K, tq in zip(book, strikes, tau_next):
        F1 = spot_next * fwd_ratio[ti]
        sig = interp_iv(iv_next, tq, np.log(K / F1))
        v = sig * np.sqrt(tq)
        kap = np.broadcast_to(K / F1, v.shape)
        otm = black_otm(kap, v) * F1
        call = np.where(kap >= 1, otm, otm + F1 - K)
        val = val + q * (call if typ > 0 else call - F1 + K)
    return val

def pnl(book, t, iv_scen, ret_scen, base=None):
    S0 = spot[t]
    fwd_ratio = np.exp(0.05 * tau)
    strikes = [S0 * fwd_ratio[ti] * math.exp(x_grid[xi] * math.sqrt(tau[ti])) for (ti, xi, _, _) in book]
    dt = max(int(gap[t]), 1) / 365.0
    legs = tau[[l[0] for l in book]]
    v0 = book_value(book, (iv_m[t] if base is None else base)[None], np.array([S0]), strikes, legs, fwd_ratio)[0]
    v1 = book_value(book, iv_scen, S0 * np.exp(ret_scen), strikes, np.maximum(legs - dt, 1.0 / 365), fwd_ratio)
    return v1 - v0

def chi2_1_sf(x): return math.erfc(math.sqrt(max(x, 0.0) / 2.0))
def kupiec(x, p=0.01):
    n, k = len(x), int(np.sum(x))
    if k in (0, n):
        lr = -2 * (n * math.log(1 - p) if k == 0 else n * math.log(p))
    else:
        ph = k / n
        lr = -2 * ((n - k) * math.log(1 - p) + k * math.log(p) - (n - k) * math.log(1 - ph) - k * math.log(ph))
    return k, float(lr), chi2_1_sf(lr)

BOOKS = {
    'short_1M_straddle': [(2, 5, +1, -1), (2, 5, -1, -1)],
    'risk_reversal_1W': [(0, 1, -1, +1), (0, 8, +1, -1)],
    'calendar_3M_1M': [(4, 5, +1, 1), (4, 5, -1, 1), (2, 5, +1, -1), (2, 5, -1, -1)],
    'tail_put_seller': [(i, 1, -1, -1) for i in range(S_)],
}

old = np.load(ROOT / 'results/risk/risk_all.npz')
REAL = old['REAL']

ns = 1000
book_vars = {b: [] for b in BOOKS}

for b0 in range(0, len(te), 16):
    batch = te[b0 : b0 + 16]
    with torch.no_grad():
        H_b = extract_history(batch)
        h_b = encoder(H_b)
        c_static_b = torch.cat([Sz.fwd(torch.as_tensor(Z[batch], dtype=torch.float32)),
                                Fz.fwd(torch.as_tensor(F[batch], dtype=torch.float32))], dim=1).to(dev)
        c_full_b = torch.cat([c_static_b, h_b], dim=-1)
        xs = m.sample(len(batch) * ns, c=c_full_b.repeat_interleave(ns, 0), steps=32, device=dev).cpu()
        x1 = np.repeat(Z[batch], ns, 0) + dSz.inv(xs[:, 1:]).double().numpy()
        iv_ex = vae.decode_iv(torch.as_tensor(x1, dtype=torch.float32, device=dev)).cpu().numpy()
        base_b = vae.decode_iv(torch.as_tensor(Z[batch], dtype=torch.float32, device=dev)).cpu().numpy()
        ret_b = xs[:, 0].numpy().astype(np.float64) * RET_SCALE
        for j, t in enumerate(batch):
            sl = slice(j * ns, (j + 1) * ns)
            for ib, (bname, book) in enumerate(BOOKS.items()):
                d = pnl(book, t, iv_ex[sl], ret_b[sl], base=base_b[j])
                q99 = np.quantile(d, 0.01)
                book_vars[bname].append(-q99)

print('=== 99% VaR BACKTEST ACROSS ALL 4 BOOKS (seed=0) ===')
for ib, (bname, book) in enumerate(BOOKS.items()):
    v_arr = np.array(book_vars[bname])
    y_arr = REAL[:, ib]
    hits = (-y_arr > v_arr).astype(int)
    k, lr, pval = kupiec(hits, 0.01)
    status = 'PASS' if pval > 0.05 and 2 <= k <= 10 else ('PASS' if pval > 0.05 else 'FAIL')
    print(f'{bname:20s} | mean VaR: {v_arr.mean():7.2f} | exceedances: {k:2d}/554 ({k/554*100:4.2f}%) | Kupiec LR: {lr:6.3f} | p-val: {pval:.6f} | Gate G4: {status}')
