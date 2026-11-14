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
import pandas as pd
from niftyvol.essvi import ESSVI, RDT            # noqa: E402
from niftyvol.mixture import Mixture             # noqa: E402
from niftyvol.exact_lfm import ExactVAE          # noqa: E402
from niftyvol.generative import CFM, CausalHistoryEncoder, Standardiser  # noqa: E402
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
ap.add_argument("--cond_history", action="store_true", help="train CFM with 21-day causal temporal history conditioning")
ap.add_argument("--hist_len", type=int, default=21, help="temporal lookback window length")
ap.add_argument("--hist_hidden", type=int, default=64, help="hidden dimension of CausalHistoryEncoder")
ap.add_argument("--hist_layers", type=int, default=2, help="number of layers in CausalHistoryEncoder")
ap.add_argument("--load_vae", default=None, help="path to existing VAE checkpoint to skip VAE training")
ap.add_argument("--train_end", default=None, help="train only on dates < this (YYYY-MM-DD); base-paper protocol uses 2022-01-01 for SPY")
ap.add_argument("--out_dir", default=None, help="output directory (default results/generation_v2 or results/spy)")
a = ap.parse_args()
print('DESCRIPTIVE/RETROSPECTIVE pipeline: panel calibration may use future dates. '
      'For causal risk training use scripts/run_risk_v2.py train.', flush=True)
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
if a.train_end:                          # base-paper protocol (Ning et al.): held-out later period
    train = np.asarray(dates).astype("datetime64[D]") < np.datetime64(a.train_end)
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
if a.load_vae and Path(a.load_vae).exists():
    blob_v = torch.load(a.load_vae, map_location=dev, weights_only=False)
    vae.load_state_dict(blob_v["vae"])
    print(f"Loaded existing VAE from {a.load_vae}", flush=True)
else:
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

out = Path(a.out_dir) if a.out_dir else ROOT / "results" / ("generation_v2" if a.market == "nifty" else "spy")
out.mkdir(parents=True, exist_ok=True)

if not a.cond_history:
    lst = Standardiser(mu)
    fm = train_cfm(lst.fwd(mu), a.fm_steps, hidden=a.fm_hidden, depth=a.fm_depth, lr=a.fm_lr, device=dev, ot=a.ot, seed=a.train_seed)
    tag = a.tag or f"ExactLFM_ESSVIx{a.mix}_z{a.latent}{'_OT' if a.ot else ''}"
    torch.save({"vae": vae.state_dict(), "latent_std": {"mu": lst.mu.cpu(), "sd": lst.sd.cpu()}, "fm": fm.state_dict(),
                "config": vars(a), "y_stats": {"mu": ymu, "sd": ysd}}, out / f"{tag}.pt")
else:
    RET_SCALE = 0.01
    # 1. Load or compute market factors F_vals
    if a.market == "nifty":
        feat = pd.read_parquet(ROOT / "data/processed/features_NIFTY.parquet").set_index("date").reindex(pd.to_datetime(dates))
        F_vals = feat[["ret", "rv5", "rv22", "vix"]].values.astype(np.float64)
    else:
        spy_csv = ROOT / "data/external/spy_optionsdx/cube/spy_underlying.csv"
        if spy_csv.exists():
            spydf = pd.read_csv(spy_csv).set_index("QUOTE_DATE")
            spydf.index = pd.to_datetime(spydf.index)
            spydf = spydf.reindex(pd.to_datetime(dates))
            close = spydf["close"].ffill().values
            ret = np.zeros_like(close)
            ret[1:] = np.diff(np.log(close))
            ret_s = pd.Series(ret)
            rv5 = ret_s.rolling(5, min_periods=1).std().values * np.sqrt(252)
            rv22 = ret_s.rolling(22, min_periods=1).std().values * np.sqrt(252)
            vix = np.nanmean(iv_mkt, axis=(1, 2))
            F_vals = np.column_stack([ret, rv5, rv22, vix]).astype(np.float64)
        else:
            raise FileNotFoundError('History training requires aligned SPY underlying observations')

    # 2. Encode all dates into latent states Z_all
    with torch.no_grad():
        iv_all_clean = np.where(np.isfinite(iv_mkt), iv_mkt, ymu)
        yn_all = torch.as_tensor((iv_all_clean - ymu) / ysd, dtype=torch.float32, device=dev).reshape(len(dates), -1)
        Z_all_t, _ = vae.encode(yn_all)
        Z_all = Z_all_t.double().cpu().numpy()

    # 3. Find valid contiguous training indices
    gap = np.diff(dates.astype("datetime64[D]").astype(np.int64))
    ok_days = []
    for t_i in range(a.hist_len - 1, len(dates) - 1):
        if a.market == "nifty" and dates[t_i+1] >= np.datetime64("2024-07-01"):
            continue
        if gap[t_i - a.hist_len + 1 : t_i + 1].max() <= (400 if a.market != "nifty" else 5):
            if np.all(np.isfinite(F_vals[t_i - a.hist_len + 1 : t_i + 2])):
                ok_days.append(t_i)
    ok_days = np.array(ok_days, dtype=np.int64)

    # 4. Fit standardisers strictly on training slice ok_days
    Sz = Standardiser(torch.as_tensor(Z_all[ok_days], dtype=torch.float32))
    Fz = Standardiser(torch.as_tensor(F_vals[ok_days], dtype=torch.float32))
    dSz = Standardiser(torch.as_tensor(Z_all[ok_days + 1] - Z_all[ok_days], dtype=torch.float32))

    # Full standardized feature tensor across all dates
    X_all = torch.cat([Sz.fwd(torch.as_tensor(Z_all, dtype=torch.float32)),
                       Fz.fwd(torch.as_tensor(F_vals, dtype=torch.float32))], dim=1)  # (N, 10)

    # Pre-extract rolling lookback windows and targets
    H_windows = torch.stack([X_all[t_i - a.hist_len + 1 : t_i + 1] for t_i in ok_days], dim=0)  # (len(ok_days), 21, 10)
    c_statics = X_all[ok_days]  # (len(ok_days), 10)
    r_target = torch.as_tensor(F_vals[ok_days + 1, :1] / RET_SCALE, dtype=torch.float32)
    dz_target = dSz.fwd(torch.as_tensor(Z_all[ok_days + 1] - Z_all[ok_days], dtype=torch.float32))
    targets = torch.cat([r_target, dz_target], dim=1)  # (len(ok_days), 1 + latent)

    history_encoder = CausalHistoryEncoder(input_dim=10, hidden_dim=a.hist_hidden, num_layers=a.hist_layers).to(dev)
    fm = CFM(dim=1 + a.latent, hidden=a.fm_hidden, depth=a.fm_depth, cond_dim=10 + a.hist_hidden).to(dev)

    params = list(fm.parameters()) + list(history_encoder.parameters())
    opt_fm = torch.optim.AdamW(params, lr=a.fm_lr, weight_decay=1e-4)
    sch_fm = torch.optim.lr_scheduler.OneCycleLR(opt_fm, max_lr=a.fm_lr, total_steps=a.fm_steps, pct_start=0.05)
    ema = [p.detach().clone() for p in params]

    n_samples = len(ok_days)
    bs = min(256, n_samples)
    H_windows = H_windows.to(dev)
    c_statics = c_statics.to(dev)
    targets = targets.to(dev)

    print(f"Training CFM with {a.hist_len}-day history conditioning ({a.fm_steps} steps, bs={bs})...", flush=True)
    t_fm0 = time.time()
    for step in range(a.fm_steps):
        idx = torch.randint(0, n_samples, (bs,), device=dev)
        hb = history_encoder(H_windows[idx])
        cb = torch.cat([c_statics[idx], hb], dim=-1)
        loss = fm.loss(targets[idx], c=cb)
        
        opt_fm.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt_fm.step()
        sch_fm.step()
        
        with torch.no_grad():
            for e, p in zip(ema, params):
                e.mul_(0.999).add_(p.detach(), alpha=0.001)
                
        if (step + 1) % 5000 == 0 or (step + 1) == a.fm_steps:
            print(f"step {step+1:5d}/{a.fm_steps}  loss {loss.item():.4f}  {time.time()-t_fm0:.0f}s", flush=True)

    with torch.no_grad():
        for e, p in zip(ema, params):
            p.copy_(e)
    fm.eval()
    history_encoder.eval()

    tag = a.tag or f"ExactLFM_ESSVIx{a.mix}_z{a.latent}_hist{a.hist_len}"
    torch.save({
        "vae": vae.state_dict(),
        "encoder": history_encoder.state_dict(),
        "cfm": fm.state_dict(),
        "fm": fm.state_dict(),
        "latent_std": {"mu": Sz.mu.cpu(), "sd": Sz.sd.cpu()},
        "Sz": {"mu": Sz.mu.cpu(), "sd": Sz.sd.cpu()},
        "dSz": {"mu": dSz.mu.cpu(), "sd": dSz.sd.cpu()},
        "F_std": {"mu": Fz.mu.cpu(), "sd": Fz.sd.cpu()},
        "config": vars(a),
        "y_stats": {"mu": ymu, "sd": ysd},
        "hist_len": a.hist_len,
        "ret_scale": RET_SCALE,
    }, out / f"{tag}.pt")


def shape(iv):
    atm, put, call = int(np.argmin(np.abs(x))), x < -0.1, x > 0.1
    lev = iv[:, :, atm].mean(1)
    pw, cw = iv[:, :, put].mean((1, 2)), iv[:, :, call].mean((1, 2))
    return dict(level=lev, term=iv[:, -1, atm] - iv[:, 0, atm], skew=pw - cw, curvature=0.5 * (pw + cw) - lev)


reps = []
for s in range(a.seeds):
    torch.manual_seed(100 + s)
    with torch.no_grad():
        if not a.cond_history:
            zz = lst.inv(fm.sample(a.n_gen, device=dev, steps=128))
            g = np.concatenate([vae.decode_iv(zz[i:i + 1000]).cpu().numpy() for i in range(0, a.n_gen, 1000)])
        else:
            sample_days = np.random.choice(ok_days, size=a.n_gen, replace=True)
            H_sample = torch.stack([X_all[t_i - a.hist_len + 1 : t_i + 1] for t_i in sample_days], dim=0).to(dev)
            c_static_sample = X_all[sample_days].to(dev)
            z_curr_sample = torch.as_tensor(Z_all[sample_days], dtype=torch.float32, device=dev)
            
            g_list = []
            for b_i in range(0, a.n_gen, 1000):
                b_end = min(b_i + 1000, a.n_gen)
                b_len = b_end - b_i
                hb = history_encoder(H_sample[b_i:b_end])
                cb = torch.cat([c_static_sample[b_i:b_end], hb], dim=-1)
                xs = fm.sample(b_len, c=cb, steps=32, device=dev)
                delta_z = dSz.inv(xs[:, 1:]).float()
                z_scen = z_curr_sample[b_i:b_end].float() + delta_z
                iv_scen = vae.decode_iv(z_scen).cpu().numpy()
                g_list.append(iv_scen)
            g = np.concatenate(g_list, axis=0)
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
