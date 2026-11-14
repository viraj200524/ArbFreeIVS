"""Every model of the base paper (Ning et al. 2023) and ours, on the base paper's own protocol.

Protocol (Ning et al. Sec. 5.4-5.7): train on an earlier period, generate, and score the generated IV
surfaces against the HELD-OUT later period with the 1-Wasserstein distance between the multivariate
grid-IV distributions ('Wasserstein metric', reported here in vol points = their x1e-2 scale). Their
grid: beta in {0.01, 0.1, 1, 10} x latent in {3, 5, 10, 15}, posterior latent sampling.

Models
  base paper  {CTMC(NJZB), DE-JD, GM-JD, CGMY}-VAE   beta-VAE over calibrated parameters (Table 3)
              CTMC-CVAE                              conditioned on VIX (India VIX / CBOE VIX), Sec. 5.7
              IV-VAE                                 beta-VAE directly on the IV grid, no constraint
              PCA+KDE (k in {3,5,10,15})             on CTMC parameters
              Empirical                              the training surfaces themselves
  ours        Exact LFM eSSVIx3 / x2 (unconditional) existing train-only checkpoints (NIFTY) or the
                                                     train-half retraining (SPY, run_exact_lfm.py)
              Exact LFM + VIX                        frozen exact VAE, latent flow conditioned on VIX
              MRS-J + CFM                            flow matching over MRS-J parameters (Phase 1 model)

Stages
  --stage train   fits every VAE / CVAE / flow and writes weights to <out>/models   (Kaggle GPU)
  --stage eval    samples, prices, scores; writes <out>/basepaper_results.json       (Kaggle or local)

    python scripts/run_basepaper_protocol.py --market nifty --stage train
    python scripts/run_basepaper_protocol.py --market nifty --stage eval
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol.models import make_model, surface_iv, RDT                                   # noqa: E402
from niftyvol.basepaper import (NING_BETAS, NING_LATENTS, BetaVAE, train_beta_vae, posterior_sample,  # noqa: E402
                                prior_sample, PCAKDE, w1_exact)
from niftyvol.generative import CFM, Standardiser                                         # noqa: E402
from niftyvol.training import train_cfm                                                   # noqa: E402
from niftyvol.checkpoints import load_exact                                               # noqa: E402
from niftyvol import arbitrage, protocol                                                  # noqa: E402

SPLITS = {"nifty": "2024-07-01", "spy": "2022-01-01"}
FAMILIES = ("NJZB", "DEJD", "GMJD", "CGMY")
LABEL = {"NJZB": "CTMC", "DEJD": "DE-JD", "GMJD": "GM-JD", "CGMY": "CGMY/KoBoL"}

ap = argparse.ArgumentParser()
ap.add_argument("--market", default="nifty", choices=["nifty", "spy"])
ap.add_argument("--stage", default="all", choices=["train", "eval", "all"])
ap.add_argument("--out", default=None)
ap.add_argument("--families", default=",".join(FAMILIES))
ap.add_argument("--betas", default=",".join(f"{b:g}" for b in NING_BETAS))
ap.add_argument("--latents", default=",".join(str(z) for z in NING_LATENTS))
ap.add_argument("--epochs", type=int, default=2000)
ap.add_argument("--flow_steps", type=int, default=20000)
ap.add_argument("--reps", type=int, default=5, help="independent generated sets per model")
ap.add_argument("--boot", type=int, default=200, help="bootstrap resamples for W1-gap CIs")
ap.add_argument("--no_prior", action="store_true", help="skip prior-sampling variants of the VAEs")
ap.add_argument("--ours", default=None, help="comma list of Exact LFM checkpoints (default per market)")
ap.add_argument("--chunk", type=int, default=256)
ap.add_argument("--skip_common", action="store_true",
                help="train stage: only the parameter-family VAEs (no IV-VAE, MRS-J CFM, VIX flows), for parallel chains")
ap.add_argument("--quick", action="store_true")
a = ap.parse_args()
if a.quick:
    a.epochs, a.flow_steps, a.reps, a.boot = 3, 200, 2, 10
    a.betas, a.latents = "0.1", "3"
dev = "cuda" if torch.cuda.is_available() else "cpu"
OUT = Path(a.out or ROOT / "results" / "basepaper" / a.market)
(OUT / "models").mkdir(parents=True, exist_ok=True)
BETAS = [float(b) for b in a.betas.split(",")]
LATENTS = [int(z) for z in a.latents.split(",")]
FAMS = [f for f in a.families.split(",") if f]
T0 = time.time()


def log(*x):
    print(f"[{time.time() - T0:7.0f}s]", *x, flush=True)


# ------------------------------------------------------------------ data
def load_market():
    split = np.datetime64(SPLITS[a.market])
    if a.market == "nifty":
        import pandas as pd
        z = np.load(ROOT / "data/processed/surfaces_NIFTY.npz", allow_pickle=True)
        iv, dates = z["iv"], z["dates"].astype("datetime64[D]")
        tenor_days, grid = z["tenor_days"].astype(float), z["x_grid"].astype(float)
        kk = grid[None] * np.sqrt(tenor_days / 365.0)[:, None]
        feat = pd.read_parquet(ROOT / "data/processed/features_NIFTY.parquet")
        vix_map = dict(zip(feat["date"].values.astype("datetime64[D]"), feat["vix"].values.astype(float)))
    else:
        import pandas as pd
        z = np.load(ROOT / "data/external/spy_optionsdx/cube/vol_surface_spy_bajalica.npz", allow_pickle=True)
        iv = np.transpose(z["cube"], (2, 1, 0)).astype(np.float64) / 100.0
        dates = np.asarray(z["asof_dates"]).astype("datetime64[D]")
        tenor_days, grid = np.asarray(z["tenor_days"], float), np.asarray(z["m_grid"], float)
        kk = np.log(grid)[None].repeat(len(tenor_days), 0)
        v = pd.read_csv(ROOT / "data/external/vix/VIX_History.csv")
        vd = pd.to_datetime(v["DATE"], format="%m/%d/%Y").values.astype("datetime64[D]")
        vix_map = dict(zip(vd, v["CLOSE"].values.astype(float) / 100.0))
    keys = np.array(sorted(vix_map))
    vals = np.array([vix_map[d] for d in keys])

    def vix_of(ds):                                   # last available close on or before each date
        j = np.searchsorted(keys, np.asarray(ds).astype("datetime64[D]"), "right") - 1
        return vals[np.clip(j, 0, len(vals) - 1)]

    complete = np.all(np.isfinite(iv), (1, 2))
    return dict(iv=iv, dates=dates, tenor_days=tenor_days, grid=grid, k=kk, split=split, vix_of=vix_of,
                train=(dates < split) & complete, test=(dates >= split) & complete)


D = load_market()
tau = D["tenor_days"] / 365.0
tenors = torch.as_tensor(tau, dtype=RDT)
K = torch.as_tensor(D["k"], dtype=RDT, device=dev)
real_train, real_test = D["iv"][D["train"]], D["iv"][D["test"]]
n_test = len(real_test)
log(f"market {a.market}: train surfaces {len(real_train)}, test surfaces {n_test}, grid {real_test.shape[1:]}, device {dev}")


def calib_file(fam):
    return ROOT / "results" / ("calibration" if a.market == "nifty" else "spy") / f"calib_{fam}_g0.001.npz"


def theta_train(fam):
    """Calibrated unconstrained parameters on training dates (all calibrated training days)."""
    z = np.load(calib_file(fam), allow_pickle=True)
    ds = z["dates"].astype("datetime64[D]")
    tr = ds < D["split"]
    return z["U"][tr].astype(np.float64), ds[tr]


def logvix(ds):
    return np.log(D["vix_of"](ds))


def default_ours():
    if a.market == "nifty":
        g = ROOT / "results/generation_v2"
        return [g / "ExactLFM_ESSVIx3_z6_complete_fm512.pt", g / "ExactLFM_ESSVIx3_z6_complete_fm512_ts1.pt",
                g / "ExactLFM_ESSVIx3_z6_complete_fm512_ts2.pt", g / "ExactLFM_ESSVIx2_z6_complete_fm512.pt"]
    g = OUT / "exact_lfm"
    return sorted(g.glob("SPYtrain_ExactLFM_ESSVIx3_z6_ts*.pt")) + sorted(g.glob("SPYtrain_ExactLFM_ESSVIx2_*.pt"))


OURS = [Path(p) for p in a.ours.split(",")] if a.ours else default_ours()


def ours_vae(path):
    vae, blob = load_exact(path, D["tenor_days"], D["grid"], device=dev)
    return vae, blob


def ours_train_latents(vae, blob):
    ys = blob["y_stats"]
    Y = real_train
    yn = torch.as_tensor(((Y - ys["mu"]) / ys["sd"]).reshape(len(Y), -1), dtype=torch.float32, device=dev)
    with torch.no_grad():
        mu, _ = vae.encode(yn)
    return mu.float()


# ------------------------------------------------------------------ stage: train
def stage_train():
    manifest = {}
    # 1) beta-VAEs over calibrated parameters of every family, Ning's full grid
    for fam in FAMS:
        U, ds = theta_train(fam)
        st = Standardiser(torch.as_tensor(U, dtype=torch.float32))
        X = st.fwd(torch.as_tensor(U, dtype=torch.float32)).to(dev)
        C = torch.as_tensor(logvix(ds), dtype=torch.float32)[:, None]
        cst = Standardiser(C)
        Cs = cst.fwd(C).to(dev)
        variants = [("VAE", None)] + ([("CVAE", Cs)] if fam == "NJZB" else [])
        for kind, cond in variants:
            for beta in BETAS:
                for lat in LATENTS:
                    name = f"{kind}_{fam}_b{beta:g}_z{lat}"
                    t0 = time.time()
                    vae, hist = train_beta_vae(X, lat, beta, C=cond, epochs=a.epochs)
                    torch.save({"state": vae.state_dict(), "dim": X.shape[1], "latent": lat, "beta": beta,
                                "cond_dim": 0 if cond is None else 1, "family": fam, "kind": kind,
                                "x_std": {"mu": st.mu, "sd": st.sd}, "c_std": {"mu": cst.mu, "sd": cst.sd},
                                "hist": hist}, OUT / "models" / f"{name}.pt")
                    manifest[name] = dict(seconds=time.time() - t0, final_rec=hist[-1][1], final_kl=hist[-1][2],
                                          n_train=int(X.shape[0]))
                    log(f"{name}: rec {hist[-1][1]:.3f} kl {hist[-1][2]:.2f} ({time.time()-t0:.0f}s)")
    mfile = OUT / f"train_manifest_{'-'.join(FAMS) or 'none'}{'' if a.skip_common else '_common'}.json"
    if a.skip_common:                      # parallel chains: only the parameter-family VAEs in this process
        json.dump(manifest, open(mfile, "w"), indent=1)
        return
    # 2) IV-VAE on the training IV grids (no arbitrage constraint)
    Y = torch.as_tensor(real_train.reshape(len(real_train), -1), dtype=torch.float32)
    yst = Standardiser(Y)
    Xy = yst.fwd(Y).to(dev)
    for beta in BETAS:
        for lat in LATENTS:
            name = f"VAE_IV_b{beta:g}_z{lat}"
            t0 = time.time()
            vae, hist = train_beta_vae(Xy, lat, beta, epochs=a.epochs)
            torch.save({"state": vae.state_dict(), "dim": Xy.shape[1], "latent": lat, "beta": beta, "cond_dim": 0,
                        "family": "IV", "kind": "VAE", "x_std": {"mu": yst.mu, "sd": yst.sd}, "hist": hist},
                       OUT / "models" / f"{name}.pt")
            manifest[name] = dict(seconds=time.time() - t0, final_rec=hist[-1][1], final_kl=hist[-1][2])
            log(f"{name}: rec {hist[-1][1]:.3f} ({time.time()-t0:.0f}s)")
    # 3) MRS-J + CFM (Phase 1 model) on this market's training parameters
    if calib_file("MRSJ").exists():
        U, _ = theta_train("MRSJ")
        st = Standardiser(torch.as_tensor(U, dtype=torch.float32))
        cfm = train_cfm(st.fwd(torch.as_tensor(U, dtype=torch.float32)).to(dev), a.flow_steps, device=dev)
        torch.save({"state": cfm.state_dict(), "dim": U.shape[1], "x_std": {"mu": st.mu, "sd": st.sd}},
                   OUT / "models" / "CFM_MRSJ.pt")
        log("CFM_MRSJ trained")
    # 4) ours + VIX: frozen exact VAE, latent flow conditioned on log VIX
    c_tr = torch.as_tensor(logvix(D["dates"][D["train"]]), dtype=torch.float32)[:, None]
    cst = Standardiser(c_tr)
    for p in OURS:
        if not p.exists():
            log("missing", p)
            continue
        vae, blob = ours_vae(p)
        mu = ours_train_latents(vae, blob)
        lst = Standardiser(mu)
        torch.manual_seed(0)
        cfm = CFM(mu.shape[1], hidden=256, depth=4, cond_dim=1).to(dev)
        opt = torch.optim.AdamW(cfm.parameters(), lr=1e-3, weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.flow_steps, pct_start=0.05)
        Z, Cc = lst.fwd(mu), cst.fwd(c_tr).to(dev)
        ema = [q.detach().clone() for q in cfm.parameters()]
        for it in range(a.flow_steps):
            i = torch.randint(0, Z.shape[0], (256,), device=dev)
            loss = cfm.loss(Z[i], c=Cc[i])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(cfm.parameters(), 1.0)
            opt.step()
            sch.step()
            with torch.no_grad():
                torch._foreach_mul_(ema, 0.999)
                torch._foreach_add_(ema, [q.detach() for q in cfm.parameters()], alpha=0.001)
        with torch.no_grad():
            for e, q in zip(ema, cfm.parameters()):
                q.copy_(e)
        torch.save({"state": cfm.state_dict(), "z_std": {"mu": lst.mu, "sd": lst.sd},
                    "c_std": {"mu": cst.mu, "sd": cst.sd}, "base": str(p.name)},
                   OUT / "models" / f"VIXFLOW_{p.stem}.pt")
        log(f"VIXFLOW_{p.stem} trained (final loss {loss.item():.3f})")
    json.dump(manifest, open(mfile, "w"), indent=1)


# ------------------------------------------------------------------ stage: eval
def price(fam, U):
    model = make_model(fam, tenors)
    out = []
    with torch.no_grad():
        for s in range(0, len(U), a.chunk):
            u = torch.as_tensor(U[s:s + a.chunk], dtype=RDT, device=dev)
            out.append(surface_iv(model, u, K, N=None, Nmax=1024).cpu().numpy())
    return np.concatenate(out)


def validity(g):
    if a.market == "nifty":
        r = arbitrage.check(g, D["tenor_days"], D["grid"])
        return {k: float(np.mean(r[k]) * 100) for k in ("all", "butterfly", "calendar", "call_spread")}
    r = protocol.battery_discrete(np.where(np.isfinite(g), g, 0.2), tau, D["grid"])
    fin = np.all(np.isfinite(g) & (g > 0), (1, 2))
    return {k: float(np.mean(r[k] & fin) * 100) for k in ("all", "butterfly", "calendar", "call_spread")}


def score(g, rng):
    fin = np.all(np.isfinite(g), (1, 2))
    gf = g[fin]
    r = dict(n=int(len(g)), nonfinite_pct=float((~fin).mean() * 100))
    r["W1_ning"] = w1_exact(gf, real_test, rng) * 100 if len(gf) >= 10 else float("nan")
    r["SWD"] = protocol.swd(real_test, gf, n_proj=200) * 100 if len(gf) >= 10 else float("nan")
    r["MMD"] = protocol.mmd_rbf(real_test, gf) * 1e3 if len(gf) >= 10 else float("nan")
    r["W1_pooled"] = protocol.w1(real_test, gf) * 100 if len(gf) >= 10 else float("nan")
    r.update({f"valid_{k}": v for k, v in validity(g).items()})
    return r


RESULTS, SAMPLES = {}, {}


def record(name, gens, meta):
    """gens: list of (n, T, K) generated sets (one per rep). Store mean/sd of every metric."""
    rng = np.random.default_rng(7)
    reps = [score(g, rng) for g in gens]
    agg = {k: [float(np.nanmean([r[k] for r in reps])), float(np.nanstd([r[k] for r in reps]))] for k in reps[0]}
    agg.update(meta)
    RESULTS[name] = agg
    SAMPLES[name] = gens[0]
    log(f"{name:40s} W1 {agg['W1_ning'][0]:.3f}+-{agg['W1_ning'][1]:.3f}  SWD {agg['SWD'][0]:.3f}  "
        f"valid {agg['valid_all'][0]:.1f}%  cal {agg['valid_calendar'][0]:.1f}%")
    json.dump(RESULTS, open(OUT / "basepaper_results.json", "w"), indent=1)


def load_bvae(name):
    b = torch.load(OUT / "models" / f"{name}.pt", map_location=dev, weights_only=False)
    vae = BetaVAE(b["dim"], b["latent"], b["beta"], cond_dim=b["cond_dim"]).to(dev)
    vae.load_state_dict(b["state"])
    return vae.eval(), b


def stage_eval():
    test_dates = D["dates"][D["test"]]
    # reference rows
    RESULTS["_real_test"] = dict(n=n_test, **{f"valid_{k}": v for k, v in validity(real_test).items()})
    gens = []
    rng = np.random.default_rng(11)
    for r in range(a.reps):
        gens.append(real_train[rng.choice(len(real_train), n_test, replace=len(real_train) < n_test)])
    record("Empirical", gens, dict(group="base", model="Empirical", family="-", sampling="-"))

    # VAEs over parameters (Ning grid), CVAE, prior variants
    for fam in FAMS:
        U, ds = theta_train(fam)
        for kind in (["VAE", "CVAE"] if fam == "NJZB" else ["VAE"]):
            for beta in BETAS:
                for lat in LATENTS:
                    name = f"{kind}_{fam}_b{beta:g}_z{lat}"
                    if not (OUT / "models" / f"{name}.pt").exists():
                        log("missing", name)
                        continue
                    vae, b = load_bvae(name)
                    st = Standardiser(torch.zeros(2, b["dim"]))
                    st.mu, st.sd = b["x_std"]["mu"], b["x_std"]["sd"]
                    X = st.fwd(torch.as_tensor(U, dtype=torch.float32)).to(dev)
                    Ctr = Ctg = None
                    if kind == "CVAE":
                        cst = Standardiser(torch.zeros(2, 1))
                        cst.mu, cst.sd = b["c_std"]["mu"], b["c_std"]["sd"]
                        Ctr = cst.fwd(torch.as_tensor(logvix(ds), dtype=torch.float32)[:, None]).to(dev)
                        Ctg = cst.fwd(torch.as_tensor(logvix(test_dates), dtype=torch.float32)[:, None]).to(dev)
                    samplings = ["posterior"] + ([] if a.no_prior else ["prior"])
                    for smp in samplings:
                        gens = []
                        for r in range(a.reps):
                            g_ = torch.Generator(device=dev).manual_seed(1000 + r)
                            if smp == "posterior":
                                Zs = posterior_sample(vae, X, n_test, Ctr, Ctg, gen=g_)
                            else:
                                Zs = prior_sample(vae, n_test, Ctg, gen=g_, device=dev)
                            gens.append(price(fam, st.inv(Zs).double().cpu().numpy()))
                        record(f"{name}_{smp}", gens, dict(group="base", model=f"{LABEL[fam]}-{kind}", family=fam,
                                                           beta=beta, latent=lat, sampling=smp))
    # IV-VAE
    T_, K_ = real_test.shape[1:]
    for beta in BETAS:
        for lat in LATENTS:
            name = f"VAE_IV_b{beta:g}_z{lat}"
            if not (OUT / "models" / f"{name}.pt").exists():
                continue
            vae, b = load_bvae(name)
            st = Standardiser(torch.zeros(2, b["dim"]))
            st.mu, st.sd = b["x_std"]["mu"], b["x_std"]["sd"]
            X = st.fwd(torch.as_tensor(real_train.reshape(len(real_train), -1), dtype=torch.float32)).to(dev)
            for smp in ["posterior"] + ([] if a.no_prior else ["prior"]):
                gens = []
                for r in range(a.reps):
                    g_ = torch.Generator(device=dev).manual_seed(1000 + r)
                    Zs = posterior_sample(vae, X, n_test, gen=g_) if smp == "posterior" else prior_sample(vae, n_test, gen=g_, device=dev)
                    gens.append(st.inv(Zs).double().cpu().numpy().reshape(-1, T_, K_))
                record(f"{name}_{smp}", gens, dict(group="base", model="IV-VAE", family="IV", beta=beta, latent=lat,
                                                   sampling=smp))
    # PCA + KDE on CTMC parameters
    if "NJZB" in FAMS:
        U, _ = theta_train("NJZB")
        for kpc in LATENTS:
            pk = PCAKDE(U, kpc)
            rng = np.random.default_rng(5)
            gens = [price("NJZB", pk.sample(n_test, rng)) for _ in range(a.reps)]
            record(f"PCA_NJZB_k{kpc}", gens, dict(group="base", model="PCA+KDE", family="NJZB", latent=kpc,
                                                  bandwidth=pk.h, explained=pk.explained, sampling="kde"))
    # ours: MRS-J + CFM
    if (OUT / "models" / "CFM_MRSJ.pt").exists():
        b = torch.load(OUT / "models" / "CFM_MRSJ.pt", map_location=dev, weights_only=False)
        cfm = CFM(b["dim"]).to(dev)
        cfm.load_state_dict(b["state"])
        cfm.eval()
        st = Standardiser(torch.zeros(2, b["dim"]))
        st.mu, st.sd = b["x_std"]["mu"], b["x_std"]["sd"]
        gens = []
        for r in range(a.reps):
            torch.manual_seed(2000 + r)
            gens.append(price("MRSJ", st.inv(cfm.sample(n_test, device=dev, steps=64)).double().cpu().numpy()))
        record("Ours_MRSJ_CFM", gens, dict(group="ours", model="MRS-J + CFM", family="MRSJ", sampling="flow"))
    # ours: Exact LFM (unconditional and VIX-conditioned)
    for p in OURS:
        if not p.exists():
            continue
        vae, blob = ours_vae(p)
        cfg = blob["config"]
        fm = CFM(cfg["latent"], hidden=cfg["fm_hidden"], depth=cfg["fm_depth"]).to(dev)
        fm.load_state_dict(blob["fm"])
        fm.eval()
        lmu, lsd = blob["latent_std"]["mu"].to(dev), blob["latent_std"]["sd"].to(dev)
        gens = []
        for r in range(a.reps):
            torch.manual_seed(3000 + r)
            with torch.no_grad():
                zz = fm.sample(n_test, device=dev, steps=128) * lsd + lmu
                gens.append(np.concatenate([vae.decode_iv(zz[i:i + 500]).cpu().numpy() for i in range(0, n_test, 500)]))
        mix = cfg.get("mix", 3)
        record(f"Ours_{p.stem}", gens, dict(group="ours", model=f"Exact LFM eSSVIx{mix}", family=f"ESSVIx{mix}",
                                            seed=cfg.get("train_seed", 0), sampling="flow", conditional=False))
        vf = OUT / "models" / f"VIXFLOW_{p.stem}.pt"
        if vf.exists():
            b = torch.load(vf, map_location=dev, weights_only=False)
            cf = CFM(cfg["latent"], hidden=256, depth=4, cond_dim=1).to(dev)
            cf.load_state_dict(b["state"])
            cf.eval()
            c = (torch.as_tensor(logvix(test_dates), dtype=torch.float32, device=dev)[:, None]
                 - b["c_std"]["mu"].to(dev)) / b["c_std"]["sd"].to(dev)
            gens = []
            for r in range(a.reps):
                torch.manual_seed(4000 + r)
                with torch.no_grad():
                    zz = cf.sample(n_test, c=c, device=dev, steps=128) * b["z_std"]["sd"].to(dev) + b["z_std"]["mu"].to(dev)
                    gens.append(np.concatenate([vae.decode_iv(zz[i:i + 500]).cpu().numpy() for i in range(0, n_test, 500)]))
            record(f"OursVIX_{p.stem}", gens, dict(group="ours", model=f"Exact LFM eSSVIx{mix} + VIX",
                                                   family=f"ESSVIx{mix}", seed=cfg.get("train_seed", 0),
                                                   sampling="flow", conditional=True))
    # bootstrap CIs: our headline (seed-0 x3, unconditional and VIX) vs each base-paper model's best setting
    boot = {}
    base_best = {}
    for nm, r in RESULTS.items():
        if nm.startswith("_") or r.get("group") != "base" or r.get("sampling") not in ("posterior", "kde", "-"):
            continue
        key = r["model"]
        if key not in base_best or r["W1_ning"][0] < RESULTS[base_best[key]]["W1_ning"][0]:
            base_best[key] = nm
    heads = [n for n in RESULTS if n.startswith("Ours_") and "ESSVIx3" in RESULTS[n]["family"] and RESULTS[n].get("seed", 0) == 0]
    heads += [n for n in RESULTS if n.startswith("OursVIX_") and "ESSVIx3" in RESULTS[n]["family"] and RESULTS[n].get("seed", 0) == 0]
    rng = np.random.default_rng(99)
    for h in heads:
        for key, bn in base_best.items():
            A, B = SAMPLES[h], SAMPLES[bn]
            A, B = A[np.all(np.isfinite(A), (1, 2))], B[np.all(np.isfinite(B), (1, 2))]
            diffs = []
            for _ in range(a.boot):
                ti = rng.integers(0, n_test, n_test)
                ai, bi = rng.integers(0, len(A), n_test), rng.integers(0, len(B), n_test)
                rt = real_test[ti]
                diffs.append((w1_exact(A[ai], rt) - w1_exact(B[bi], rt)) * 100)
            d = np.array(diffs)
            boot[f"{h}__vs__{bn}"] = dict(mean=float(d.mean()), lo=float(np.percentile(d, 2.5)),
                                          hi=float(np.percentile(d, 97.5)), p_ours_better=float((d < 0).mean()))
            log(f"boot {h} vs {bn}: {d.mean():+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]")
    RESULTS["_bootstrap"] = boot
    RESULTS["_base_best"] = base_best
    RESULTS["_meta"] = dict(market=a.market, split=SPLITS[a.market], n_train=int(len(real_train)), n_test=n_test,
                            reps=a.reps, betas=BETAS, latents=LATENTS, epochs=a.epochs, minutes=(time.time() - T0) / 60)
    json.dump(RESULTS, open(OUT / "basepaper_results.json", "w"), indent=1)
    keep = {k: v[:300].astype(np.float32) for k, v in SAMPLES.items()}
    np.savez_compressed(OUT / "basepaper_samples.npz", **keep, real_test=real_test[:300].astype(np.float32))
    log("done")


if a.stage in ("train", "all"):
    stage_train()
if a.stage in ("eval", "all"):
    stage_eval()
