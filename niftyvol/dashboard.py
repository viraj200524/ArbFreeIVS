"""Read-only data and numerical operations behind the ArbFreeIVS web console (app.py).

Recorded benchmark statistics and interactive sample diagnostics deliberately
have different interfaces. No training, selection or artifact rewriting occurs.
"""
from io import BytesIO
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import arbitrage, protocol
from .black import black_otm, implied_vol
from .risk import BOOK_NAMES, score_archive


EXACT3 = "Exact LFM ×3 (3 trainings)"
METRICS = ("W1", "SWD", "MMD", "Q01", "Q99", "W1_level", "W1_term",
           "W1_skew", "W1_curvature", "band_coverage_98")
BOOK_LABELS = dict(zip(BOOK_NAMES, (
    "Short 1M straddle", "1W fixed-x risk reversal", "3M/1M straddle calendar",
    "Tail puts across six tenors")))
BOOK_DETAILS = (
    ("Short 1M straddle", "Sell a call and put at tenor index 2, x index 5.",
     "Short gamma and vega: large spot moves and volatility jumps hurt."),
    ("1W fixed-x risk reversal", "Buy the x=−0.30 put; sell the x=+0.18 call.",
     "Skew and directional asymmetry. Strikes are not solved from 25-delta."),
    ("3M/1M straddle calendar", "Buy the 3M straddle; sell the 1M straddle.",
     "Relative term-structure dynamics; gamma and vega do not cancel exactly."),
    ("Tail puts across six tenors", "Sell x=−0.30 puts at every represented tenor.",
     "Crash-tail, skew and maturity exposure; not a 1M-only 10-delta position."),
)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_npz(path):
    with np.load(path, allow_pickle=False) as source:
        return {key: np.array(source[key]) for key in source.files}


def mean_sd(value):
    if isinstance(value, dict):
        return value["mean_over_trainings"], value.get("sd_over_trainings", np.nan)
    if isinstance(value, (list, tuple)):
        return value[0], value[1] if len(value) > 1 else np.nan
    return value, np.nan


def generation_table(root, market):
    """Normalize heterogeneous JSON units; missing experiments stay missing."""
    root = Path(root)
    prefix = "ExactLFM" if market == "NIFTY" else "SPY_ExactLFM"
    suffix = "_complete_fm512" if market == "NIFTY" else "_fm512"
    directory = "generation_v2" if market == "NIFTY" else "spy"
    specs = [(EXACT3, "Unconditional", f"{directory}/gen_results_v2.json",
              f"{prefix}_ESSVIx3_z6{suffix}_3trainings", 1 if market == "NIFTY" else 1000, "pass_all"),
             ("Exact LFM ×2", "Unconditional", f"{directory}/gen_results_v2.json",
              f"{prefix}_ESSVIx2_z6{suffix}", 1 if market == "NIFTY" else 1000, "pass_all")]
    if market == "NIFTY":
        for label, key in (("MRS-J + CFM (Phase 1)", "theta_CFM_MRSJ"),
                           ("MRS-J + VAE (Phase 1)", "theta_VAE_MRSJ"),
                           ("NJZB + VAE (local)", "theta_VAE_NJZB"),
                           ("NJZB + CFM (local)", "theta_CFM_NJZB"),
                           ("Local penalised latent FM", "grid_latentFM_Brooks"),
                           ("Grid FM, no penalty", "grid_CFM"),
                           ("Grid VAE + penalty", "grid_VAE_penalty")):
            specs.append((label, "Unconditional", "generation/gen_results.json", key, 1000, "arb_all"))
        specs.append(("eSSVI ×2 parameter CFM", "Unconditional", "generation_v2/gen_results_v2.json", "ESSVIx2_CFM", 1, "pass_all"))
    else:
        for label, task, rel, key in (
            ("Adapted official latent FM", "Unconditional", "bajalica_lfm", None),
            ("Adapted DDPM", "Conditional", "diffusion", "JinAgarwal_DDPM"),
            ("ASD", "Conditional", "asd", "ASD_base"),
            ("ASD + limited LoRA", "Conditional", "asd_lora", "ASD_LoRA"),
            ("VolGAN raw", "Conditional", "volgan", "VolGAN_raw"),
            ("VolGAN reweighted", "Conditional", "volgan", "VolGAN_reweighted")):
            specs.append((label, task, f"spy/{rel}/metrics.json", key, 1000, "discrete_all"))
    rows, missing = [], []
    for label, task, rel, key, mmd_scale, valid_key in specs:
        path = root / "results" / rel
        if not path.exists():
            missing.append(rel)
            continue
        data = read_json(path)
        result = data.get(key) if key is not None else data
        if result is None:
            missing.append(f"{rel}:{key}")
            continue
        row = {"Model": label, "Task": task, "Source": f"results/{rel}"}
        for metric in METRICS:
            value, sd = mean_sd(result.get(metric, np.nan))
            scale = mmd_scale if metric == "MMD" else (100 if metric == "band_coverage_98" else 1)
            column = "MMD ×1,000" if metric == "MMD" else ("98% band coverage (%)" if metric == "band_coverage_98" else metric)
            row[column] = value * scale
            if metric in ("SWD", "W1"):
                row[metric + " SD"] = sd * scale
        row["Valid (%)"] = mean_sd(result.get(valid_key, np.nan))[0]
        row["SD describes"] = "3 independent trainings" if label == EXACT3 else "sampling seeds; one training"
        rows.append(row)
    floor_path = root / "results/noise_floors.json"
    if floor_path.exists() and market in read_json(floor_path):
        data = read_json(floor_path)[market]
        row = {"Model": "Empirical resampler (control)", "Task": "Control", "Valid (%)": np.nan,
               "Source": "results/noise_floors.json", "SD describes": "resampling variability"}
        for metric in METRICS:
            value, sd = mean_sd(data.get(metric, np.nan))
            column = "MMD ×1,000" if metric == "MMD" else ("98% band coverage (%)" if metric == "band_coverage_98" else metric)
            row[column] = value * (1000 if metric == "MMD" else (100 if metric == "band_coverage_98" else 1))
            if metric in ("SWD", "W1"):
                row[metric + " SD"] = sd
        rows.append(row)
    return pd.DataFrame(rows), sorted(set(missing))


def calibration_table(root, market):
    rows = []
    folder = "calibration" if market == "NIFTY" else "spy"
    if market == "NIFTY":
        for family, label in (("MRSJ", "MRS-J (Phase 1)"), ("NJZB", "NJZB (local adaptation)")):
            rel = f"results/calibration/calib_summary_{family}.json"
            path = Path(root) / rel
            if path.exists():
                for key, result in read_json(path).items():
                    if isinstance(result, dict) and "rmse_test" in result:
                        rows.append({"Decoder": label, "RMSE (vol points)": result["rmse_test"],
                                     "Population": "Retrospective labelled test dates", "Source": rel + ":" + key})
    for mix in (1, 2, 3):
        name = "ESSVI" + (f"x{mix}" if mix > 1 else "")
        rel = f"results/{folder}/calib_summary_{market}_{name}_g3e-05.json"
        path = Path(root) / rel
        if path.exists():
            data = read_json(path)
            rows.append({"Decoder": f"eSSVI ×{mix}", "RMSE (vol points)": data["rmse_test" if market == "NIFTY" else "rmse_all"],
                         "Population": "Retrospective labelled test dates" if market == "NIFTY" else "Full retrospective panel",
                         "Source": rel})
    return pd.DataFrame(rows)


def ablation_table(root, market):
    directory = "generation_v2" if market == "NIFTY" else "spy"
    path = Path(root) / f"results/{directory}/gen_results_v2.json"
    if not path.exists():
        return pd.DataFrame()
    data = read_json(path)
    rows = []
    for mix, latent in ((1, 6), (2, 6), (3, 4), (3, 6), (3, 8)):
        key = ("ExactLFM_" if market == "NIFTY" else "SPY_ExactLFM_") + ("ESSVI" if mix == 1 else f"ESSVIx{mix}") + f"_z{latent}" + ("_complete_fm512" if market == "NIFTY" else "_fm512")
        if key in data:
            result = data[key]
            rows.append({"Components M": mix, "Latent z": latent, "Reconstruction RMSE": result.get("recon_rmse_volpts", np.nan),
                         "SWD": mean_sd(result["SWD"])[0], "Source key": key})
    return pd.DataFrame(rows)


def grid_paths(root, market, mix=3):
    folder = "calibration" if market == "NIFTY" else "spy"
    family = "ESSVI" if mix == 1 else f"ESSVIx{mix}"
    return Path(root) / f"results/{folder}/calib_{market}_{family}_g3e-05.npz"


def sample_sources(root, market):
    folder = "generation_v2" if market == "NIFTY" else "spy"
    prefix = "ExactLFM" if market == "NIFTY" else "SPY_ExactLFM"
    suffix = "_complete_fm512" if market == "NIFTY" else "_fm512"
    specs = [(f"Exact LFM ×{m}", f"results/{folder}/gen_{prefix}_ESSVIx{m}_z6{suffix}.npz") for m in (3, 2)]
    if market == "NIFTY":
        specs += [("Local penalised latent FM", "results/generation/gen_grid_LFM.npz"),
                  ("MRS-J + CFM (Phase 1)", "results/generation/gen_theta_CFM_MRSJ.npz"),
                  ("MRS-J + VAE (Phase 1)", "results/generation/gen_theta_VAE_MRSJ.npz"),
                  ("NJZB + CFM (local)", "results/generation/gen_theta_CFM_NJZB.npz"),
                  ("NJZB + VAE (local)", "results/generation/gen_theta_VAE_NJZB.npz")]
    else:
        specs += [("Adapted official latent FM", "results/spy/bajalica_lfm/samples.npz"),
                  ("Adapted DDPM", "results/spy/diffusion/samples_ddpm.npz"),
                  ("ASD", "results/spy/asd/samples_ASD_base.npz"),
                  ("ASD + limited LoRA", "results/spy/asd_lora/samples_ASD_LoRA.npz"),
                  ("VolGAN raw", "results/spy/volgan/samples_VolGAN_raw.npz"),
                  ("VolGAN reweighted", "results/spy/volgan/samples_VolGAN_reweighted.npz")]
    return {label: Path(root) / rel for label, rel in specs if (Path(root) / rel).exists()}


def grid_check(iv, days, x, market, tol=1e-7):
    iv = np.asarray(iv, float)
    if iv.ndim == 2:
        iv = iv[None]
    if market == "NIFTY":
        result = arbitrage.check(iv, days, x, tol=tol)
        return {key: result[key] for key in ("bounds", "call_spread", "butterfly", "calendar", "all")}
    result = protocol.battery_discrete(iv, np.asarray(days) / 365, x, tol=tol)
    finite = np.all(np.isfinite(iv) & (iv > 0), axis=(-1, -2))
    return {key: value & finite for key, value in result.items()}


def kappa_grid(days, x, market):
    tau = np.asarray(days) / 365
    return np.broadcast_to(x, (len(days), len(x))) if market == "SPY" else np.exp(np.asarray(x)[None] * np.sqrt(tau)[:, None])


def price_blend(first, second, weight, days, x, market):
    if not 0 <= weight <= 1:
        raise ValueError("Mixture weight must lie in [0,1]")
    # Exact endpoints avoid introducing an inversion roundtrip at weight 0/1.
    if weight in (0, 1):
        return np.array(first if weight == 1 else second, copy=True)
    tau = np.asarray(days) / 365
    kap = kappa_grid(days, x, market)
    prices = weight * black_otm(kap, first * np.sqrt(tau)[:, None]) + (1 - weight) * black_otm(kap, second * np.sqrt(tau)[:, None])
    return implied_vol(prices, kap, tau[:, None])


def sample_exact(root, market, mix=3, n=16, seed=7, steps=32, device="cpu"):
    """Fresh draws from saved weights, preserving the caller's RNG state."""
    import torch
    devices = [torch.cuda.current_device()] if str(device).startswith("cuda") else []
    with torch.random.fork_rng(devices=devices):
        return _sample_exact(root, market, mix, n, seed, steps, device)


def _sample_exact(root, market, mix, n, seed, steps, device):
    import torch
    from .checkpoints import load_exact
    from .generative import CFM
    if not 1 <= n <= 128 or steps not in (16, 32, 64):
        raise ValueError("Use 1–128 samples and 16/32/64 Heun steps")
    if market not in ("NIFTY", "SPY") or mix not in (1, 2, 3):
        raise ValueError("Choose NIFTY/SPY and 1/2/3 components")
    folder = "generation_v2" if market == "NIFTY" else "spy"
    family = "ESSVI" if mix == 1 else f"ESSVIx{mix}"
    name = ("ExactLFM_" if market == "NIFTY" else "SPY_ExactLFM_") + family + "_z6" + ("_complete_fm512" if market == "NIFTY" else "_fm512")
    checkpoint = Path(root) / f"results/{folder}/{name}.pt"
    axes = read_npz(grid_paths(root, market, mix))
    vae, blob = load_exact(checkpoint, axes["tenor_days"], axes["x_grid"], device)
    cfg = blob["config"]
    if cfg.get("cond_history", False):
        raise ValueError("This demo requires an unconditional generation checkpoint")
    # The public wrapper preserves construction RNG; the draw uses its own seed.
    fm = CFM(cfg["latent"], hidden=cfg.get("fm_hidden", 256), depth=cfg.get("fm_depth", 4)).to(device)
    fm.load_state_dict(blob["fm"], strict=True)
    fm.eval()
    rng = torch.Generator(device=device).manual_seed(int(seed))
    x0 = torch.randn(n, cfg["latent"], generator=rng, device=device, dtype=next(fm.parameters()).dtype)
    with torch.no_grad():
        normalized = fm.sample(n, steps=steps, device=device, x0=x0)
        stats = blob["latent_std"]
        z = normalized * stats["sd"].to(device) + stats["mu"].to(device)
        iv = vae.decode_iv(z).cpu().numpy()
    return iv, checkpoint


def risk_rows(artifacts, level):
    rows = []
    for label, status, path, method, result in artifacts:
        for book in BOOK_NAMES:
            r = result["books"][book][str(level)]["methods"][method]
            p = r["kupiec_LR_p"][1]
            rows.append({"Model / artifact": label, "Protocol": status, "Book": BOOK_LABELS[book],
                         "Exceptions": r["k"], "Days": r["n"], "Exception rate (%)": 100 * r["exceed_rate"] if r["exceed_rate"] is not None else np.nan,
                         "Expected exceptions": r["n"] * (1 - level), "Kupiec p": p,
                         "POF result (5%)": "Not rejected" if p is not None and p > .05 else ("Rejected" if p is not None else "Unavailable"),
                         "FZ0": r["fz0"], "FZ0 domain failures": r["fz0_domain_failures"],
                         "Source": str(path)})
    return pd.DataFrame(rows)


def forecast_frame(path, method, book, level):
    z = read_npz(path)
    result = score_archive(z)
    im, ib, offset = result["methods"].index(method), BOOK_NAMES.index(book), (0 if level == .99 else 2)
    v, e = z["VE"][:, ib, im, offset:offset + 2].T
    y = z["REAL"][:, ib]
    valid = np.isfinite(y) & np.isfinite(v) & np.isfinite(e)
    return pd.DataFrame({"Origin": z.get("dates", z.get("days", np.arange(len(y)))),
                         "Realised P&L": y, "Negative VaR": -v, "Negative ES": -e,
                         "Exception": valid & (-y > v), "Forecast available": valid})


def npz_bytes(**arrays):
    buffer = BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


# Display names for the archived risk forecasts; keys are the labels used by publication.risk_artifacts.
RISK_DISPLAY = {
    "Causal memoryless": "Exact LFM · memoryless (causal)",
    "Causal history": "Exact LFM · 21-day history (causal)",
    "Historical FHS": "Filtered historical simulation (benchmark)",
    "Historical memoryless": "Exact LFM · memoryless (retrospective)",
    "Historical history refit": "Exact LFM · history refit (retrospective)",
    "Historical saved 40k flow": "Exact LFM · history, 40k-step flow (retrospective)",
    "Historical parameter CFM": "eSSVI ×2 parameter CFM (retrospective)",
    "Historical MRS-J CFM": "MRS-J parameter CFM (retrospective)",
    "Historical grid keep": "Grid CFM, invalid kept (retrospective)",
    "Historical grid discard": "Grid CFM, invalid discarded (retrospective)",
}


def observed_grids(root, market):
    """Complete observed (market) IV grids of the calibration panel, with their dates."""
    grid = read_npz(grid_paths(root, market))
    obs = grid["iv_mkt"]
    ok = np.all(np.isfinite(obs) & (obs > 0), axis=(1, 2))
    return obs[ok], grid["dates"][ok]


def exact_checkpoint(root, market, mix=3):
    folder = "generation_v2" if market == "NIFTY" else "spy"
    family = "ESSVI" if mix == 1 else f"ESSVIx{mix}"
    name = ("ExactLFM_" if market == "NIFTY" else "SPY_ExactLFM_") + family + "_z6" + ("_complete_fm512" if market == "NIFTY" else "_fm512")
    return Path(root) / f"results/{folder}/{name}.pt"


def checkpoint_summary(path):
    """Configuration and parameter counts of a saved exact generator."""
    import torch
    blob = torch.load(path, map_location="cpu", weights_only=False)
    count = lambda sd: int(sum(v.numel() for v in sd.values() if hasattr(v, "numel")))
    cfg = blob["config"]
    return {"config": cfg, "vae_params": count(blob["vae"]), "flow_params": count(blob["fm"]),
            "decoder_dim": int(blob["vae"]["u_mean"].numel())}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_registry(root):
    """Saved checkpoints the console can load, with role and size."""
    root = Path(root)
    rows = []
    for market in ("NIFTY", "SPY"):
        for mix in (3, 2, 1):
            path = exact_checkpoint(root, market, mix)
            if path.exists():
                rows.append({"Model": f"Exact LFM ×{mix}", "Market": market, "Role": "Unconditional generator",
                             "Path": path})
    for name, label in (("memoryless_seed0", "memoryless"), ("history_seed0", "21-day history")):
        path = root / "results/verified" / name / "checkpoint.pt"
        if path.exists():
            rows.append({"Model": f"Exact LFM risk · {label}", "Market": "NIFTY", "Role": "Conditional risk generator",
                         "Path": path})
    manifest = root / "models/manifest.json"
    if manifest.exists():
        for entry in read_json(manifest)["verified_existing_files"]:
            path = root / entry["path"]
            if path.exists():
                rows.append({"Model": path.stem, "Market": "SPY" if path.stem.startswith("SPY") else "NIFTY",
                             "Role": "Phase 1 / baseline export", "Path": path})
    for row in rows:
        row["Size (MB)"] = round(row["Path"].stat().st_size / 2**20, 2)
    return rows


# --------------------------------------------------------------------------- live pipeline (NIFTY, raw NSE files)
# Every stage below calls the same research functions that built the archived dataset
# (niftyvol.surface) and the same saved weights used for the recorded benchmarks.

def pipeline_dates(root):
    """Trading dates whose archived NIFTY grid is complete and whose raw bhavcopy year file exists."""
    root = Path(root)
    path = root / "data/processed/surfaces_NIFTY.npz"
    if not path.exists():
        return np.array([], dtype="datetime64[D]")
    archive = read_npz(path)
    dates = archive["dates"].astype("datetime64[D]")
    complete = np.all(np.isfinite(archive["iv"]), axis=(1, 2))
    years = {int(f.stem.rsplit("_", 1)[-1]) for f in (root / "data/raw").glob("fo_NIFTY_*.parquet")}
    have = np.array([d.astype(object).year in years for d in dates], bool)
    return dates[complete & have]


def raw_day(root, date):
    """All NIFTY rows of one NSE F&O bhavcopy, read straight from the raw parquet archive."""
    date = pd.Timestamp(date)
    path = Path(root) / f"data/raw/fo_NIFTY_{date.year}.parquet"
    raw = pd.read_parquet(path, filters=[("date", "==", date)])
    if raw.empty:
        raise ValueError(f"No NSE bhavcopy rows for {date.date()}")
    return raw


def index_close(root, date):
    ind = pd.read_parquet(Path(root) / "data/raw/index_close.parquet")
    row = ind[(ind["index"] == "NIFTY 50") & (ind["date"] == pd.Timestamp(date))]
    return float(row["close"].iloc[0]) if not row.empty else np.nan


def build_day(root, date):
    """Raw bhavcopy -> forwards -> OTM implied vols -> SVI slices -> 6x9 grid, for one day.

    Mirrors niftyvol.surface.build (same config, filters, weights and solver) so the result can be
    compared node by node with the archived dataset."""
    import time
    import warnings
    from .surface import SurfaceConfig, clean_day, fit_svi, grid_day
    cfg = SurfaceConfig()
    timings = {}
    t = time.perf_counter()
    raw = raw_day(root, date)
    timings["Read bhavcopy"] = time.perf_counter() - t
    spot = index_close(root, date)
    spot_source = "NIFTY 50 index close"
    if not np.isfinite(spot):
        fut = raw[raw["instrument"] == "FUT"].sort_values("expiry")
        spot, spot_source = float(fut["close"].iloc[0]), "near-month future close"
    t = time.perf_counter()
    quotes, forwards = clean_day(raw, spot, cfg)
    timings["Parity forwards + implied vols"] = time.perf_counter() - t
    t = time.perf_counter()
    rows = []
    for expiry, g in quotes.groupby("expiry"):
        if len(g) < cfg.min_quotes or (g["k"] < 0).sum() < 2 or (g["k"] >= 0).sum() < 1:
            continue
        weight = np.log1p(g["contracts"].values.astype(float))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p, rmse = fit_svi(g["k"].values, g["w"].values, g["tau"].iloc[0], weight)
        rows.append(dict(date=g["date"].iloc[0], expiry=expiry, days=int(g["days"].iloc[0]), tau=g["tau"].iloc[0],
                         a=p[0], b=p[1], rho=p[2], m=p[3], s=p[4], rmse=rmse, n=len(g),
                         kmin=g["k"].min(), kmax=g["k"].max(), F=g["F"].iloc[0], D=g["D"].iloc[0]))
    slices = pd.DataFrame(rows)
    timings["SVI smile fits"] = time.perf_counter() - t
    t = time.perf_counter()
    iv, extrap = grid_day(slices, cfg) if not slices.empty else (np.full((len(cfg.tenor_days), len(cfg.x_grid)), np.nan),
                                                                 np.zeros((len(cfg.tenor_days), len(cfg.x_grid)), bool))
    timings["Grid interpolation"] = time.perf_counter() - t
    archived = None
    path = Path(root) / "data/processed/surfaces_NIFTY.npz"
    if path.exists():
        archive = read_npz(path)
        hit = np.where(archive["dates"].astype("datetime64[D]") == np.datetime64(pd.Timestamp(date).date()))[0]
        if len(hit):
            archived = archive["iv"][hit[0]]
    return dict(date=pd.Timestamp(date), raw=raw, spot=spot, spot_source=spot_source, quotes=quotes, forwards=forwards,
                slices=slices, iv=iv, extrap=extrap, archived=archived, tenor_days=cfg.tenor_days, x_grid=cfg.x_grid,
                timings=timings)


def load_generator(root, market, mix=3, device="cpu"):
    """Saved exact VAE + unconditional latent flow (the recorded benchmark checkpoint)."""
    from .checkpoints import load_exact
    from .generative import CFM
    path = exact_checkpoint(root, market, mix)
    axes = read_npz(grid_paths(root, market, mix))
    vae, blob = load_exact(path, axes["tenor_days"], axes["x_grid"], device)
    cfg = blob["config"]
    fm = CFM(cfg["latent"], hidden=cfg.get("fm_hidden", 256), depth=cfg.get("fm_depth", 4)).to(device)
    fm.load_state_dict(blob["fm"], strict=True)
    fm.eval()
    return vae, fm, blob


def encode_surfaces(vae, blob, iv):
    """Posterior-mean latent codes of IV grids, normalised exactly as in training (missing nodes -> mean)."""
    import torch
    iv = np.asarray(iv, float)
    single = iv.ndim == 2
    iv = iv[None] if single else iv
    mu, sd = (np.asarray(blob["y_stats"][k]) for k in ("mu", "sd"))
    clean = np.where(np.isfinite(iv), iv, mu)
    with torch.no_grad():
        z = vae.encode(((clean - mu) / sd).reshape(len(clean), -1))[0].double().cpu().numpy()
    return z[0] if single else z


def exact_decode(vae, z):
    """Decode latent codes through the exact decoder; also return the mixture's components and weights."""
    import torch
    z = np.atleast_2d(np.asarray(z, float))
    with torch.no_grad():
        u = vae.to_params(torch.as_tensor(z, dtype=torch.float32))
        iv = vae.decoder.surface_iv(u, vae.k).cpu().numpy()
        dec = vae.decoder
        if hasattr(dec, "components"):
            parts, weights = dec.components(u)
            base = dec.base
        else:
            parts, weights, base = [u], torch.ones(len(u), 1, dtype=u.dtype), dec
        comp_iv = np.stack([base.surface_iv(p, vae.k).cpu().numpy() for p in parts], 1)       # (B, M, T, K)
        params = [{k: v.cpu().numpy() for k, v in base.unpack(p).items()} for p in parts]       # per component
    return dict(iv=iv, weights=weights.cpu().numpy(), comp_iv=comp_iv, params=params, u=u.cpu().numpy())


def flow_paths(vae, fm, blob, n=8, seed=7, steps=32):
    """Heun integration of the saved latent flow, keeping every intermediate state.

    Uses the same initial-noise draw and update rule as sample_exact, so the end points are identical."""
    import torch
    cfg = blob["config"]
    dtype = next(fm.parameters()).dtype
    rng = torch.Generator(device="cpu").manual_seed(int(seed))
    x = torch.randn(n, cfg["latent"], generator=rng, dtype=dtype)
    path = [x.clone()]
    h = 1.0 / steps
    with torch.no_grad():
        for i in range(steps):
            t = torch.full((n,), i * h)
            v1 = fm.v(x, t)
            v2 = fm.v(x + h * v1, t + h)
            x = x + 0.5 * h * (v1 + v2)
            path.append(x.clone())
        stats = blob["latent_std"]
        # same float32 arithmetic as sample_exact, so the path ends exactly at the returned codes
        latent_path = (torch.stack(path) * stats["sd"].cpu() + stats["mu"].cpu()).double().numpy()
    return latent_path, latent_path[-1].copy()


def nearest_days(iv, bank, dates):
    """For each surface, the historical date with the smallest RMSE (vol points) and that RMSE."""
    iv = np.asarray(iv, float)
    iv = iv[None] if iv.ndim == 2 else iv
    diff = (iv[:, None] - bank[None]) * 100
    rmse = np.sqrt(np.nanmean(diff ** 2, axis=(2, 3)))
    j = rmse.argmin(1)
    return [(str(dates[i])[:10], float(rmse[r, i])) for r, i in enumerate(j)]


# --------------------------------------------------------------------------- base-paper comparison (Ning et al. 2023)
# Same selection rules as scripts/make_results_basepaper.py, which produced the paper's tables.

BP_FAMILY = {"NJZB": "CTMC", "DEJD": "DE-JD", "GMJD": "GM-JD", "CGMY": "CGMY/KoBoL", "IV": "IV"}
BP_SPECS = (("CTMC-CVAE (VIX)", "CVAE", "NJZB", "posterior", True), ("CTMC-VAE", "VAE", "NJZB", "posterior", False),
            ("DE-JD-VAE", "VAE", "DEJD", "posterior", False), ("GM-JD-VAE", "VAE", "GMJD", "posterior", False),
            ("CGMY/KoBoL-VAE", "VAE", "CGMY", "posterior", False), ("IV-VAE", "VAE", "IV", "posterior", False),
            ("PCA+KDE (CTMC)", "PCA", "NJZB", "kde", False))
BP_CALIBRATION = (("NJZB", "CTMC regime switching", "Base paper"), ("DEJD", "Double-exponential JD (Kou)", "Base paper"),
                  ("GMJD", "Gaussian-mixture JD", "Base paper"), ("CGMY", "CGMY / KoBoL", "Base paper"),
                  ("MRSJ", "MRS-J", "Ours"), ("ESSVI", "Global eSSVI", "Ours"),
                  ("ESSVIx2", "eSSVI ×2 mixture", "Ours"), ("ESSVIx3", "eSSVI ×3 mixture", "Ours"))
BP_DIMS = {"NIFTY": {"NJZB": 54, "DEJD": 30, "GMJD": 42, "CGMY": 30, "MRSJ": 34, "ESSVI": 18, "ESSVIx2": 37, "ESSVIx3": 56},
           "SPY": {"NJZB": 144, "DEJD": 80, "GMJD": 112, "CGMY": 80, "MRSJ": 74, "ESSVI": 48, "ESSVIx2": 97, "ESSVIx3": 146}}


def basepaper_results(root, market):
    path = Path(root) / f"results/basepaper/{market.lower()}/basepaper_results.json"
    return read_json(path) if path.exists() else None


def _bp_grid(R, kind, fam, sampling):
    target = "PCA+KDE" if kind == "PCA" else ("IV-VAE" if fam == "IV" else f"{BP_FAMILY[fam]}-{kind}")
    by_z, best = {}, None
    for name, r in R.items():
        if name.startswith("_") or r.get("family") != fam or r.get("sampling") != sampling or r.get("model") != target:
            continue
        by_z.setdefault(r.get("latent"), []).append(r["W1_ning"][0])
        if best is None or r["W1_ning"][0] < R[best]["W1_ning"][0]:
            best = name
    return {z: float(np.mean(v)) for z, v in by_z.items()}, best


def basepaper_table(root, market):
    """One row per model on the base paper's held-out protocol: W1 by latent size (β-averaged), best setting, ours."""
    R = basepaper_results(root, market)
    if R is None:
        return pd.DataFrame()
    rows = []
    for label, kind, fam, sampling, conditional in BP_SPECS:
        by_z, best = _bp_grid(R, kind, fam, sampling)
        if not best:
            continue
        r = R[best]
        rows.append({"Model": label, "Group": "Base paper", "Conditional": conditional,
                     **{f"z={z}": by_z.get(z, np.nan) for z in (3, 5, 10, 15)},
                     "W1": r["W1_ning"][0], "W1 SD": np.nan, "SWD": r["SWD"][0], "MMD": r["MMD"][0],
                     "Valid (%)": r["valid_all"][0], "Calendar valid (%)": r["valid_calendar"][0],
                     "Setting": (f"β={r['beta']:g}, z={r['latent']}" if "beta" in r else f"k={r.get('latent')}"), "Key": best})
    if "Empirical" in R:
        r = R["Empirical"]
        rows.append({"Model": "Empirical (training set)", "Group": "Reference", "Conditional": False,
                     "W1": r["W1_ning"][0], "W1 SD": np.nan, "SWD": r["SWD"][0], "MMD": r["MMD"][0],
                     "Valid (%)": r["valid_all"][0], "Calendar valid (%)": r["valid_calendar"][0], "Setting": "—", "Key": "Empirical"})
    ours = {}
    for name, r in R.items():
        if not name.startswith("_") and r.get("group") == "ours":
            ours.setdefault((r["model"], bool(r.get("conditional", False))), []).append(name)
    for (model, conditional), names in sorted(ours.items(), key=lambda kv: kv[0][1]):
        w1 = np.array([R[n]["W1_ning"][0] for n in names])
        rows.append({"Model": f"{model} (ours)", "Group": "Ours", "Conditional": conditional,
                     "W1": float(w1.mean()), "W1 SD": float(w1.std()) if len(w1) > 1 else np.nan,
                     "SWD": float(np.mean([R[n]["SWD"][0] for n in names])), "MMD": float(np.mean([R[n]["MMD"][0] for n in names])),
                     "Valid (%)": float(np.mean([R[n]["valid_all"][0] for n in names])),
                     "Calendar valid (%)": float(np.mean([R[n]["valid_calendar"][0] for n in names])),
                     "Setting": f"fixed in advance · {len(names)} training{'s' if len(names) > 1 else ''}", "Key": names[0]})
    return pd.DataFrame(rows)


def basepaper_bootstrap(root, market):
    """Bootstrap 95% intervals of W1(ours) − W1(best setting of each base model)."""
    R = basepaper_results(root, market)
    if R is None:
        return pd.DataFrame()
    rows = []
    for key, v in R.get("_bootstrap", {}).items():
        ours, base = key.split("__vs__")
        rows.append({"Ours": R[ours]["model"], "Conditional": bool(R[ours].get("conditional", False)),
                     "Base model": R[base]["model"], "Base key": base, "Difference": v["mean"], "Low": v["lo"], "High": v["hi"],
                     "P(ours better)": v.get("p_ours_better", np.nan)})
    return pd.DataFrame(rows)


def basepaper_meta(root, market):
    R = basepaper_results(root, market)
    return ({**R.get("_meta", {}), "real_test": R.get("_real_test", {})} if R else {})


def family_calibration(root):
    """Panel-fit RMSE (vol points, all calibrated days) of every pricing family, both markets."""
    root = Path(root)
    rows = []
    for fam, label, group in BP_CALIBRATION:
        row = {"Family": label, "Group": group, "Key": fam}
        for market in ("NIFTY", "SPY"):
            folder = "results/calibration" if market == "NIFTY" else "results/spy"
            name = (f"calib_summary_{market}_{fam}_g3e-05.json" if fam.startswith("ESSVI")
                    else f"calib_summary_{'SPY_' if market == 'SPY' else ''}{fam}.json")
            path = root / folder / name
            value = cal = np.nan
            if path.exists():
                data = read_json(path)
                summary = data if "rmse_all" in data else next(iter(data.values()))
                value = summary["rmse_all"]
                cal = 100 * summary.get("continuum_calendar_violation_rate", 0.0)
            row[f"{market} RMSE"] = value
            row[f"{market} dim"] = BP_DIMS[market][fam]
            row[f"{market} calendar-violating days (%)"] = cal
        rows.append(row)
    return pd.DataFrame(rows)


def verify_artifacts(root):
    """Recompute SHA-256 of every file with a recorded hash; returns one row per file."""
    root = Path(root)
    checks = []
    for name in ("memoryless_seed0", "history_seed0"):
        run = root / "results/verified" / name
        record = run / "release_verification.json"
        if not record.exists():
            checks.append({"Group": f"Risk run · {name}", "File": "release_verification.json", "Matches": False})
            continue
        for fname, expected in read_json(record)["files"].items():
            path = run / fname
            checks.append({"Group": f"Risk run · {name}", "File": fname,
                           "Matches": path.exists() and sha256(path) == expected})
    manifest = root / "models/manifest.json"
    if manifest.exists():
        for entry in read_json(manifest)["verified_existing_files"]:
            path = root / entry["path"]
            checks.append({"Group": "Model registry", "File": entry["path"],
                           "Matches": path.exists() and sha256(path) == entry["sha256"]})
    return checks
