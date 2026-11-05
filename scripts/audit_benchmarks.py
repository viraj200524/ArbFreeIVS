"""Independent audit of the generation benchmark tables.

For every stored sample bank this recomputes the fidelity metrics and the static battery with one
harness, against one reference per market, and compares them with the recorded JSON aggregates. It also
measures how validity depends on the tolerance, and bootstraps the close SWD comparisons.

    python scripts/audit_benchmarks.py            -> results/benchmark_audit.json

Stored banks hold the first sampling seed (2,000 surfaces), so recomputed values are checks on recorded
5-seed x 5,000 aggregates, not replacements for them.
"""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from niftyvol import dashboard as d, metrics, protocol  # noqa: E402
from niftyvol.black import black_call  # noqa: E402

TOLS = (1e-9, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
SPLIT = np.datetime64("2024-07-01")
SD_KEYS = ("W1", "SWD", "MMD ×1,000", "Q01", "Q99", "W1_level", "W1_term", "W1_skew", "W1_curvature")
BANKS = {
    "NIFTY": {"Exact LFM ×3 (3 trainings)": ["results/generation_v2/gen_ExactLFM_ESSVIx3_z6_complete_fm512.npz",
                                             "results/generation_v2/gen_ExactLFM_ESSVIx3_z6_complete_fm512_ts1.npz",
                                             "results/generation_v2/gen_ExactLFM_ESSVIx3_z6_complete_fm512_ts2.npz"],
              "Exact LFM ×2": ["results/generation_v2/gen_ExactLFM_ESSVIx2_z6_complete_fm512.npz"],
              "eSSVI ×2 parameter CFM": ["results/generation_v2/gen_ESSVIx2_CFM.npz"],
              "MRS-J + CFM (Phase 1)": ["results/generation/gen_theta_CFM_MRSJ.npz"],
              "MRS-J + VAE (Phase 1)": ["results/generation/gen_theta_VAE_MRSJ.npz"],
              "NJZB + VAE (local)": ["results/generation/gen_theta_VAE_NJZB.npz"],
              "NJZB + CFM (local)": ["results/generation/gen_theta_CFM_NJZB.npz"],
              "Local penalised latent FM": ["results/generation/gen_grid_LFM.npz"]},
    "SPY": {"Exact LFM ×3 (3 trainings)": ["results/spy/gen_SPY_ExactLFM_ESSVIx3_z6_fm512.npz",
                                           "results/spy/gen_SPY_ExactLFM_ESSVIx3_z6_fm512_ts1.npz",
                                           "results/spy/gen_SPY_ExactLFM_ESSVIx3_z6_fm512_ts2.npz"],
            "Exact LFM ×2": ["results/spy/gen_SPY_ExactLFM_ESSVIx2_z6_fm512.npz"],
            "Adapted official latent FM": ["results/spy/bajalica_lfm/samples.npz"],
            "Adapted DDPM": ["results/spy/diffusion/samples_ddpm.npz"],
            "ASD": ["results/spy/asd/samples_ASD_base.npz"],
            "ASD + limited LoRA": ["results/spy/asd_lora/samples_ASD_LoRA.npz"],
            "VolGAN raw": ["results/spy/volgan/samples_VolGAN_raw.npz"],
            "VolGAN reweighted": ["results/spy/volgan/samples_VolGAN_reweighted.npz"]},
}
CLOSE = {"NIFTY": ("Exact LFM ×3 (3 trainings)", "Local penalised latent FM"),
         "SPY": ("Exact LFM ×3 (3 trainings)", "Adapted DDPM")}


def reference(market):
    grid = d.read_npz(d.grid_paths(ROOT, market))
    obs = grid["iv_mkt"]
    keep = np.all(np.isfinite(obs) & (obs > 0), axis=(1, 2))
    if market == "NIFTY":
        keep &= grid["dates"] < SPLIT
    return obs[keep], grid["tenor_days"], grid["x_grid"]


def fidelity(real, gen, x, tau, market):
    ok = np.all(np.isfinite(gen), axis=(1, 2))
    gen = gen[ok]
    out = {"n": int(ok.sum()), "W1": protocol.w1(real, gen) * 100, "SWD": protocol.swd(real, gen) * 100,
           "MMD ×1,000": protocol.mmd_rbf(real, gen) * 1e3}
    out.update({k: v * 100 for k, v in protocol.quantile_errors(real, gen, qs=(.01, .99)).items()})
    shapes = (lambda s: metrics.shape_factors(s, x)) if market == "NIFTY" else (lambda s: protocol.shape_factors(s, x))
    a, b = shapes(real), shapes(gen)
    out.update({f"W1_{k}": protocol.w1(a[k], b[k]) * 100 for k in a})
    return out


def slacks(iv, days, x, market):
    """Smallest slack of each constraint per surface, plus the share of tested inequalities that fail at 1e-7.

    A surface passes a constraint at tolerance t exactly when its slack is >= -t, so one pass gives the
    battery at every tolerance. Matches arbitrage.check (NIFTY) and protocol.battery_discrete (SPY).
    """
    tau = np.asarray(days, float) / 365.0
    kap = d.kappa_grid(days, x, market)
    k = np.log(kap)
    c = black_call(kap, iv * np.sqrt(tau)[:, None])
    low, high = np.maximum(1 - kap, 0), 1.0
    bound = np.minimum(c - low, high - c)
    s = np.diff(c, axis=-1) / np.diff(kap, axis=-1)
    spread = np.minimum(-s, s + 1)
    s0 = (c[..., :1] - 1.0) / kap[:, :1]
    fly = np.diff(np.concatenate([s0, s], axis=-1), axis=-1)
    w = iv ** 2 * tau[:, None]
    cal = []
    for i in range(len(tau) - 1):
        if market == "NIFTY":
            xp, xq = k[i + 1], k[i]
            slope = (w[..., i + 1, 1:] - w[..., i + 1, :-1]) / np.diff(xp)
            idx = np.clip(np.searchsorted(xp, xq) - 1, 0, len(xp) - 2)
            wn = w[..., i + 1, :][..., idx] + slope[..., idx] * (xq - xp[idx])
        else:
            wn = w[..., i + 1, :]
        cal.append(wn - w[..., i, :])
    cal = np.stack(cal, axis=-2)
    groups = {"bounds": bound, "call_spread": spread, "butterfly": fly, "calendar": cal}
    worst = {key: v.reshape(len(iv), -1).min(1) for key, v in groups.items()}
    point = {key: float(np.mean(v < -1e-7)) * 100 for key, v in groups.items()}
    worst["all"] = np.min(np.stack(list(worst.values())), axis=0)
    return worst, point


def validity(bank, days, x, market):
    bank = bank[np.all(np.isfinite(bank) & (bank > 0), axis=(1, 2))]
    worst, point = slacks(bank, days, x, market)
    sweep = {f"{t:g}": {key: 100 * float(np.mean(v >= -t)) for key, v in worst.items()} for t in TOLS}
    battery = {key: 100 * float(np.mean(v)) for key, v in d.grid_check(bank, days, x, market).items()}
    breach = -worst["all"][worst["all"] < -1e-7]
    return {"n": len(bank), "sweep": sweep, "battery_1e-7": battery, "pointwise_fail_pct": point,
            "median_worst_breach": float(np.median(breach)) if len(breach) else 0.0,
            "battery_matches_slacks": bool(np.allclose([battery[k] for k in battery], [sweep["1e-07"][k] for k in battery]))}


def bootstrap_gap(real, a, b, reps=300, n_proj=100, seed=0):
    """Percentile CI for SWD(a) - SWD(b), resampling real and both generators with common projections."""
    rng = np.random.default_rng(seed)
    X, A, B = (s.reshape(len(s), -1) for s in (real, a, b))
    P = rng.standard_normal((X.shape[1], n_proj))
    P /= np.linalg.norm(P, axis=0, keepdims=True)
    Xp, Ap, Bp = X @ P, A @ P, B @ P

    def swd(u, v):
        return float(np.mean([protocol.w1(u[:, i], v[:, i]) for i in range(n_proj)])) * 100

    gaps = []
    for _ in range(reps):
        r = Xp[rng.integers(0, len(Xp), len(Xp))]
        gaps.append(swd(r, Ap[rng.integers(0, len(Ap), len(Ap))]) - swd(r, Bp[rng.integers(0, len(Bp), len(Bp))]))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {"point": swd(Xp, Ap) - swd(Xp, Bp), "ci95": [float(lo), float(hi)], "reps": reps, "projections": n_proj}


def main():
    out = {}
    for market, banks in BANKS.items():
        real, days, x = reference(market)
        tau = days / 365
        table = d.generation_table(ROOT, market)[0].set_index("Model")
        rows, gen = {}, {}
        for label, paths in banks.items():
            per = [fidelity(real, d.read_npz(ROOT / p)["iv"], x, tau, market) for p in paths]
            bank = d.read_npz(ROOT / paths[0])["iv"]
            gen[label] = bank
            row = {"recomputed": {k: float(np.mean([r[k] for r in per])) for k in per[0]}, "banks": len(paths)}
            row["recorded"] = {k: (None if k not in table.columns or not np.isfinite(table.loc[label, k]) else float(table.loc[label, k]))
                               for k in SD_KEYS}
            row["recorded_valid"] = float(table.loc[label, "Valid (%)"])
            row["validity"] = validity(bank, days, x, market)
            rows[label] = row
            print(market, label, {k: round(row["recomputed"][k], 3) for k in ("W1", "SWD", "Q99")}, row["validity"]["sweep"]["1e-07"]["all"], flush=True)
        observed = validity(d.observed_grids(ROOT, market)[0], days, x, market)
        a, b = CLOSE[market]
        gap = bootstrap_gap(real, gen[a], gen[b])
        out[market] = {"n_reference": len(real), "models": rows, "observed": observed, "swd_gap": {"a": a, "b": b, **gap}}
        print(market, "gap", gap, flush=True)
    path = ROOT / "results/benchmark_audit.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
