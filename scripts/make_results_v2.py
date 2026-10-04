"""Phase 2/3 paper tables and figures from the stored results (CPU, numpy / matplotlib only).

Inputs: results/{calibration, spy, generation, generation_v2, risk_v2}/..., results/noise_floors.json
Outputs (paper/research_paper/):
  tab_decoders.tex  calibration error of the exact decoders, NIFTY and SPY
  tab_spy.tex       SPY head-to-head against the official baselines
  tab_spyref.tex    SPY reference-aware evaluation (persistence, arbitrage-free projection)
  tab_nifty.tex     NIFTY unconditional generation (replaces Phase 1 tab_gen.tex in the paper)
  tab_ablation.tex  mixture size M and latent size z
  tab_risk.tex      Phase 3 VaR / ES backtest with FZ0 and Diebold-Mariano
  tab_noise.tex     condition-noise selection of the exact risk generators
  figs/fig_spy_shapes.png, figs/fig_risk.png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol import protocol  # noqa: E402

PAPER = ROOT / "paper" / "research_paper"
FIG = PAPER / "figs"
RES = ROOT / "results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#7b4fd0"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 320, "axes.axisbelow": True})
J = lambda p: json.load(open(RES / p))                                           # noqa: E731
SPY, NIF = J("spy/gen_results_v2.json"), J("generation_v2/gen_results_v2.json")
FLOOR = J("noise_floors.json")


def m(r, k, scale=1.0):
    v = r[k]
    return (v[0] if isinstance(v, list) else v) * scale


def sd(r, k, scale=1.0):
    v = r[k]
    return v[1] * scale if isinstance(v, list) else 0.0


def table(path, caption, label, colspec, header, rows, star=True, width=r"\textwidth"):
    env = "table*" if star else "table"
    out = [rf"\begin{{{env}}}[t]", r"\footnotesize", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
           rf"\begin{{tabularx}}{{{width}}}{{{colspec}}}", r"\toprule"] + header + [r"\midrule"] + rows + \
          [r"\bottomrule", r"\end{tabularx}", rf"\end{{{env}}}"]
    (PAPER / path).write_text("\n".join(out), encoding="utf-8")


# ------------------------------------------------------------------ decoders
def decoders():
    def summ(p):
        f = RES / p
        return json.load(open(f)) if f.exists() else None
    rows = []
    spec = [("MRS-J (34)", "calibration/calib_summary_MRSJ.json", None),
            ("global eSSVI ($3N$)", "calibration/calib_summary_NIFTY_ESSVI_g3e-05.json", "spy/calib_summary_SPY_ESSVI_g3e-05.json"),
            ("eSSVI $\\times$ 2 mixture ($6N{+}1$)", "calibration/calib_summary_NIFTY_ESSVIx2_g3e-05.json", "spy/calib_summary_SPY_ESSVIx2_g3e-05.json"),
            ("eSSVI $\\times$ 3 mixture ($9N{+}2$)", "calibration/calib_summary_NIFTY_ESSVIx3_g3e-05.json", "spy/calib_summary_SPY_ESSVIx3_g3e-05.json")]
    for lab, fn, fs in spec:
        a, b = summ(fn), summ(fs) if fs else None
        if a is None:
            continue
        nt = a.get("rmse_test", a.get("rmse_train_test", [None, None])[1] if isinstance(a.get("rmse_train_test"), list) else None)
        p50 = a.get("day_rmse_p50_p90_p99", [np.nan])[0]
        if lab.startswith("MRS-J"):                                     # Phase 1 summary (tab_calib.tex)
            nt, p50 = 0.68, 0.55
        rows.append(f"{lab} & {nt:.2f} & {p50:.2f} & "
                    + (f"{b['rmse_all']:.2f} & {b['day_rmse_p50_p90_p99'][0]:.2f} & {b['day_rmse_p50_p90_p99'][2]:.2f}" if b else "-- & -- & --")
                    + r" & 100.0 \\")
    table("tab_decoders.tex",
          r"Panel calibration of the exact decoders (implied-volatility RMSE, vol points). NIFTY: out-of-sample "
          r"test period, 6 tenors $\times$ 9 nodes; SPY: all 1{,}008 days, 16 tenors $\times$ 32 nodes. Every fitted "
          r"surface passes the discrete static battery (last column). $N$ is the number of tenors.",
          "tab:decoders", r"@{}X rr rrr r@{}",
          [r"\hdr & \multicolumn{2}{c}{\textbf{NIFTY}} & \multicolumn{3}{c}{\textbf{SPY}} & \\",
           r"\hdr \textbf{Decoder (dim.)} & test & day p50 & all & day p50 & day p99 & valid (\%) \\"],
          rows, star=False, width=r"\columnwidth")


# ------------------------------------------------------------------ SPY head-to-head
def spy():
    K = [("W1", 3), ("SWD", 3), ("MMD", 2), ("Q99", 2), ("W1_level", 2), ("W1_term", 2), ("W1_skew", 2), ("W1_curvature", 2)]
    ours = SPY["SPY_ExactLFM_ESSVIx3_z6_fm512_3trainings"]
    o_all = SPY["SPY_ExactLFM_ESSVIx3_z6_fm512"]
    entries = [
        (r"\textbf{Exact LFM, eSSVI$\times$3 (ours)}", "U", "3 trainings", None),
        (r"Exact LFM, eSSVI$\times$2 (ours)", "U", None, SPY["SPY_ExactLFM_ESSVIx2_z6_fm512"]),
        (r"Latent FM \cite{lfm26}", "U", None, J("spy/bajalica_lfm/metrics.json")),
        (r"DDPM \cite{diffusion25}", "C", None, J("spy/diffusion/metrics.json")["JinAgarwal_DDPM"]),
        (r"ASD \cite{han26}", "C", None, J("spy/asd/metrics.json")["ASD_base"]),
        (r"ASD + LoRA penalty \cite{han26}", "C", None, J("spy/asd_lora/metrics.json")["ASD_LoRA"]),
        (r"VolGAN, raw \cite{volgan}", "C", None, J("spy/volgan/metrics.json")["VolGAN_raw"]),
        (r"VolGAN, re-weighted \cite{volgan}", "C", None, J("spy/volgan/metrics.json")["VolGAN_reweighted"]),
    ]
    rows = []
    for lab, cond, tag, r in entries:
        cells = []
        for k, d in K:
            if tag:
                v = ours[k]["mean_over_trainings"] if k in ours else m(o_all, k)
                s = ours[k]["sd_over_trainings"] if k in ours else 0.0
                if k == "MMD":
                    v, s = m(o_all, k, 1e3), 0.0
                cells.append(f"{v:.{d}f}" + (f"$\\pm${s:.{d}f}" if k in ("W1", "SWD") else ""))
            else:
                sc = 1e3 if k == "MMD" else 1.0
                cells.append(f"{m(r, k, sc):.{d}f}")
        valid = 100.0 if tag else m(r, "discrete_all")
        rows.append(f"{lab} & {cond} & " + " & ".join(cells) + f" & {valid:.1f}" + r" \\")
        if lab.startswith("Exact LFM, eSSVI$\\times$2"):
            rows.append(r"\midrule")
    f = FLOOR["SPY"]
    rows.append(r"\midrule")
    rows.append(r"Perfect resampler (noise floor) & -- & " + " & ".join(
        (f"{f[k][0] * (1e3 if k == 'MMD' else 1):.{d}f}") for k, d in K) + r" & 16.6$^\dagger$ \\")
    table("tab_spy.tex",
          r"SPY 2020--2023, same cube (official constructor of \cite{lfm26}, 16 tenors $\times$ 32 K/S), same metric code, "
          r"5 sampling seeds $\times$ 5{,}000 surfaces; distances in vol points (MMD $\times10^3$). U: unconditional; "
          r"C: conditioned on real history (every training day). Ours: mean $\pm$ s.d.\ over 3 independent trainings. "
          r"`Valid': share of samples passing the discrete static battery. $^\dagger$share of the real cube itself.",
          "tab:spy", r"@{}X c rrrrrrrr r@{}",
          [r"\hdr \textbf{Method} & & $\mathcal W_1$ & SWD & MMD & Q99 & level & term & skew & curv. & Valid (\%) \\"],
          rows)


def spyref():
    R = J("spy/reference_eval.json")
    order = [("Exact LFM (ours, eSSVIx3, z6, flow 512x6)", r"\textbf{Exact LFM, eSSVI$\times$3 (ours)}"),
             ("persistence (real day t as sample for t+1)", r"Persistence (day $t$ as the sample for $t{+}1$)"),
             ("Jin-Agarwal DDPM (official, conditional)", r"DDPM \cite{diffusion25}"),
             ("Han et al. ASD (official, conditional)", r"ASD \cite{han26}"),
             ("Han et al. ASD + LoRA (official, conditional)", r"ASD + LoRA \cite{han26}"),
             ("Bajalica LFM (official)", r"Latent FM \cite{lfm26}"),
             ("eSSVIx3 projection (bootstrap; the AF reference itself)", r"AF reference, resampled (floor)")]
    rows = []
    for k, lab in order:
        r = R[k]
        rows.append(f"{lab} & {r['vs_real_W1'][0]:.3f} & {r['vs_real_SWD'][0]:.3f} & {r['vs_projection_W1'][0]:.3f} & "
                    f"{r['vs_projection_SWD'][0]:.3f} & {r['discrete_all']:.1f}" + r" \\")
    table("tab_spyref.tex",
          r"Reference-aware evaluation on SPY (equal $n=2{,}000$ per method, 5 reference draws). `AF reference' is the "
          r"eSSVI$\times$3 panel fit of the same history, the closest arbitrage-free version of the market "
          r"(0.38 vol pts from it); only 16.6\% of the real cube is itself arbitrage-free.",
          "tab:spyref", r"@{}X rr rr r@{}",
          [r"\hdr & \multicolumn{2}{c}{\textbf{vs real cube}} & \multicolumn{2}{c}{\textbf{vs AF reference}} & \\",
           r"\hdr \textbf{Method} & $\mathcal W_1$ & SWD & $\mathcal W_1$ & SWD & Valid (\%) \\"],
          rows, star=False, width=r"\columnwidth")


# ------------------------------------------------------------------ NIFTY
def nifty():
    P1 = J("generation/gen_results.json")
    K = [("W1", 3), ("SWD", 3), ("MMD", 2), ("Q01", 2), ("W1_level", 2), ("W1_term", 2), ("W1_skew", 2), ("W1_curvature", 2)]
    ours = NIF["ExactLFM_ESSVIx3_z6_complete_fm512_3trainings"]
    rows = []
    cells = []
    for k, d in K:
        cells.append(f"{ours[k]['mean_over_trainings']:.{d}f}" + (f"$\\pm${ours[k]['sd_over_trainings']:.{d}f}" if k in ("W1", "SWD") else ""))
    rows.append(r"\textbf{Exact LFM, eSSVI$\times$3 (ours)} & exact & " + " & ".join(cells) + r" & 100.0 \\")
    r = NIF["ExactLFM_ESSVIx2_z6_complete_fm512"]
    rows.append(r"Exact LFM, eSSVI$\times$2 (ours) & exact & " + " & ".join(f"{m(r, k):.{d}f}" for k, d in K) + r" & 100.0 \\")
    for key, lab, mech in (("theta_CFM_MRSJ", r"MRS-J + CFM (Phase 1)", "exact"),
                           ("theta_VAE_NJZB", r"NJZB + VAE \cite{arbfree23}", r"--$^\ast$"),
                           ("grid_latentFM_Brooks", r"Latent FM \cite{lfm26}", "penalty"),
                           ("grid_CFM", r"Grid FM, no penalty", "none"),
                           ("grid_VAE_penalty", r"Grid VAE + penalty", "penalty")):
        r = P1[key]
        rows.append(f"{lab} & {mech} & " + " & ".join(f"{m(r, k, 1e3 if k == 'MMD' else 1):.{d}f}" for k, d in K)
                    + f" & {m(r, 'arb_all'):.1f}" + r" \\")
    f = FLOOR["NIFTY"]
    rows.append(r"\midrule")
    rows.append(r"Perfect resampler (noise floor) & -- & " + " & ".join(
        f"{f[k][0] * (1e3 if k == 'MMD' else 1):.{d}f}" for k, d in K) + r" & 93.4$^\dagger$ \\")
    table("tab_nifty.tex",
          r"Unconditional generation against the complete NIFTY training surfaces (5 seeds $\times$ 5{,}000; ours: mean "
          r"$\pm$ s.d.\ over 3 trainings). Distances in vol points (MMD $\times10^3$). `Valid': discrete static battery. "
          r"$^\ast$NJZB passes the grid battery but its family admits calendar arbitrage (Proposition 4). "
          r"$^\dagger$share of the training surfaces.",
          "tab:nifty", r"@{}X c rrrrrrrr r@{}",
          [r"\hdr \textbf{Method} & \textbf{Validity} & $\mathcal W_1$ & SWD & MMD & Q01 & level & term & skew & curv. & Valid (\%) \\"],
          rows)


# ------------------------------------------------------------------ ablation
def ablation():
    rows = []
    for lab, s_key, n_key in (("$M=1$, $z=6$", "SPY_ExactLFM_ESSVI_z6_fm512", "ExactLFM_ESSVI_z6_complete_fm512"),
                              ("$M=2$, $z=6$", "SPY_ExactLFM_ESSVIx2_z6_fm512", "ExactLFM_ESSVIx2_z6_complete_fm512"),
                              ("$M=3$, $z=4$", "SPY_ExactLFM_ESSVIx3_z4_fm512", "ExactLFM_ESSVIx3_z4_complete_fm512"),
                              (r"\textbf{$M=3$, $z=6$}", "SPY_ExactLFM_ESSVIx3_z6_fm512", "ExactLFM_ESSVIx3_z6_complete_fm512"),
                              ("$M=3$, $z=8$", "SPY_ExactLFM_ESSVIx3_z8_fm512", "ExactLFM_ESSVIx3_z8_complete_fm512")):
        s, n = SPY[s_key], NIF[n_key]
        rows.append(f"{lab} & {s['recon_rmse_volpts']:.2f} & {m(s, 'SWD'):.3f} & {m(s, 'W1_term'):.2f} & {m(s, 'W1_curvature'):.2f} & "
                    f"{n['recon_rmse_volpts']:.2f} & {m(n, 'SWD'):.3f} & {m(n, 'W1_curvature'):.3f}" + r" \\")
    s3, n3 = SPY["SPY_ExactLFM_ESSVIx3_z6_fm512_3trainings"], NIF["ExactLFM_ESSVIx3_z6_complete_fm512_3trainings"]
    rows.append(r"\midrule")
    rows.append(r"s.d.\ over 3 trainings ($M=3$, $z=6$) & -- & " + f"{s3['SWD']['sd_over_trainings']:.3f} & "
                f"{s3['W1_term']['sd_over_trainings']:.2f} & {s3['W1_curvature']['sd_over_trainings']:.2f} & -- & "
                f"{n3['SWD']['sd_over_trainings']:.3f} & {n3['W1_curvature']['sd_over_trainings']:.3f}" + r" \\")
    table("tab_ablation.tex",
          r"Ablation of the mixture size $M$ and the latent size $z$ (one training each; $z=6$ fixed in advance as the "
          r"main configuration). `recon': reconstruction RMSE through the exact decoder (vol pts).",
          "tab:ablation", r"@{}X rrrr rrr@{}",
          [r"\hdr & \multicolumn{4}{c}{\textbf{SPY}} & \multicolumn{3}{c}{\textbf{NIFTY}} \\",
           r"\hdr \textbf{Configuration} & recon & SWD & term & curv. & recon & SWD & curv. \\"],
          rows, star=False, width=r"\columnwidth")


# ------------------------------------------------------------------ risk
BOOKS = {"short_1M_straddle": "Short 1M straddle", "risk_reversal_1W": "1W risk reversal",
         "calendar_3M_1M": "3M/1M calendar", "tail_put_seller": "Tail-put seller"}
METH = [("exact_LFM", r"Exact LFM, latent state (ours)"), ("essvi_theta_CFM", r"eSSVI$\times$2 $\theta$ state (ours)"),
        ("exact_pooled", r"pool of the two (ours, post hoc)"), ("theta_CFM", r"MRS-J $\theta$-CFM (Phase 1)"),
        ("grid_CFM_keep", r"grid-CFM, keep invalid"), ("grid_CFM_discard", r"grid-CFM, discard invalid"), ("FHS", "FHS")]


def risk():
    R = J("risk_v2/risk_results.json")
    v = R["valid_rate"]
    rows = []
    for b, bl in BOOKS.items():
        for i, (k, lab) in enumerate(METH):
            a, q = R["books"][b]["0.99"]["methods"][k], R["books"][b]["0.975"]["methods"][k]
            dm = R["books"][b]["0.975"]["dm_fz0_vs_exact_pooled"].get(k)
            dms = "--" if dm is None else f"{dm[0]:+.2f} ({dm[1]:.2f})"
            rows.append((bl if i == 0 else "") + f" & {lab} & {100*a['exceed_rate']:.2f} & {a['kupiec_LR_p'][1]:.3f} & "
                        f"{a['christoffersen_LR_p'][1]:.2f} & {a['fz0']:.2f} & {100*q['exceed_rate']:.2f} & "
                        f"{q['kupiec_LR_p'][1]:.3f} & {q['fz0']:.2f} & {dms}" + r" \\")
        rows.append(r"\midrule")
    rows = rows[:-1]
    table("tab_risk.tex",
          r"One-day VaR / ES backtest of four NIFTY option books, " + str(R["n_test_days"]) + r" out-of-sample days, "
          r"1{,}000 scenarios per day. Valid scenarios: exact generators 100\%, MRS-J 100\%, grid-CFM 85.0\%. "
          r"Kupiec and Christoffersen columns are $p$-values; FZ0 is the joint VaR/ES loss \cite{pzc19} (lower is "
          r"better); DM is the Diebold--Mariano statistic ($p$) of FZ0 at 97.5\% against the pool (negative: the "
          r"method has lower loss). The 90\% model confidence set \cite{hln11} contains every method on every book.",
          "tab:risk", r"@{}l X rrrr rrr r@{}",
          [r"\hdr & & \multicolumn{4}{c}{\textbf{99\%}} & \multicolumn{3}{c}{\textbf{97.5\%}} & \\",
           r"\hdr \textbf{Book} & \textbf{Generator} & Exc.\ (\%) & Kupiec & Chr. & FZ0 & Exc.\ (\%) & Kupiec & FZ0 & DM vs pool \\"],
          rows)

    S = J("risk_v2/risk_sigma.json")
    rows = []
    for s_ in S["latent"]["scores"]:
        lt, th = S["latent"]["scores"][s_], S["theta"]["scores"][s_]
        ml = r"$^\ast$" if float(s_) == float(S["latent"]["best"]) else ""
        mt = r"$^\ast$" if float(s_) == float(S["theta"]["best"]) else ""
        rows.append(f"{float(s_):.2f} & {lt['crps_surface_volpts']:.3f}{ml} & {100*lt['return_98_band_coverage']:.1f} & "
                    f"{th['crps_surface_volpts']:.3f}{mt} & {100*th['return_98_band_coverage']:.1f}" + r" \\")
    table("tab_noise.tex",
          r"Condition-noise selection for the exact risk generators on the validation window (last 20\% of training): "
          r"CRPS of the decoded next-day surface (vol pts) and coverage of the 1--99\% return band (target 98\%). "
          r"$^\ast$selected by surface + return CRPS.",
          "tab:noise", r"@{}X rr rr@{}",
          [r"\hdr & \multicolumn{2}{c}{\textbf{latent state}} & \multicolumn{2}{c}{\textbf{$\theta$ state}} \\",
           r"\hdr \textbf{Noise s.d.} & CRPS & Cover.\ (\%) & CRPS & Cover.\ (\%) \\"],
          rows, star=False, width=r"\columnwidth")

    z = np.load(RES / "risk_v2/risk_all_v2.npz", allow_pickle=True)
    meths = list(z["methods"])
    cal = np.load(RES / "calibration/calib_NIFTY_ESSVIx2_g3e-05.npz", allow_pickle=True)
    d = pd.to_datetime(cal["dates"][z["days"]])
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 4.6), sharex=True)
    for a, b in zip(axes, ("short_1M_straddle", "calendar_3M_1M")):
        ib = list(BOOKS).index(b)
        a.bar(d, z["REAL"][:, ib], width=1.0, color="#c3c2b7", label="realised P&L")
        for k, col, lab in (("exact_LFM", BLUE, "Exact LFM (latent)"), ("essvi_theta_CFM", PURPLE, r"eSSVI $\theta$ state"),
                            ("theta_CFM", ORANGE, r"MRS-J $\theta$-CFM"), ("grid_CFM_keep", AQUA, "grid-CFM")):
            a.plot(d, -z["VE"][:, ib, meths.index(k), 0], color=col, lw=1.0, label=r"$-$VaR$_{99}$, " + lab)
        a.set_ylabel("index points")
        a.set_title(BOOKS[b] + ": realised one-day P&L and 99% VaR, test period", loc="left", fontsize=9)
    axes[0].legend(ncol=5, fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_risk.png")


# ------------------------------------------------------------------ SPY shapes figure
def spy_shapes():
    cal = np.load(RES / "spy/calib_SPY_ESSVIx3_g3e-05.npz")
    real, mg = cal["iv_mkt"].astype(float), cal["x_grid"].astype(float)
    gens = {"Exact LFM, eSSVI×3 (ours)": (RES / "spy/gen_SPY_ExactLFM_ESSVIx3_z6_fm512.npz", BLUE),
            "DDPM (Jin & Agarwal)": (RES / "spy/diffusion/samples_ddpm.npz", ORANGE),
            "Latent FM (Bajalica et al.)": (RES / "spy/bajalica_lfm/samples.npz", AQUA)}
    sr = protocol.shape_factors(real, mg)
    fig, ax = plt.subplots(1, 4, figsize=(10.5, 2.6))
    for a, key, lab in zip(ax, ("level", "term", "skew", "curvature"), ("ATM level", "term structure", "skew", "curvature")):
        vals = [sr[key] * 100]
        for name, (fn, col) in gens.items():
            g = np.load(fn)["iv"].astype(float)
            vals.append(protocol.shape_factors(g, mg)[key] * 100)
        lo, hi = np.percentile(np.concatenate(vals), [0.5, 99.5])
        bins = np.linspace(lo, hi, 45)
        a.hist(vals[0], bins=bins, density=True, color="#c3c2b7", label="SPY cube (real)")
        for (name, (fn, col)), v in zip(gens.items(), vals[1:]):
            a.hist(v, bins=bins, density=True, histtype="step", lw=1.4, color=col, label=name)
        a.set_title(lab + " (vol pts)", loc="left", fontsize=9)
        a.set_yticks([])
    ax[0].legend(fontsize=6.6, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_spy_shapes.png")


if __name__ == "__main__":
    for f in (decoders, spy, spyref, nifty, ablation, risk, spy_shapes):
        f()
        print("written:", f.__name__)
