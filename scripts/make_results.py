"""Turn Kaggle outputs into paper tables (LaTeX) and figures.

Inputs (Kaggle outputs, stored under results/):
  results/calibration/{calib_*.npz, calib_summary_*.json}
  results/generation/{gen_results.json, gen_*.npz}
  results/risk/risk_results.json
Outputs: paper/research_paper/tab_*.tex and paper/research_paper/figs/fig_*.png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper" / "research_paper"
FIG = PAPER / "figs"
RES = ROOT / "results"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "savefig.dpi": 320, "axes.axisbelow": True})
TEN = ["1W", "2W", "1M", "2M", "3M", "6M"]


def fmt(x, d=2):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


# ------------------------------------------------------------------ calibration
def calibration():
    rows, S = [], {}
    for m in ("MRSJ", "NJZB"):
        f = RES / "calibration" / f"calib_summary_{m}.json"
        if not f.exists():
            continue
        s = list(json.load(open(f)).values())[0]
        S[m] = s
        rows.append((m, s))
    if not rows:
        return
    lines = [r"\begin{table}[t]", r"\footnotesize",
             r"\caption{Panel calibration to 1{,}900 NIFTY surfaces (2019--2026): implied-volatility RMSE in vol points.}",
             r"\label{tab:calib}", r"\begin{tabularx}{\columnwidth}{@{}X rr@{}}", r"\toprule",
             r"\hdr \textbf{Quantity} & \textbf{NJZB} & \textbf{MRS-J} \\", r"\midrule"]
    g = lambda m, *ks: (lambda v: v)(S[m][ks[0]] if len(ks) == 1 else S[m][ks[0]][ks[1]])
    for lab, ks in [("Parameters", None), ("RMSE all days", ("rmse_all",)), ("RMSE train / test", None)]:
        if lab == "Parameters":
            lines.append(r"Parameters $D$ & 54 & 34 \\")
        elif lab == "RMSE train / test":
            lines.append("RMSE train / test & " + " & ".join(
                f"{fmt(S[m]['rmse_train'])} / {fmt(S[m]['rmse_test'])}" for m in ("NJZB", "MRSJ")) + r" \\")
        else:
            lines.append(f"{lab} & " + " & ".join(fmt(g(m, *ks)) for m in ("NJZB", "MRSJ")) + r" \\")
    for td, name in zip(["7", "14", "30", "60", "91", "182"], TEN):
        lines.append(rf"\quad tenor {name} & " + " & ".join(fmt(S[m]["rmse_by_tenor"][td]) for m in ("NJZB", "MRSJ")) + r" \\")
    for x in ("-0.40", "+0.00", "+0.18"):
        lines.append(rf"\quad node $x={x}$ & " + " & ".join(fmt(S[m]["rmse_by_x"][x]) for m in ("NJZB", "MRSJ")) + r" \\")
    lines.append("Day RMSE p50 / p90 / p99 & " + " & ".join(
        "/".join(fmt(v, 2) for v in S[m]["day_rmse_p50_p90_p99"]) for m in ("NJZB", "MRSJ")) + r" \\")
    lines.append("Mean $|u_t-u_{t-1}|$ (roughness) & " + " & ".join(fmt(S[m]["roughness"], 3) for m in ("NJZB", "MRSJ")) + r" \\")
    lines.append("Fitted surfaces passing all tests & " + " & ".join(
        f"{100*S[m]['fitted_grid_battery']['all']:.1f}\\%" for m in ("NJZB", "MRSJ")) + r" \\")
    lines.append("Continuum calendar violations & " + " & ".join(
        f"{100*S[m]['continuum_calendar_violation_rate']:.1f}\\%" for m in ("NJZB", "MRSJ")) + r" \\")
    lines.append("Wall-clock (T4 GPU, min) & " + " & ".join(fmt(S[m]["calib_seconds"] / 60, 0) for m in ("NJZB", "MRSJ")) + r" \\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    (PAPER / "tab_calib.tex").write_text("\n".join(lines))

    # figure: RMSE by tenor + MRS-J state-variable paths vs India VIX
    z = np.load(RES / "calibration" / "calib_MRSJ_g0.001.npz", allow_pickle=True)
    dates = pd.to_datetime(z["dates"])
    import sys
    sys.path.insert(0, str(ROOT))
    names = list(z["names"])
    U = z["U"]
    pl = U[:, [names.index("pi_logit1"), names.index("pi_logit2")]]
    pi = np.exp(np.c_[np.zeros(len(U)), pl])
    pi /= pi.sum(1, keepdims=True)
    feat = pd.read_parquet(ROOT / "data/processed/features_NIFTY.parquet").set_index("date").reindex(dates)
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 2.9), gridspec_kw=dict(width_ratios=[1, 1.8]))
    w = 0.38
    for n, (m, col) in enumerate((("NJZB", ORANGE), ("MRSJ", BLUE))):
        ax[0].bar(np.arange(6) + (n - 0.5) * w, [S[m]["rmse_by_tenor"][t] for t in ["7", "14", "30", "60", "91", "182"]],
                  width=w - 0.04, color=col, label={"NJZB": "NJZB (Ning et al.)", "MRSJ": "MRS-J (ours)"}[m])
    ax[0].set_xticks(range(6), TEN)
    ax[0].set_ylabel("IV RMSE (vol pts)")
    ax[0].set_title("(a) calibration error by tenor", loc="left", fontsize=9)
    ax[0].legend(loc="upper center", ncol=1, fontsize=7.5)
    a = ax[1]
    a.plot(dates, pi[:, 2], color=BLUE, lw=0.9, label="MRS-J stress-state probability $\\pi_3$")
    a.plot(dates, np.clip(feat["vix"].values / 0.6, 0, 1), color=ORANGE, lw=0.9, alpha=0.9,
           label="India VIX / 60%")
    a.set_ylim(0, 1.02)
    a.set_title("(b) the calibrated regime variable tracks market stress", loc="left", fontsize=9)
    a.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_calibration.png")
    print("calibration table + figure written")


# ------------------------------------------------------------------ generation
LABEL = {"ref_calibrated_NJZB": ("Calibrated NJZB (reference)", "M4"),
         "ref_calibrated_MRSJ": ("Calibrated MRS-J (reference)", "M4"),
         "theta_VAE_NJZB": ("NJZB + VAE \\cite{arbfree23}", "M4*"),
         "theta_CFM_NJZB": ("NJZB + CFM", "M4*"),
         "theta_VAE_MRSJ": ("MRS-J + VAE", "M4"),
         "theta_CFM_MRSJ": ("\\textbf{MRS-J + CFM (ours)}", "M4"),
         "grid_VAE_penalty": ("Grid VAE + penalty", "M1"),
         "grid_latentFM_Brooks": ("Latent FM \\cite{lfm26}", "M1"),
         "grid_CFM": ("Grid FM, no penalty", "--")}


def generation():
    f = RES / "generation" / "gen_results.json"
    if not f.exists():
        return
    R = json.load(open(f))
    cols = [("W1", 2), ("SWD", 2), ("MMD", 2), ("Q01", 2), ("Q99", 2), ("W1_level", 2), ("W1_skew", 2),
            ("W1_term", 2), ("arb_all", 1)]
    lines = [r"\begin{table*}[t]", r"\footnotesize",
             r"\caption{Unconditional generation against the NIFTY training surfaces (mean $\pm$ s.d.\ over 5 seeds of 5{,}000 samples). "
             r"Distances in vol points (MMD $\times10^3$, unitless); lower is better except the last two columns. "
             r"`Pass' is the share of samples passing all discrete static tests; `IV-cal.' the share passing the IV-monotonicity test of \cite{lfm26}; "
             r"M4* marks structural models whose family does not exclude calendar arbitrage (Proposition 2).}",
             r"\label{tab:gen}", r"\begin{tabularx}{\textwidth}{@{}X c rrrrrrrr rr@{}}", r"\toprule",
             r"\hdr \textbf{Method} & \textbf{Mech.} & $\mathcal W_1$ & SWD & MMD &  Q01 & Q99 & $\mathcal W_1$ level & $\mathcal W_1$ skew & $\mathcal W_1$ term & Pass (\%) & IV-cal.\ (\%) \\",
             r"\midrule"]
    for key, (lab, mech) in LABEL.items():
        if key not in R:
            continue
        r = R[key]
        cells = []
        for c, d in cols:
            m, s = r[c]
            if c == "MMD":
                m, s = m * 1e3, s * 1e3
            cells.append(f"{m:.{d}f}" + (f"$\\pm${s:.{d}f}" if s > 0 and c in ("W1", "arb_all") else ""))
        cells.append(f"{r['arb_calendar_iv_naive'][0]:.1f}")
        lines.append(f"{lab} & {mech} & " + " & ".join(cells) + r" \\")
        if key == "ref_calibrated_MRSJ":
            lines.append(r"\midrule")
        if key == "theta_CFM_MRSJ":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table*}"]
    (PAPER / "tab_gen.tex").write_text("\n".join(lines))

    # figure: shape-factor distributions, real vs generated
    def shape_factors(iv, x):                      # same definitions as niftyvol.metrics (no scipy.stats)
        atm, put, call = int(np.argmin(np.abs(x))), x < -0.1, x > 0.1
        level = iv[:, :, atm].mean(1)
        return dict(level=level, term=iv[:, -1, atm] - iv[:, 0, atm],
                    skew=iv[:, :, put].mean((1, 2)) - iv[:, :, call].mean((1, 2)),
                    curvature=0.5 * (iv[:, :, put].mean((1, 2)) + iv[:, :, call].mean((1, 2))) - level)
    z = np.load(RES / "calibration" / "calib_MRSJ_g0.001.npz", allow_pickle=True)
    dates, ivm, xg = z["dates"], z["iv_mkt"], z["x_grid"]
    real = ivm[(dates < np.datetime64("2024-07-01")) & np.all(np.isfinite(ivm), (1, 2))]
    gens = {"MRS-J + CFM (ours)": ("gen_theta_CFM_MRSJ.npz", BLUE),
            "NJZB + VAE (Ning et al.)": ("gen_theta_VAE_NJZB.npz", ORANGE),
            "Latent FM (Bajalica et al.)": ("gen_grid_LFM.npz", AQUA)}
    sf_r = shape_factors(real, xg)
    fig, ax = plt.subplots(1, 4, figsize=(10.5, 2.6))
    for a, key, lab in zip(ax, ("level", "skew", "term", "curvature"), ("level", "skew", "term structure", "curvature")):
        allv = [sf_r[key] * 100]
        for name, (fn, col) in gens.items():
            g = np.load(RES / "generation" / fn)["iv"]
            g = g[np.all(np.isfinite(g), (1, 2))]
            allv.append(shape_factors(g, xg)[key] * 100)
        lo, hi = np.percentile(np.concatenate(allv), [0.5, 99.5])
        bins = np.linspace(lo, hi, 45)
        a.hist(allv[0], bins=bins, density=True, color="#c3c2b7", label="market (train)")
        for (name, (fn, col)), v in zip(gens.items(), allv[1:]):
            a.hist(v, bins=bins, density=True, histtype="step", lw=1.4, color=col, label=name)
        a.set_title(lab + " (vol pts)", loc="left", fontsize=9)
        a.set_yticks([])
    ax[0].legend(fontsize=6.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig_shapes.png")
    print("generation table + figure written")


# ------------------------------------------------------------------ risk
METHOD_KEYS = ("theta_CFM", "theta_CFM_resid", "grid_CFM_keep", "grid_CFM_discard", "grid_CFM_repair", "FHS")


def risk():
    f = RES / "risk" / "risk_results.json"
    if not f.exists():
        return
    R = json.load(open(f))
    meth = [("theta_CFM", r"$\theta$-CFM (MRS-J)"), ("theta_CFM_resid", r"$\theta$-CFM + residual"),
            ("grid_CFM_keep", "grid-CFM, keep"), ("grid_CFM_discard", "grid-CFM, discard"),
            ("grid_CFM_repair", "grid-CFM, repair"), ("FHS", "FHS")]
    books = {"short_1M_straddle": "Short 1M straddle", "risk_reversal_1W": "1W risk reversal",
             "calendar_3M_1M": "3M/1M calendar", "tail_put_seller": "Tail-put seller"}
    sig = R["noise_selection"]
    cap = (r"\caption{One-day VaR backtest of four NIFTY option books on the test period ("
           + str(R["n_test_days"]) + r" days). Share of scenarios passing all static tests: $\theta$-CFM "
           + f"{100*R['valid_rate_theta']:.1f}" + r"\%, $\theta$-CFM + residual "
           + f"{100*R['valid_rate_theta_resid']:.1f}" + r"\%, grid-CFM " + f"{100*R['valid_rate_grid']:.1f}"
           + r"\%. Kupiec and Christoffersen columns are $p$-values; QL is the quantile (pinball) loss in "
           r"index points, lower is better.}")
    lines = [r"\begin{table*}[t]", r"\footnotesize", cap, r"\label{tab:risk}",
             r"\begin{tabularx}{\textwidth}{@{}l X rrrr rrr@{}}", r"\toprule",
             r"\hdr & & \multicolumn{4}{c}{\textbf{99\% VaR}} & \multicolumn{3}{c}{\textbf{97.5\% VaR}} \\",
             r"\hdr \textbf{Book} & \textbf{Generator} & Exc.\ (\%) & Kupiec & Christ. & QL & Exc.\ (\%) & Kupiec & QL \\",
             r"\midrule"]
    for b, bl in books.items():
        for i, (m, ml) in enumerate(meth):
            r, q = R["books"][b][m]["0.99"], R["books"][b][m]["0.975"]
            lines.append((bl if i == 0 else "") + f" & {ml} & {100*r['exceed_rate']:.2f} & {r['kupiec_LR_p'][1]:.3f} & "
                         f"{r['christoffersen_LR_p'][1]:.3f} & {r['quantile_loss']:.2f} & {100*q['exceed_rate']:.2f} & "
                         f"{q['kupiec_LR_p'][1]:.3f} & {q['quantile_loss']:.2f}" + r" \\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines += [r"\end{tabularx}", r"\end{table*}"]
    (PAPER / "tab_risk.tex").write_text("\n".join(lines))

    rows = [r"\begin{table}[t]", r"\footnotesize",
            r"\caption{Condition-noise selection on the validation window (last 20\% of the training period). "
            r"Coverage is the share of next-day returns inside the generated 1--99\% band (target 98\%); "
            r"$^\ast$ marks the selected scale.}",
            r"\label{tab:noise}", r"\begin{tabularx}{\columnwidth}{@{}X rr rr@{}}", r"\toprule",
            r"\hdr & \multicolumn{2}{c}{\textbf{$\theta$-CFM}} & \multicolumn{2}{c}{\textbf{grid-CFM}} \\",
            r"\hdr \textbf{Noise s.d.} & CRPS & Cover. & CRPS & Cover. \\", r"\midrule"]
    for s_ in sig["theta"]["scores"]:
        th, gr = sig["theta"]["scores"][s_], sig["grid"]["scores"][s_]
        mt = r"$^\ast$" if float(s_) == float(sig["theta"]["best"]) else ""
        mg = r"$^\ast$" if float(s_) == float(sig["grid"]["best"]) else ""
        rows.append(f"{float(s_):.2f} & {th['crps']:.3f}{mt} & {100*th['return_98_band_coverage']:.1f}" + r"\%"
                    + f" & {gr['crps']:.3f}{mg} & {100*gr['return_98_band_coverage']:.1f}" + r"\% \\")
    rows += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    (PAPER / "tab_noise.tex").write_text("\n".join(rows))

    z = np.load(RES / "risk" / "risk_all.npz", allow_pickle=True)
    cal = np.load(RES / "calibration" / "calib_MRSJ_g0.001.npz", allow_pickle=True)
    d = pd.to_datetime(cal["dates"][z["days"]])
    ib = list(books).index("short_1M_straddle")
    fig, a = plt.subplots(figsize=(10.5, 2.8))
    a.bar(d, z["REAL"][:, ib], width=1.0, color="#c3c2b7", label="realised P&L")
    for m, col, lab in (("theta_CFM", BLUE, r"$-$VaR$_{99}$, $\theta$-CFM"),
                        ("grid_CFM_keep", AQUA, r"$-$VaR$_{99}$, grid-CFM"), ("FHS", ORANGE, r"$-$VaR$_{99}$, FHS")):
        a.plot(d, -z["VE"][:, ib, METHOD_KEYS.index(m), 0], color=col, lw=1.1, label=lab)
    a.set_ylabel("index points")
    a.set_title("Short 1M ATM straddle: realised one-day P&L and 99% VaR, test period", loc="left", fontsize=9)
    a.legend(ncol=4, fontsize=7.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_risk.png")
    print("risk tables + figure written")



if __name__ == "__main__":
    calibration()
    generation()
    risk()
