"""Tables, figures and numeric macros of the base-paper comparison (Ning et al. 2023), from result files only.

Inputs
  results/calibration/calib_summary_{NJZB,MRSJ,DEJD,GMJD,CGMY}.json, calib_summary_NIFTY_ESSVI*.json
  results/spy/calib_summary_SPY_{NJZB,MRSJ,DEJD,GMJD,CGMY}.json,     calib_summary_SPY_ESSVI*.json
  results/basepaper/{nifty,spy}/basepaper_results.json (+ basepaper_samples.npz)
Outputs
  paper/research_paper/tab_bp_calib.tex, tab_bp_gen_nifty.tex, tab_bp_gen_spy.tex, tab_bp_best.tex, tab_bp_novelty.tex
  paper/research_paper/figs/fig_bp_w1_latent.png, fig_bp_calib_tenor.png, fig_bp_level.png
  paper/blackbook/bp_macros.tex   (\newcommand{\bp...}{value} for every number quoted in prose)
"""
import json
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAP = ROOT / "paper" / "research_paper"
FIG = PAP / "figs"
BB = ROOT / "paper" / "blackbook"
FAM_LABEL = {"NJZB": "CTMC", "DEJD": "DE-JD", "GMJD": "GM-JD", "CGMY": "CGMY/KoBoL", "IV": "IV"}
MARKETS = ("nifty", "spy")
MACROS = {}
BPDIR = Path(os.environ.get("BP_DIR", ROOT / "results" / "basepaper"))   # override for smoke tests


def macro(name, value, fmt="{:.2f}"):
    for d, w in zip("0123456789", ("Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine")):
        name = name.replace(d, w)
    name = "".join(ch for ch in name if ch.isalpha())
    MACROS[name] = fmt.format(value) if isinstance(value, (int, float, np.floating)) else str(value)
    return MACROS[name]


def load_json(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


# ------------------------------------------------------------------ calibration table
def calib_summary(market, fam):
    if fam.startswith("ESSVI"):
        f = ROOT / ("results/calibration" if market == "nifty" else "results/spy") / \
            f"calib_summary_{'NIFTY' if market == 'nifty' else 'SPY'}_{fam}_g3e-05.json"
        if fam == "ESSVI" and market == "nifty":
            f = ROOT / "results/calibration/calib_summary_NIFTY_ESSVI_g3e-05.json"
    else:
        f = ROOT / ("results/calibration" if market == "nifty" else "results/spy") / \
            f"calib_summary_{'SPY_' if market == 'spy' else ''}{fam}.json"
    d = load_json(f)
    if d is None:
        return None
    s = d if "rmse_all" in d else list(d.values())[0]
    bat = s.get("fitted_grid_battery") or {}
    if not bat and "fitted_compliance" in s:
        fc = s["fitted_compliance"]
        bat = {"all": fc.get("discrete_all", float("nan")) / 100}
    return dict(rmse=s["rmse_all"], test=s.get("rmse_test"), p50=s["day_rmse_p50_p90_p99"][0],
                valid=100 * bat.get("all", float("nan")),
                cal=100 * s["continuum_calendar_violation_rate"] if "continuum_calendar_violation_rate" in s else None,
                dim=s.get("dim"), by_tenor=s.get("rmse_by_tenor"))


CAL_ROWS = [("NJZB", "CTMC regime switching", "base"), ("DEJD", "Double-exponential JD (Kou)", "base"),
            ("GMJD", "Gaussian-mixture JD", "base"), ("CGMY", "CGMY / KoBoL", "base"),
            ("MRSJ", "MRS-J (ours)", "ours"), ("ESSVI", "global eSSVI", "ours"),
            ("ESSVIx2", "eSSVI$\\times$2 mixture (ours)", "ours"), ("ESSVIx3", "eSSVI$\\times$3 mixture (ours)", "ours")]
DIMS = {"nifty": {"NJZB": 54, "DEJD": 30, "GMJD": 42, "CGMY": 30, "MRSJ": 34, "ESSVI": 18, "ESSVIx2": 37, "ESSVIx3": 56},
        "spy": {"NJZB": 144, "DEJD": 80, "GMJD": 112, "CGMY": 80, "MRSJ": 74, "ESSVI": 48, "ESSVIx2": 97, "ESSVIx3": 146}}


def fmt(v, f="{:.2f}"):
    return "--" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f.format(v)


def tab_calib():
    rows = []
    for fam, label, grp in CAL_ROWS:
        cells = [label]
        for mk in MARKETS:
            s = calib_summary(mk, fam)
            cells += [str(DIMS[mk][fam]), fmt(s and s["rmse"]), fmt(s and s["p50"]),
                      fmt(s and s["cal"], "{:.1f}") if fam in ("NJZB", "DEJD", "GMJD", "CGMY", "MRSJ") else "0.0$^\\dagger$"]
            if s:
                macro(f"bpCal{mk.capitalize()}{fam.replace('x', 'X')}", s["rmse"])
                if s.get("cal") is not None:
                    macro(f"bpCalViol{mk.capitalize()}{fam}", s["cal"], "{:.1f}")
                if np.isfinite(s.get("valid", float("nan"))):
                    macro(f"bpCalValid{mk.capitalize()}{fam.replace('x', 'X')}", s["valid"], "{:.1f}")
        if grp == "ours" and fam == "MRSJ":
            rows.append("\\midrule")
        rows.append(" & ".join(cells) + " \\\\")
    body = "\n".join(rows)
    txt = rf"""\begin{{table*}}[t]
\footnotesize
\caption{{Calibration accuracy of every projection family of the base paper \cite{{arbfree23}} and of ours, fitted with the
same panel objective. RMSE in volatility points over all calibrated days; p50: median daily RMSE; cal.: share of days whose
fitted parameters admit calendar arbitrage under a continuum test (\%). $^\dagger$eSSVI families are calendar-free by
construction (Mingone's global parameterisation).}}
\label{{tab:bp_calib}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}X rrrr rrrr@{{}}}}
\toprule
\hdr & \multicolumn{{4}}{{c}}{{\textbf{{NIFTY}} (6 tenors $\times$ 9 nodes)}} & \multicolumn{{4}}{{c}}{{\textbf{{SPY}} (16 tenors $\times$ 32 nodes)}}\\
\hdr \textbf{{Family}} & dim & RMSE & p50 & cal. & dim & RMSE & p50 & cal.\\
\midrule
{body}
\bottomrule
\end{{tabularx}}
\end{{table*}}
"""
    (PAP / "tab_bp_calib.tex").write_text(txt, encoding="utf-8")


# ------------------------------------------------------------------ generator tables
def load_bp(mk):
    return load_json(BPDIR / mk / "basepaper_results.json")


def grid_rows(R, kind, fam, sampling="posterior"):
    """W1 averaged over beta for each latent (Ning Table 4 layout), plus the best setting."""
    out, best = {}, None
    for n, r in R.items():
        if n.startswith("_") or r.get("family") != fam or r.get("sampling") != sampling:
            continue
        target = "PCA+KDE" if kind == "PCA" else ("IV-VAE" if fam == "IV" else f"{FAM_LABEL[fam]}-{kind}")
        if r["model"] != target:
            continue
        z = r.get("latent")
        out.setdefault(z, []).append(r["W1_ning"][0])
        if best is None or r["W1_ning"][0] < R[best]["W1_ning"][0]:
            best = n
    return {z: float(np.mean(v)) for z, v in out.items()}, best


def ours_rows(R, conditional):
    rows = {}
    for n, r in R.items():
        if n.startswith("_") or r.get("group") != "ours":
            continue
        if bool(r.get("conditional", False)) != conditional:
            continue
        rows.setdefault(r["model"], []).append(n)
    return rows


def agg(R, names, key="W1_ning"):
    v = np.array([R[n][key][0] for n in names])
    return float(v.mean()), float(v.std()) if len(v) > 1 else None


def tab_gen(mk):
    R = load_bp(mk)
    if R is None:
        return None
    M = mk.capitalize()
    lat = [3, 5, 10, 15]
    lines = []

    def line(label, by_z, best_name, valid=None, cal=None):
        cells = [label] + [fmt(by_z.get(z)) for z in lat]
        cells += [fmt(R[best_name]["W1_ning"][0]) if best_name else "--",
                  fmt(valid if valid is not None else (R[best_name]["valid_all"][0] if best_name else None), "{:.1f}"),
                  fmt(cal if cal is not None else (R[best_name]["valid_calendar"][0] if best_name else None), "{:.1f}")]
        lines.append(" & ".join(cells) + " \\\\")

    by_z, b = grid_rows(R, "CVAE", "NJZB")
    if b:
        line("CTMC-CVAE (VIX)", by_z, b)
        macro(f"bp{M}CvaeBest", R[b]["W1_ning"][0])
    for fam in ("NJZB", "DEJD", "GMJD", "CGMY"):
        by_z, b = grid_rows(R, "VAE", fam)
        if b:
            line(f"{FAM_LABEL[fam]}-VAE", by_z, b)
            macro(f"bp{M}Vae{fam}Best", R[b]["W1_ning"][0])
    by_z, b = grid_rows(R, "VAE", "IV")
    if b:
        line("IV-VAE", by_z, b)
        macro(f"bp{M}IvvaeBest", R[b]["W1_ning"][0])
    by_z, b = grid_rows(R, "PCA", "NJZB", sampling="kde")
    if b:
        line("PCA+KDE (CTMC)", by_z, b)
        macro(f"bp{M}PcaBest", R[b]["W1_ning"][0])
    if "Empirical" in R:
        e = R["Empirical"]["W1_ning"][0]
        line("Empirical (training set)", {z: e for z in lat}, "Empirical")
        macro(f"bp{M}Empirical", e)
    lines.append("\\midrule")
    for cond in (False, True):
        for model, names in ours_rows(R, cond).items():
            m, s = agg(R, names)
            v = np.mean([R[n]["valid_all"][0] for n in names])
            c = np.mean([R[n]["valid_calendar"][0] for n in names])
            val = f"{m:.2f}" + (f"$\\pm${s:.2f}" if s is not None else "")
            label = model.replace("x3", "$\\times$3").replace("x2", "$\\times$2")
            lines.append(" & ".join([f"\\textbf{{{label} (ours)}}" if "x3" in model else f"{label} (ours)",
                                     "--", "--", "--", "--", val, f"{v:.1f}", f"{c:.1f}"]) + " \\\\")
            key = model.replace(" ", "").replace("+", "").replace("-", "").replace("eSSVI", "")
            macro(f"bp{M}Ours{key}", m)
            if s is not None:
                macro(f"bp{M}Ours{key}Sd", s)
    # extra numbers quoted in the prose: conditional head-to-head, bootstrap intervals, beta-averaged ranges
    cv_avg = list(grid_rows(R, "CVAE", "NJZB")[0].values())
    if cv_avg:
        macro(f"bp{M}CvaeAvgMin", min(cv_avg)), macro(f"bp{M}CvaeAvgMax", max(cv_avg))
    unc = [v for fam in ("NJZB", "DEJD", "GMJD", "CGMY", "IV") for v in grid_rows(R, "VAE", fam)[0].values()]
    unc += list(grid_rows(R, "PCA", "NJZB", "kde")[0].values())
    if unc:
        macro(f"bp{M}UncAvgMin", min(unc)), macro(f"bp{M}UncAvgMax", max(unc))
    bc = grid_rows(R, "CVAE", "NJZB")[1]
    hv = [n for n in R if n.startswith("OursVIX_") and R[n].get("seed", 0) == 0 and "x3" in R[n]["family"]]
    hu = [n for n in R if n.startswith("Ours_") and R[n].get("seed", 0) == 0 and "x3" in R[n]["family"]]
    if bc and hv:
        for key, metric, f_ in (("Swd", "SWD", "{:.2f}"), ("Mmd", "MMD", "{:.0f}"), ("Pool", "W1_pooled", "{:.2f}")):
            macro(f"bp{M}OursVIX{key}", R[hv[0]][metric][0], f_)
            macro(f"bp{M}Cvae{key}", R[bc][metric][0], f_)
        ci = R.get("_bootstrap", {}).get(f"{hv[0]}__vs__{bc}")
        if ci:
            macro(f"bp{M}CiCvaeLo", ci["lo"], "{:+.2f}"), macro(f"bp{M}CiCvaeHi", ci["hi"], "{:+.2f}")
            macro(f"bp{M}CiCvaeMean", ci["mean"], "{:+.2f}")
        bset = R[bc]
        macro(f"bp{M}CvaeBestSetting", f"$\\beta={bset['beta']:g}$, $z={bset['latent']}$")
    best_unc = min((R[n]["W1_ning"][0], n) for n in R.get("_base_best", {}).values()
                   if n != "Empirical" and not R[n]["model"].endswith("CVAE")) if R.get("_base_best") else None
    if best_unc and hu:
        n = best_unc[1]
        macro(f"bp{M}BestUnc", best_unc[0]), macro(f"bp{M}BestUncModel", R[n]["model"])
        macro(f"bp{M}BestUncSetting", f"$\\beta={R[n]['beta']:g}$" if "beta" in R[n] else f"$k={R[n].get('latent')}$")
        ci = R.get("_bootstrap", {}).get(f"{hu[0]}__vs__{n}")
        if ci:
            macro(f"bp{M}CiUncLo", ci["lo"], "{:+.2f}"), macro(f"bp{M}CiUncHi", ci["hi"], "{:+.2f}")
    rt = R["_real_test"]
    macro(f"bp{M}RealValid", rt["valid_all"], "{:.1f}")
    # static validity of generated sets quoted in the prose (best CVAE, best IV-VAE, empirical training set)
    for key, nm in (("Cvae", bc), ("Ivvae", R.get("_base_best", {}).get("IV-VAE")), ("Emp", "Empirical")):
        if nm in R:
            macro(f"bp{M}{key}Valid", R[nm]["valid_all"][0], "{:.1f}")
            macro(f"bp{M}{key}CalViol", 100 - R[nm]["valid_calendar"][0], "{:.1f}")
    macro(f"bp{M}Ntest", R["_meta"]["n_test"], "{:d}")
    macro(f"bp{M}Ntrain", R["_meta"]["n_train"], "{:d}")
    title = "NIFTY (train $<$ 1 July 2024, test after)" if mk == "nifty" else "SPY (train 2020--2021, test 2022--2023)"
    txt = rf"""\begin{{table*}}[t]
\footnotesize
\caption{{The base paper's protocol on {title}: 1-Wasserstein distance between generated and held-out test surfaces
(multivariate, on the grid; volatility points $=$ the $\times10^{{-2}}$ scale of \cite{{arbfree23}}). Base-paper rows: average over
$\beta\in\{{0.01,0.1,1,10\}}$ for each latent dimension (their Table~4 layout) and the best of the 16 settings, posterior latent
sampling. Ours: no grid search (configuration fixed in advance); mean $\pm$ s.d.\ over three trainings where available. 5
generated sets of {rt['n']} surfaces each. Valid: share passing the static battery (\%); cal.: share passing its calendar test.
Real test surfaces: {rt['valid_all']:.1f}\% valid.}}
\label{{tab:bp_gen_{mk}}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}X rrrr rrr@{{}}}}
\toprule
\hdr & \multicolumn{{4}}{{c}}{{\textbf{{latent dimension (avg.\ over $\beta$)}}}} & & & \\
\hdr \textbf{{Model}} & 3 & 5 & 10 & 15 & \textbf{{best}} & valid & cal. \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabularx}}
\end{{table*}}
"""
    (PAP / f"tab_bp_gen_{mk}.tex").write_text(txt, encoding="utf-8")
    return R


def tab_best(Rs):
    """Best setting of each base-paper model vs ours, both markets, more metrics + bootstrap CI vs ours."""
    lines = []
    for mk in MARKETS:
        R = Rs.get(mk)
        if R is None:
            continue
        lines.append(f"\\multicolumn{{7}}{{@{{}}l}}{{\\textbf{{{mk.upper()}}}}} \\\\")
        best = R.get("_base_best", {})
        boot = R.get("_bootstrap", {})
        head = [n for n in R if n.startswith("OursVIX_") and R[n].get("seed", 0) == 0 and "x3" in R[n]["family"]]
        head_u = [n for n in R if n.startswith("Ours_") and R[n].get("seed", 0) == 0 and "x3" in R[n]["family"]]
        for model, n in sorted(best.items(), key=lambda kv: R[kv[1]]["W1_ning"][0]):
            r = R[n]
            ci = boot.get(f"{head[0]}__vs__{n}") if head else None
            ciu = boot.get(f"{head_u[0]}__vs__{n}") if head_u else None
            cis = lambda c: f"[{c['lo']:+.2f}, {c['hi']:+.2f}]" if c else "--"
            lines.append(" & ".join([model, f"{r['W1_ning'][0]:.2f}", f"{r['SWD'][0]:.2f}", f"{r['MMD'][0]:.1f}",
                                     f"{r['valid_all'][0]:.1f}", cis(ciu), cis(ci)]) + " \\\\")
        for n in head_u + head:
            r = R[n]
            lines.append(" & ".join([f"\\textbf{{{r['model'].replace('x3', '$\\times$3')} (ours)}}", f"{r['W1_ning'][0]:.2f}",
                                     f"{r['SWD'][0]:.2f}", f"{r['MMD'][0]:.1f}", f"{r['valid_all'][0]:.1f}", "--", "--"]) + " \\\\")
        lines.append("\\midrule")
    if lines and lines[-1] == "\\midrule":
        lines.pop()
    txt = rf"""\begin{{table*}}[t]
\footnotesize
\caption{{Best setting of every base-paper model against Exact LFM (training seed 0) on the base paper's protocol. W1: multivariate
1-Wasserstein to the held-out test set; SWD and MMD ($\times10^3$) against the same test set; Valid: static battery (\%). The last two
columns are 95\% bootstrap intervals (200 resamples of test and generated sets) of W1(ours) $-$ W1(model): an interval entirely below
zero means ours is significantly closer to the test distribution.}}
\label{{tab:bp_best}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}X rrrr cc@{{}}}}
\toprule
\hdr \textbf{{Model (best setting)}} & W1 & SWD & MMD & Valid & $\Delta$ vs Exact LFM & $\Delta$ vs Exact LFM + VIX \\
\midrule
{chr(10).join(lines)}
\bottomrule
\end{{tabularx}}
\end{{table*}}
"""
    (PAP / "tab_bp_best.tex").write_text(txt, encoding="utf-8")


def tab_novelty():
    Y, N, P = "\\checkmark", "--", "partial"
    rows = [("Generates arbitrage-free surfaces by construction", Y, Y, Y + "$^a$", N, Y),
            ("True martingale across maturities (no calendar arbitrage)", Y, N + "$^b$", Y, N, Y),
            ("Decoder more expressive than one stochastic model", N, N, N, Y, Y),
            ("Density model", "$\\beta$-VAE", "$\\beta$-VAE", "$\\beta$-VAE", "$\\beta$-VAE", "flow matching"),
            ("Conditional generation (VIX)", N, Y, N, N, Y),
            ("GPU panel calibration of the whole history", N, N, N, "--", Y),
            ("Validity tested with a price-space battery", N, N, N, N, Y),
            ("Evaluated on NIFTY and SPY with noise floors", N, N, N, N, Y)]
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    txt = rf"""\begin{{table*}}[t]
\footnotesize
\caption{{Capabilities of the base paper's models and of Exact LFM. $^a$our compensated implementation; $^b$per-maturity
normalisation admits calendar arbitrage (Proposition on the CTMC model).}}
\label{{tab:bp_novelty}}
\begin{{tabularx}}{{\textwidth}}{{@{{}}X ccccc@{{}}}}
\toprule
\hdr \textbf{{Capability}} & \textbf{{CTMC-VAE}} & \textbf{{CTMC-CVAE}} & \textbf{{L\'evy-VAEs}} & \textbf{{IV-VAE}} & \textbf{{Exact LFM}} \\
\midrule
{body}
\bottomrule
\end{{tabularx}}
\end{{table*}}
"""
    (PAP / "tab_bp_novelty.tex").write_text(txt, encoding="utf-8")


# ------------------------------------------------------------------ figures
def fig_w1_latent(Rs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    colors = {"CTMC-CVAE": "#7b3294", "CTMC-VAE": "#d95926", "DE-JD-VAE": "#e6a23c", "GM-JD-VAE": "#b8860b",
              "CGMY/KoBoL-VAE": "#8c564b", "IV-VAE": "#7f7f7f", "PCA+KDE": "#17becf"}
    for ax, mk in zip(axes, MARKETS):
        R = Rs.get(mk)
        if R is None:
            ax.set_visible(False)
            continue
        lat = [3, 5, 10, 15]
        series = {"CTMC-CVAE": grid_rows(R, "CVAE", "NJZB")[0], "CTMC-VAE": grid_rows(R, "VAE", "NJZB")[0],
                  "DE-JD-VAE": grid_rows(R, "VAE", "DEJD")[0], "GM-JD-VAE": grid_rows(R, "VAE", "GMJD")[0],
                  "CGMY/KoBoL-VAE": grid_rows(R, "VAE", "CGMY")[0], "IV-VAE": grid_rows(R, "VAE", "IV")[0],
                  "PCA+KDE": grid_rows(R, "PCA", "NJZB", "kde")[0]}
        for lab, s in series.items():
            if s:
                ax.plot(lat, [s.get(z, np.nan) for z in lat], "o-", color=colors[lab], label=lab, lw=1.6, ms=4)
        if "Empirical" in R:
            ax.axhline(R["Empirical"]["W1_ning"][0], color="k", ls=":", lw=1.2, label="Empirical")
        for cond, ls, lab in ((False, "--", "Exact LFM (ours)"), (True, "-", "Exact LFM + VIX (ours)")):
            for model, names in ours_rows(R, cond).items():
                if "x3" in model:
                    ax.axhline(agg(R, names)[0], color="#1f5fbf", ls=ls, lw=2.0, label=lab)
        ax.set_xticks(lat)
        ax.set_xlabel("latent dimension")
        ax.set_ylabel("W1 to held-out test set (vol pts)")
        ax.set_title(f"({'ab'[MARKETS.index(mk)]}) {mk.upper()}")
        ax.grid(alpha=0.3)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(FIG / "fig_bp_w1_latent.png", dpi=170)
    plt.close(fig)


def fig_calib_tenor():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    sty = {"NJZB": ("#d95926", "CTMC (base)"), "DEJD": ("#e6a23c", "DE-JD (base)"), "GMJD": ("#b8860b", "GM-JD (base)"),
           "CGMY": ("#8c564b", "CGMY (base)"), "MRSJ": ("#2ca02c", "MRS-J (ours)"), "ESSVIx3": ("#1f5fbf", "eSSVI$\\times$3 (ours)")}
    for ax, mk in zip(axes, MARKETS):
        for fam, (c, lab) in sty.items():
            s = calib_summary(mk, fam)
            if s and s.get("by_tenor"):
                t = sorted(s["by_tenor"], key=float)
                ax.plot([float(x) for x in t], [s["by_tenor"][x] for x in t], "o-", color=c, label=lab, ms=3, lw=1.5)
        ax.set_xscale("log")
        ax.set_xlabel("tenor (days)")
        ax.set_ylabel("calibration RMSE (vol pts)")
        ax.set_title(f"({'ab'[MARKETS.index(mk)]}) {mk.upper()}")
        ax.grid(alpha=0.3, which="both")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIG / "fig_bp_calib_tenor.png", dpi=170)
    plt.close(fig)


def fig_level(Rs):
    """Distribution of the ATM level of the test surfaces and of four generators, per market."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for ax, mk in zip(axes, MARKETS):
        f = BPDIR / mk / "basepaper_samples.npz"
        R = Rs.get(mk)
        if not f.exists() or R is None:
            ax.set_visible(False)
            continue
        S = np.load(f)
        atm_k = 5 if mk == "nifty" else int(np.argmin(np.abs(np.linspace(0.8, 1.2, 32) - 1.0)))
        lev = lambda a: 100 * a[:, :, atm_k].mean(1)
        bins = np.linspace(np.percentile(lev(S["real_test"]), 0) - 5, np.percentile(lev(S["real_test"]), 100) + 15, 40)
        ax.hist(lev(S["real_test"]), bins=bins, density=True, color="k", alpha=0.25, label="held-out test")
        best = R.get("_base_best", {})
        picks = [("CTMC-CVAE", best.get("CTMC-CVAE"), "#7b3294"), ("CTMC-VAE", best.get("CTMC-VAE"), "#d95926"),
                 ("Empirical", "Empirical", "0.4")]
        ours = [n for n in R if n.startswith("OursVIX_") and R[n].get("seed", 0) == 0 and "x3" in R[n]["family"]]
        if ours:
            picks.append(("Exact LFM + VIX (ours)", ours[0], "#1f5fbf"))
        for lab, n, c in picks:
            if n and n in S.files:
                g = S[n]
                g = g[np.all(np.isfinite(g), (1, 2))]
                ax.hist(lev(g), bins=bins, density=True, histtype="step", lw=1.8, color=c, label=lab)
        ax.set_xlabel("ATM implied volatility, mean over tenors (%)")
        ax.set_title(f"({'ab'[MARKETS.index(mk)]}) {mk.upper()}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_bp_level.png", dpi=170)
    plt.close(fig)


def markdown(Rs):
    """Markdown versions of the tables, spliced into README.md and REPORT.md between BP markers."""
    out = ["| Family | NIFTY dim | NIFTY RMSE | NIFTY p50 | SPY dim | SPY RMSE | SPY p50 | Calendar-free |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    for fam, label, grp in CAL_ROWS:
        a, b = calib_summary("nifty", fam), calib_summary("spy", fam)
        cf = "no (normalisation)" if fam == "NJZB" else "yes"
        out.append(f"| {label.replace('$\\times$', '×')} | {DIMS['nifty'][fam]} | {fmt(a and a['rmse'])} | {fmt(a and a['p50'])} | "
                   f"{DIMS['spy'][fam]} | {fmt(b and b['rmse'])} | {fmt(b and b['p50'])} | {cf} |")
    md = ["**Calibration of every projection family (vol points, all calibrated days).**", "", *out, ""]
    for mk in MARKETS:
        R = Rs.get(mk)
        if R is None:
            continue
        md += [f"**{mk.upper()}: base paper's held-out protocol** (multivariate W1 to the test set, vol points; "
               f"{R['_meta']['n_train']} train / {R['_meta']['n_test']} test surfaces; real test valid "
               f"{R['_real_test']['valid_all']:.1f}%).", "",
               "| Model | z=3 | z=5 | z=10 | z=15 | Best | SWD (best) | Valid % | Calendar % |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        specs = [("CTMC-CVAE (VIX)", "CVAE", "NJZB", "posterior"), ("CTMC-VAE", "VAE", "NJZB", "posterior"),
                 ("DE-JD-VAE", "VAE", "DEJD", "posterior"), ("GM-JD-VAE", "VAE", "GMJD", "posterior"),
                 ("CGMY/KoBoL-VAE", "VAE", "CGMY", "posterior"), ("IV-VAE", "VAE", "IV", "posterior"),
                 ("PCA+KDE (CTMC)", "PCA", "NJZB", "kde")]
        for lab, kind, fam, smp in specs:
            by_z, b = grid_rows(R, kind, fam, smp)
            if b:
                r = R[b]
                md.append(f"| {lab} | " + " | ".join(fmt(by_z.get(z)) for z in (3, 5, 10, 15)) +
                          f" | {r['W1_ning'][0]:.2f} | {r['SWD'][0]:.2f} | {r['valid_all'][0]:.1f} | {r['valid_calendar'][0]:.1f} |")
        if "Empirical" in R:
            r = R["Empirical"]
            md.append(f"| Empirical (training set) | | | | | {r['W1_ning'][0]:.2f} | {r['SWD'][0]:.2f} | "
                      f"{r['valid_all'][0]:.1f} | {r['valid_calendar'][0]:.1f} |")
        for cond in (False, True):
            for model, names in ours_rows(R, cond).items():
                m, s = agg(R, names)
                sw = np.mean([R[n]["SWD"][0] for n in names])
                v = np.mean([R[n]["valid_all"][0] for n in names])
                c = np.mean([R[n]["valid_calendar"][0] for n in names])
                md.append(f"| **{model} (ours)** | | | | | {m:.2f}" + (f" ± {s:.2f}" if s is not None else "") +
                          f" | {sw:.2f} | {v:.1f} | {c:.1f} |")
        boot = R.get("_bootstrap", {})
        if boot:
            md += ["", "Bootstrap 95% intervals of W1(ours) − W1(base model), best setting of each base model:", ""]
            for k, v in boot.items():
                a_, b_ = k.split("__vs__")
                md.append(f"- {R[a_]['model']} vs {R[b_]['model']} ({b_}): {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}]")
        md.append("")
    # findings text (numbers from the same JSON), spliced between BP-FINDINGS markers
    F = ["### Findings", ""]
    for mk in MARKETS:
        R = Rs.get(mk)
        if R is None:
            F.append(f"- **{mk.upper()}**: run pending.")
            continue
        g = lambda k: MACROS.get(f"bp{mk.capitalize()}{k}", "?")
        F.append(f"- **{mk.upper()} – conditional (the base paper's best model class).** Exact LFM + VIX: "
                 f"**{g('OursExactLFMxThreeVIX')}**" + (f" ± {g('OursExactLFMxThreeVIXSd')}" if g('OursExactLFMxThreeVIXSd') != '?' else "") +
                 f" (one configuration fixed in advance). CTMC-CVAE: {g('CvaeAvgMin')}–{g('CvaeAvgMax')} averaged over β, "
                 f"{g('CvaeBest')} for the best of 16 settings ({g('CvaeBestSetting').replace('$', '').replace(chr(92) + 'beta', 'β')}, "
                 f"chosen on the test set). W1 gap to that best: {g('CiCvaeMean')} [{g('CiCvaeLo')}, {g('CiCvaeHi')}]; "
                 f"SWD {g('OursVIXSwd')} vs {g('CvaeSwd')}, MMD×10³ {g('OursVIXMmd')} vs {g('CvaeMmd')}.")
        F.append(f"- **{mk.upper()} – unconditional.** Empirical training set {g('Empirical')}; β-averaged base-paper models "
                 f"{g('UncAvgMin')}–{g('UncAvgMax')}; Exact LFM {g('OursExactLFMxThree')}" +
                 (f" ± {g('OursExactLFMxThreeSd')}" if g('OursExactLFMxThreeSd') != '?' else "") +
                 f". Best single base setting {g('BestUnc')} ({g('BestUncModel')}, {g('BestUncSetting').replace('$', '').replace(chr(92) + 'beta', 'β')}, "
                 f"selected on the test set); interval of Exact LFM minus it: [{g('CiUncLo')}, {g('CiUncHi')}].")
    F += ["- **Calibration.** eSSVI×3: " + MACROS.get("bpCalNiftyESSVIXThree", "?") + " (NIFTY), " +
          MACROS.get("bpCalSpyESSVIXThree", "?") + " (SPY) vol pts; base-paper families NIFTY CTMC " +
          MACROS.get("bpCalNiftyNJZB", "?") + ", DE-JD " + MACROS.get("bpCalNiftyDEJD", "?") + ", GM-JD " +
          MACROS.get("bpCalNiftyGMJD", "?") + ", CGMY " + MACROS.get("bpCalNiftyCGMY", "?") + "; SPY CTMC " +
          MACROS.get("bpCalSpyNJZB", "?") + ", DE-JD " + MACROS.get("bpCalSpyDEJD", "?") + ", GM-JD " +
          MACROS.get("bpCalSpyGMJD", "?") + ", CGMY " + MACROS.get("bpCalSpyCGMY", "?") + ".",
          "- **Reading.** The held-out periods are different volatility regimes from the training periods, so no unconditional "
          "model, ours or theirs, beats the empirical training set meaningfully; the base paper's best single settings are heavily "
          "regularised VAEs selected on the test set. Conditioned on VIX, Exact LFM matches or beats the base paper's best model with no "
          "grid search, while being exactly arbitrage-free through a decoder that fits real surfaces more closely than any of the "
          "base paper's families. The CTMC normalisation also admits calendar arbitrage (continuum test on calibrated days), which "
          "the other families, MRS-J and eSSVI exclude by construction.", ""]
    for doc in (ROOT / "README.md", ROOT / "REPORT.md"):
        t = doc.read_text(encoding="utf-8")
        a, b = "<!-- BP-FINDINGS:BEGIN -->", "<!-- BP-FINDINGS:END -->"
        if a in t and b in t:
            t = t[:t.index(a) + len(a)] + "\n" + "\n".join(F) + "\n" + t[t.index(b):]
            doc.write_text(t, encoding="utf-8")
    block = "\n".join(md)
    (BPDIR / "bp_tables.md").parent.mkdir(parents=True, exist_ok=True)
    (BPDIR / "bp_tables.md").write_text(block, encoding="utf-8")
    for doc in (ROOT / "README.md", ROOT / "REPORT.md"):
        t = doc.read_text(encoding="utf-8")
        a, b = "<!-- BP-TABLES:BEGIN (generated by scripts/make_results_basepaper.py) -->", "<!-- BP-TABLES:END -->"
        if a in t and b in t:
            t = t[:t.index(a) + len(a)] + "\n" + block + "\n" + t[t.index(b):]
            doc.write_text(t, encoding="utf-8")


if __name__ == "__main__":
    tab_calib()
    Rs = {mk: tab_gen(mk) for mk in MARKETS}
    tab_best(Rs)
    tab_novelty()
    fig_w1_latent(Rs)
    fig_calib_tenor()
    fig_level(Rs)
    markdown(Rs)
    lines = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MACROS.items())]
    for target in (BB / "bp_macros.tex", PAP / "bp_macros.tex"):
        target.write_text("% generated by scripts/make_results_basepaper.py -- do not edit\n" + "\n".join(lines) + "\n",
                          encoding="utf-8")
    print(f"tables, figures and {len(MACROS)} macros written")
