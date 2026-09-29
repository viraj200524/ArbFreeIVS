"""Exploratory data analysis and result figures for the NIFTY implied-volatility project.

Every function takes the loaded data (see `load`) and returns (figure, stats-dict), so the same code
drives notebooks/02_eda.ipynb, the result notebooks and scripts/make_report_figures.py.
Only numpy / pandas / matplotlib are used.
"""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MUTED = "#c3c2b7"
RAMP6 = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#f0efec", "#cde2fb", "#86b6ef", "#2a78d6", "#184f95", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#f19a79", "#c7432b"])
TEN = ["1W", "2W", "1M", "2M", "3M", "6M"]


def style():
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                         "savefig.dpi": 200, "axes.axisbelow": True, "figure.facecolor": "white",
                         "axes.titlesize": 9, "axes.titlelocation": "left"})


def load(root, raw=False):
    """Load processed data (and optionally the raw NIFTY bhavcopy rows) from the repository root."""
    root = Path(root)
    P = root / "data" / "processed"
    z = np.load(P / "surfaces_NIFTY.npz", allow_pickle=True)
    d = dict(iv=z["iv"], extrap=z["extrap"], dates=pd.to_datetime(z["dates"]), tenor_days=z["tenor_days"],
             x=z["x_grid"], audit=json.load(open(P / "audit_NIFTY.json")),
             feat=pd.read_parquet(P / "features_NIFTY.parquet").set_index("date"),
             slices=pd.read_parquet(P / "slices_NIFTY.parquet"),
             forwards=pd.read_parquet(P / "forwards_NIFTY.parquet"))
    d["feat"] = d["feat"].reindex(d["dates"])
    if raw:
        cols = ["date", "instrument", "expiry", "strike", "opt_type", "contracts", "value_lakh"]
        r = pd.concat([pd.read_parquet(f, columns=cols) for f in sorted((root / "data" / "raw").glob("fo_NIFTY_*.parquet"))])
        d["raw"] = r[r["instrument"] == "OPT"]
    return d


def _atm(d):
    return int(np.argmin(np.abs(d["x"])))


# ============================================================ data EDA

def liquidity(d):
    """Traded NIFTY option contracts by year and days-to-expiry bucket (needs load(raw=True))."""
    r = d["raw"].copy()
    r["dte"] = (r["expiry"] - r["date"]).dt.days
    r["bucket"] = pd.cut(r["dte"], [-1, 2, 7, 30, 90, 10000], labels=["0-2 d", "3-7 d", "8-30 d", "31-90 d", ">90 d"])
    r["year"] = r["date"].dt.year
    tab = r.groupby(["year", "bucket"], observed=False)["contracts"].sum().unstack()
    per_day = tab.sum(1) / r.groupby("year")["date"].nunique()
    share = tab.div(tab.sum(1), axis=0) * 100
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1, 1.4]))
    ax[0].bar(per_day.index, per_day.values / 1e6, color=BLUE, width=0.7)
    ax[0].set_title("(a) NIFTY option contracts traded per day (millions)")
    cols = [ORANGE, BLUE, AQUA, YELLOW, MUTED]
    bottom = np.zeros(len(share))
    for c, col in zip(share.columns, cols):
        ax[1].bar(share.index, share[c].values, bottom=bottom, color=col, width=0.7, label=str(c),
                  edgecolor="white", linewidth=0.8)
        bottom += share[c].values
    ax[1].set_title("(b) share of traded contracts by days to expiry (%)")
    ax[1].legend(ncol=5, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    stats = {"contracts_per_day_millions": {int(k): round(v / 1e6, 2) for k, v in per_day.items()},
             "share_0_2_dte_pct": {int(k): round(v, 1) for k, v in share["0-2 d"].items()},
             "share_le_7_dte_pct": {int(k): round(v, 1) for k, v in (share["0-2 d"] + share["3-7 d"]).items()}}
    return fig, stats


def term_structure(d):
    """ATM IV per tenor through time and the frequency of inverted term structures."""
    iv, dates, a = d["iv"], d["dates"], _atm(d)
    atm = pd.DataFrame(iv[:, :, a] * 100, index=dates, columns=TEN)
    inv = (atm["1W"] > atm["3M"]).groupby(dates.year).mean() * 100
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0), gridspec_kw=dict(width_ratios=[1.8, 1]))
    for i, t in enumerate(TEN):
        ax[0].plot(atm.index, atm[t].rolling(10, min_periods=1).mean(), color=RAMP6[i], lw=1.0, label=t)
    ax[0].set_title("(a) ATM implied vol by tenor, 10-day rolling mean (%)")
    ax[0].legend(ncol=6, fontsize=7.5, loc="upper right")
    ax[1].bar(inv.index, inv.values, color=ORANGE, width=0.7)
    ax[1].set_title("(b) days with inverted term structure, 1W > 3M ATM (%)")
    fig.tight_layout()
    return fig, {"inverted_1W_gt_3M_pct_by_year": {int(k): round(v, 1) for k, v in inv.items()},
                 "inverted_overall_pct": round(float((atm["1W"] > atm["3M"]).mean() * 100), 1),
                 "atm_mean_by_tenor": {t: round(float(atm[t].mean()), 2) for t in TEN}}


def smiles(d):
    """Median smile per tenor with inter-quartile band."""
    iv, x = d["iv"] * 100, d["x"]
    fig, ax = plt.subplots(1, 6, figsize=(10.5, 2.3), sharey=True)
    st = {}
    for i, t in enumerate(TEN):
        q = np.nanpercentile(iv[:, i], [25, 50, 75], axis=0)
        ax[i].fill_between(x, q[0], q[2], color=RAMP6[i], alpha=0.25, lw=0)
        ax[i].plot(x, q[1], color=RAMP6[i], lw=1.8, marker="o", ms=2.5)
        ax[i].set_title(t)
        ax[i].set_xlabel("x")
        st[t] = {"median_put_wing_minus_atm": round(float(q[1][0] - q[1][_atm(d)]), 2)}
    ax[0].set_ylabel("implied vol (%)")
    fig.suptitle("Median smile and inter-quartile range by tenor, x = log(K/F)/sqrt(tau)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig, st


def skew_vs_vix(d):
    """One-month put skew (x=-0.22 minus ATM) through time and against India VIX."""
    iv, a = d["iv"] * 100, _atm(d)
    j = int(np.argmin(np.abs(d["x"] + 0.22)))
    skew = iv[:, 2, j] - iv[:, 2, a]
    vix = d["feat"]["vix"].values * 100
    ok = np.isfinite(skew) & np.isfinite(vix)
    corr = float(np.corrcoef(skew[ok], vix[ok])[0, 1])
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 2.9), gridspec_kw=dict(width_ratios=[1.8, 1]))
    ax[0].plot(d["dates"], pd.Series(skew).rolling(5, min_periods=1).mean(), color=BLUE, lw=0.9)
    ax[0].set_title("(a) 1M put skew: IV(x=-0.22) - IV(ATM), vol pts, 5-day mean")
    ax[1].scatter(vix[ok], skew[ok], s=5, color=BLUE, alpha=0.35, lw=0)
    ax[1].set_xlabel("India VIX (%)")
    ax[1].set_title(f"(b) skew vs VIX, corr = {corr:.2f}")
    fig.tight_layout()
    return fig, {"skew_1M_mean": round(float(np.nanmean(skew)), 2), "skew_1M_p05_p95": [round(float(v), 2) for v in np.nanpercentile(skew, [5, 95])],
                 "corr_skew_vix": round(corr, 3)}


def pca_changes(d):
    """PCA of daily changes of complete surfaces (Cont & da Fonseca stylised fact)."""
    iv, dates = d["iv"], d["dates"]
    full = np.all(np.isfinite(iv), (1, 2))
    gap = np.diff(dates.values.astype("datetime64[D]").astype(np.int64))
    ok = full[:-1] & full[1:] & (gap <= 5)
    dX = (iv[1:] - iv[:-1])[ok].reshape(ok.sum(), -1) * 100
    dX = dX - dX.mean(0)
    _, s, vt = np.linalg.svd(dX, full_matrices=False)
    ev = s ** 2 / np.sum(s ** 2)
    fig, ax = plt.subplots(1, 4, figsize=(10.5, 2.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1]))
    ax[0].bar(np.arange(1, 9), ev[:8] * 100, color=BLUE, width=0.7)
    ax[0].set_title("(a) explained variance (%)")
    ax[0].set_xlabel("component")
    for i in range(3):
        L = vt[i].reshape(len(TEN), len(d["x"]))
        L = L * np.sign(L.sum()) if i == 0 else L
        m = np.abs(L).max()
        im = ax[i + 1].imshow(L, cmap=DIV, vmin=-m, vmax=m, aspect="auto")
        ax[i + 1].set_title(f"({'bcd'[i]}) PC{i+1} loadings ({ev[i]*100:.0f}%)")
        ax[i + 1].set_yticks(range(6), TEN)
        ax[i + 1].set_xticks([0, 5, 8], ["-0.40", "0", "0.18"])
        ax[i + 1].grid(False)
    fig.tight_layout()
    return fig, {"n_changes": int(ok.sum()), "explained_variance_pct": [round(float(v) * 100, 1) for v in ev[:6]],
                 "cum_3_pct": round(float(ev[:3].sum()) * 100, 1)}


def leverage_and_returns(d):
    """Leverage effect (return vs change in 1M ATM IV) and the fat-tailed return distribution."""
    iv, a = d["iv"] * 100, _atm(d)
    ret = d["feat"]["ret"].values * 100
    dvol = np.r_[np.nan, np.diff(iv[:, 2, a])]
    ok = np.isfinite(ret) & np.isfinite(dvol) & (np.abs(dvol) < 40)
    corr = float(np.corrcoef(ret[ok], dvol[ok])[0, 1])
    b = np.polyfit(ret[ok], dvol[ok], 1)
    r = ret[np.isfinite(ret)]
    mu, sd = r.mean(), r.std()
    kurt = float(np.mean(((r - mu) / sd) ** 4) - 3)
    skw = float(np.mean(((r - mu) / sd) ** 3))
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 2.9))
    ax[0].scatter(ret[ok], dvol[ok], s=5, alpha=0.35, color=BLUE, lw=0)
    xx = np.linspace(ret[ok].min(), ret[ok].max(), 10)
    ax[0].plot(xx, np.polyval(b, xx), color=ORANGE, lw=1.4)
    ax[0].set_xlabel("NIFTY daily log return (%)")
    ax[0].set_ylabel("change in 1M ATM IV (vol pts)")
    ax[0].set_title(f"(a) leverage effect: corr = {corr:.2f}, slope = {b[0]:.2f} vol pt per 1%")
    bins = np.linspace(-6, 6, 81)
    ax[1].hist(np.clip(r, -6, 6), bins=bins, density=True, color=MUTED, label="NIFTY")
    g = np.exp(-0.5 * ((bins - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
    ax[1].plot(bins, g, color=ORANGE, lw=1.4, label="normal, same mean / s.d.")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1e-3, None)
    ax[1].set_xlabel("daily log return (%)")
    ax[1].set_title(f"(b) returns: skewness {skw:.2f}, excess kurtosis {kurt:.1f}")
    ax[1].legend(fontsize=7.5)
    fig.tight_layout()
    return fig, {"corr_ret_dATM1M": round(corr, 3), "slope_volpts_per_pct": round(float(b[0]), 3),
                 "ret_daily_sd_pct": round(float(sd), 3), "ret_skew": round(skw, 3), "ret_excess_kurtosis": round(kurt, 2)}


def fit_quality(d):
    """SVI fit error by days to expiry, and where the grid relies on extrapolation."""
    sl = d["slices"].copy()
    sl["bucket"] = pd.cut(sl["days"], [2, 7, 14, 30, 60, 120, 400], labels=["3-7", "8-14", "15-30", "31-60", "61-120", ">120"])
    groups = [g["rmse"].values * 100 for _, g in sl.groupby("bucket", observed=False)]
    fin = np.isfinite(d["iv"])
    ext = np.where(fin, d["extrap"], np.nan)
    rate = np.nanmean(ext, 0) * 100
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 2.8))
    ax[0].boxplot(groups, tick_labels=[str(c) for c in sl["bucket"].cat.categories], showfliers=False,
                  medianprops=dict(color=ORANGE), boxprops=dict(color=BLUE), whiskerprops=dict(color=BLUE),
                  capprops=dict(color=BLUE))
    ax[0].set_xlabel("days to expiry")
    ax[0].set_title("(a) SVI fit RMSE per expiry slice (vol pts)")
    im = ax[1].imshow(rate, cmap=SEQ, aspect="auto", vmin=0)
    ax[1].set_yticks(range(6), TEN)
    ax[1].set_xticks(range(len(d["x"])), [f"{v:+.2f}" for v in d["x"]], fontsize=7)
    ax[1].grid(False)
    for i in range(rate.shape[0]):
        for j in range(rate.shape[1]):
            ax[1].text(j, i, f"{rate[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                       color="white" if rate[i, j] > 0.6 * np.nanmax(rate) else INK)
    ax[1].set_title("(b) grid nodes extrapolated beyond quoted strikes (%)")
    fig.tight_layout()
    return fig, {"svi_rmse_median_by_dte": {str(c): round(float(np.median(g)), 3) for c, g in zip(sl["bucket"].cat.categories, groups)},
                 "extrapolated_overall_pct": round(float(np.nanmean(ext) * 100), 2)}


# ============================================================ result figures

def load_results(root):
    root = Path(root) / "results"
    cal = {m: np.load(root / "calibration" / f"calib_{m}_g0.001.npz", allow_pickle=True) for m in ("MRSJ", "NJZB")}
    out = dict(cal=cal,
               cal_summary={m: list(json.load(open(root / "calibration" / f"calib_summary_{m}.json")).values())[0] for m in ("MRSJ", "NJZB")},
               gen=json.load(open(root / "generation" / "gen_results.json")),
               risk=json.load(open(root / "risk" / "risk_results.json")),
               adversarial=json.load(open(root / "adversarial" / "adversarial_calendar.json")))
    out["gen_samples"] = {f.stem.replace("gen_", ""): np.load(f)["iv"] for f in (root / "generation").glob("gen_*.npz")}
    return out


def calibration_errors(res):
    """Error heatmaps (tenor x moneyness) and rolling RMSE through time for both families."""
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.9), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
    vmax = 0
    rm = {}
    for m in ("NJZB", "MRSJ"):
        e = res["cal"][m]["iv_fit"] - res["cal"][m]["iv_mkt"]
        rm[m] = np.sqrt(np.nanmean(e ** 2, 0)) * 100
        vmax = max(vmax, np.nanmax(rm[m]))
    x = res["cal"]["MRSJ"]["x_grid"]
    for i, m in enumerate(("NJZB", "MRSJ")):
        ax[i].imshow(rm[m], cmap=SEQ, vmin=0, vmax=vmax, aspect="auto")
        for a in range(rm[m].shape[0]):
            for b in range(rm[m].shape[1]):
                ax[i].text(b, a, f"{rm[m][a, b]:.1f}", ha="center", va="center", fontsize=6.5,
                           color="white" if rm[m][a, b] > 0.6 * vmax else INK)
        ax[i].set_yticks(range(6), TEN)
        ax[i].set_xticks(range(len(x)), [f"{v:+.2f}" for v in x], fontsize=6.5)
        ax[i].grid(False)
        ax[i].set_title(f"({'ab'[i]}) {'NJZB (Ning et al.)' if m == 'NJZB' else 'MRS-J (ours)'}: RMSE by node")
    dates = pd.to_datetime(res["cal"]["MRSJ"]["dates"])
    for m, col, lab in (("NJZB", ORANGE, "NJZB"), ("MRSJ", BLUE, "MRS-J")):
        e = res["cal"][m]["iv_fit"] - res["cal"][m]["iv_mkt"]
        day = np.sqrt(np.nanmean(e ** 2, (1, 2))) * 100
        ax[2].plot(dates, pd.Series(day).rolling(20, min_periods=1).mean(), color=col, lw=1.1, label=lab)
    ax[2].axvline(pd.Timestamp("2024-07-01"), color=INK2, lw=0.8, ls="--")
    ax[2].set_title("(c) daily IV RMSE, 20-day rolling mean (vol pts)")
    ax[2].legend(fontsize=7.5)
    fig.tight_layout()
    return fig, {m: {"node_rmse_max": round(float(np.nanmax(rm[m])), 2), "node_rmse_min": round(float(np.nanmin(rm[m])), 2)} for m in rm}


def fit_examples(res, days=("2023-11-15", "2020-03-17")):
    """Market vs fitted smiles on a calm and a crisis day at three tenors."""
    x = res["cal"]["MRSJ"]["x_grid"]
    dates = pd.to_datetime(res["cal"]["MRSJ"]["dates"])
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 4.8))
    for r_, day in enumerate(days):
        i = int(np.argmin(np.abs(dates - pd.Timestamp(day))))
        for c_, t in enumerate((0, 2, 5)):
            a = ax[r_, c_]
            a.plot(x, res["cal"]["MRSJ"]["iv_mkt"][i, t] * 100, "o", color=INK, ms=4, label="market (SVI grid)")
            a.plot(x, res["cal"]["NJZB"]["iv_fit"][i, t] * 100, color=ORANGE, lw=1.6, label="NJZB")
            a.plot(x, res["cal"]["MRSJ"]["iv_fit"][i, t] * 100, color=BLUE, lw=1.6, label="MRS-J")
            a.set_title(f"{dates[i].date()}  tenor {TEN[t]}")
            if c_ == 0:
                a.set_ylabel("implied vol (%)")
            if r_ == 1:
                a.set_xlabel("x = log(K/F)/sqrt(tau)")
    ax[0, 0].legend(fontsize=7.5)
    fig.tight_layout()
    return fig, {}


def regime_paths(res, feat):
    """Calibrated MRS-J state variables: stress probability, jump intensity, calm-state vol."""
    z = res["cal"]["MRSJ"]
    n, U = list(z["names"]), z["U"]
    dates = pd.to_datetime(z["dates"])
    pl = U[:, [n.index("pi_logit1"), n.index("pi_logit2")]]
    pi = np.exp(np.c_[np.zeros(len(U)), pl])
    pi /= pi.sum(1, keepdims=True)
    lam = np.exp(np.clip(U[:, [n.index(f"log_lam{j}") for j in range(3)]], -10, 5))
    lam_eff = (pi * lam).sum(1)
    mJ = 0.5 * np.tanh(U[:, n.index("jump_mean")])
    vix = feat.reindex(dates)["vix"].values
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.8))
    ax[0].plot(dates, pi[:, 2], color=BLUE, lw=0.9)
    ax[0].set_title(f"(a) stress-state probability (corr with VIX {np.corrcoef(pi[:, 2], vix)[0, 1]:.2f})")
    ax[1].plot(dates, lam_eff, color=BLUE, lw=0.9)
    ax[1].set_title("(b) expected jump intensity at t (per year)")
    ax[2].plot(dates, mJ * 100, color=BLUE, lw=0.9)
    ax[2].set_title("(c) mean jump size (%)")
    fig.tight_layout()
    return fig, {"corr_pi3_vix": round(float(np.corrcoef(pi[:, 2], vix)[0, 1]), 3),
                 "jump_intensity_median": round(float(np.median(lam_eff)), 3),
                 "mean_jump_median_pct": round(float(np.median(mJ) * 100), 2)}


LAB = {"theta_CFM_MRSJ": "MRS-J + CFM (ours)", "theta_VAE_MRSJ": "MRS-J + VAE", "theta_CFM_NJZB": "NJZB + CFM",
       "theta_VAE_NJZB": "NJZB + VAE (Ning et al.)", "grid_VAE_penalty": "grid VAE + penalty",
       "grid_latentFM_Brooks": "latent FM (Bajalica et al.)", "grid_CFM": "grid FM (no penalty)"}


def generation_summary(res):
    """Fidelity (W1, Q99) against validity for every generator."""
    g = res["gen"]
    keys = [k for k in LAB if k in g]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.1))
    y = np.arange(len(keys))
    ax[0].barh(y, [g[k]["arb_all"][0] for k in keys], color=[BLUE if k.startswith("theta") else ORANGE for k in keys], height=0.6)
    ax[0].set_yticks(y, [LAB[k] for k in keys])
    ax[0].set_xlim(90, 100.5)
    ax[0].set_title("(a) samples passing all static tests (%)")
    for i, k in enumerate(keys):
        ax[0].text(g[k]["arb_all"][0] + 0.1, i, f"{g[k]['arb_all'][0]:.1f}", va="center", fontsize=7.5, color=INK)
    for k in keys:
        col = BLUE if k.startswith("theta") else ORANGE
        ax[1].scatter(g[k]["W1"][0], g[k]["Q99"][0], s=36, color=col, edgecolor="white", lw=1.2, zorder=3)
        off = {"grid_latentFM_Brooks": (-6, 9), "grid_CFM": (6, -11), "theta_CFM_NJZB": (7, -3),
               "theta_CFM_MRSJ": (7, 2)}.get(k, (5, 3))
        ax[1].annotate(LAB[k], (g[k]["W1"][0], g[k]["Q99"][0]), textcoords="offset points", xytext=off, fontsize=7)
    ax[1].set_xlabel("marginal W1 to market (vol pts)")
    ax[1].set_ylabel("Q99 quantile-surface error (vol pts)")
    ax[1].set_yscale("log")
    ax[1].set_yticks([2, 3, 5, 10, 20], ["2", "3", "5", "10", "20"])
    ax[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[1].set_title("(b) fidelity (lower-left is better); blue = parameter space, orange = grid")
    fig.tight_layout()
    return fig, {k: {"W1": round(g[k]["W1"][0], 3), "Q99": round(g[k]["Q99"][0], 2), "pass_pct": round(g[k]["arb_all"][0], 1)} for k in keys}


def quantile_smiles(res, market_iv, tenor=2):
    """1%, 50%, 99% pointwise quantile smiles at one tenor: market vs three generators."""
    x = res["cal"]["MRSJ"]["x_grid"]
    gens = {"MRS-J + CFM (ours)": ("theta_CFM_MRSJ", BLUE), "NJZB + VAE (Ning et al.)": ("theta_VAE_NJZB", ORANGE),
            "latent FM (Bajalica et al.)": ("grid_LFM", AQUA)}
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 2.8), sharey=False)
    for a, q in zip(ax, (0.01, 0.5, 0.99)):
        a.plot(x, np.nanquantile(market_iv[:, tenor], q, 0) * 100, "o", color=INK, ms=4, label="market (train)")
        for lab, (k, col) in gens.items():
            s = res["gen_samples"][k]
            s = s[np.all(np.isfinite(s), (1, 2))]
            a.plot(x, np.quantile(s[:, tenor], q, 0) * 100, color=col, lw=1.5, label=lab)
        a.set_title(f"{int(q*100)}% quantile smile, tenor {TEN[tenor]}")
        a.set_xlabel("x")
    ax[0].set_ylabel("implied vol (%)")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    return fig, {}


def risk_summary(res):
    """99% VaR exceedance rate per book and generator against the 1% target."""
    R = res["risk"]["books"]
    books = {"short_1M_straddle": "short 1M straddle", "risk_reversal_1W": "1W risk reversal",
             "calendar_3M_1M": "3M/1M calendar", "tail_put_seller": "tail-put seller"}
    meth = [("theta_CFM", "θ-CFM (ours)", BLUE), ("grid_CFM_keep", "grid-CFM keep", AQUA),
            ("grid_CFM_discard", "grid-CFM discard", YELLOW), ("FHS", "FHS", ORANGE)]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.0))
    for ib, (b, bl) in enumerate(books.items()):
        for im, (m, ml, col) in enumerate(meth):
            r = R[b][m]["0.99"]
            yy = ib + (im - 1.5) * 0.17
            ax[0].scatter(r["exceed_rate"] * 100, yy, color=col, s=30, edgecolor="white", lw=1, zorder=3,
                          label=ml if ib == 0 else None, marker="o" if r["kupiec_LR_p"][1] >= 0.05 else "X")
            ax[1].scatter(r["quantile_loss"], yy, color=col, s=30, edgecolor="white", lw=1, zorder=3)
    for a in ax:
        a.set_yticks(range(4), list(books.values()))
    ax[0].axvline(1.0, color=INK2, lw=0.9, ls="--")
    ax[0].set_title("(a) 99% VaR exceedance rate (%) — X: rejected by Kupiec at 5%")
    ax[0].legend(fontsize=7, loc="lower right")
    ax[1].set_title("(b) 99% quantile (pinball) loss, index points — lower is better")
    fig.tight_layout()
    return fig, {}
