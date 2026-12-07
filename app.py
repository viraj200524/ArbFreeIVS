"""ArbFreeIVS web console: python -m streamlit run app.py

A read-only front end over the trained generators, calibrated surfaces, benchmark
results and risk backtests. Inference runs live; nothing is trained or rewritten.
"""
from pathlib import Path
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from niftyvol import dashboard as data
from niftyvol.black import black_otm
from niftyvol.publication import risk_artifacts
from niftyvol.risk import BOOK_NAMES

ROOT = Path(__file__).resolve().parent
PAGES = {
    "Overview": ":material/dashboard:",
    "Research Story": ":material/lightbulb:",
    "Live Pipeline": ":material/route:",
    "Surface Generator": ":material/auto_awesome:",
    "Surface Explorer": ":material/view_in_ar:",
    "Arbitrage Validator": ":material/verified:",
    "Model Architecture": ":material/account_tree:",
    "Base-Paper Results": ":material/compare_arrows:",
    "Benchmarks": ":material/leaderboard:",
    "Risk Engine": ":material/shield:",
    "System & Artifacts": ":material/dns:",
}
MARKETS = ("NIFTY", "SPY")

# Colour roles (validated dark categorical slots + fixed status palette)
ACCENT, ORANGE, AQUA = "#3987e5", "#d95926", "#199e70"
MUTED, CONTROL = "#4b5563", "#898781"
GOOD, WARN, BAD = "#0ca30c", "#fab219", "#d03b3b"
INK, INK2, INK3, GRID = "#f0efec", "#c3c2b7", "#898781", "#262c38"
BLUES = [[0, "#0d366b"], [0.35, "#1c5cab"], [0.7, "#3987e5"], [1, "#b7d3f6"]]
CHECKS = {"bounds": "Price bounds", "call_spread": "Call spread", "butterfly": "Butterfly",
          "calendar": "Calendar", "all": "All constraints"}
CHECK_HELP = {"bounds": "Call price between intrinsic value and the forward",
              "call_spread": "Calls get cheaper as strike rises, never faster than 1:1",
              "butterfly": "Prices convex in strike: implied density is non-negative",
              "calendar": "Total variance never decreases with maturity",
              "all": "Every node passes every condition"}

st.set_page_config(page_title="ArbFreeIVS · Volatility Surface Engine", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.4rem; max-width: 1440px;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(255,255,255,.06);}
.brand {display:flex; align-items:center; gap:.7rem; margin:.2rem 0 1.1rem 0;}
.brand .logo {width:38px; height:38px; border-radius:10px; display:flex; align-items:center; justify-content:center;
  background:linear-gradient(135deg,#1c5cab,#3987e5); font-weight:800; color:#fff; font-size:1.05rem;}
.brand .name {font-weight:750; font-size:1.15rem; color:#f8fafc; line-height:1.1;}
.brand .tag {font-size:.74rem; color:#9ca3af;}
.page-head {margin-bottom:1.1rem;}
.page-head .title {font-size:1.85rem; font-weight:750; color:#f8fafc; letter-spacing:-.01em;}
.page-head .sub {color:#9ca3af; font-size:.98rem; margin-top:.15rem;}
.hero {border:1px solid rgba(57,135,229,.35); border-radius:16px; padding:1.4rem 1.6rem; margin-bottom:1.1rem;
  background:radial-gradient(120% 140% at 0% 0%, rgba(57,135,229,.22) 0%, rgba(17,24,39,.6) 55%, rgba(11,15,25,1) 100%);}
.hero .eyebrow {font-size:.75rem; letter-spacing:.12em; text-transform:uppercase; color:#86b6ef; font-weight:700;}
.hero .title {font-size:2.05rem; font-weight:800; color:#f8fafc; margin:.25rem 0 .35rem 0; letter-spacing:-.015em;}
.hero .text {color:#c3c2b7; font-size:1.0rem; max-width:980px;}
.kpi {background:#111827; border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:.85rem 1rem; height:100%;}
.kpi .label {font-size:.72rem; color:#9ca3af; text-transform:uppercase; letter-spacing:.06em; font-weight:600;}
.kpi .value {font-size:1.6rem; font-weight:700; color:#f8fafc; margin-top:.2rem; line-height:1.15;}
.kpi .value small {font-size:.95rem; color:#9ca3af; font-weight:500;}
.kpi .sub {font-size:.8rem; color:#9ca3af; margin-top:.25rem;}
.kpi.accent {border-color:rgba(57,135,229,.55); background:linear-gradient(180deg,rgba(57,135,229,.14),#111827);}
.pill {display:inline-block; padding:.12rem .6rem; border-radius:999px; font-size:.78rem; font-weight:650; white-space:nowrap;}
.pill.pass {background:rgba(12,163,12,.16); color:#4ade80; border:1px solid rgba(12,163,12,.5);}
.pill.fail {background:rgba(208,59,59,.16); color:#f87171; border:1px solid rgba(208,59,59,.5);}
.pill.warn {background:rgba(250,178,25,.14); color:#fcd34d; border:1px solid rgba(250,178,25,.5);}
.pill.info {background:rgba(57,135,229,.16); color:#86b6ef; border:1px solid rgba(57,135,229,.5);}
.checks {display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:.6rem; margin:.4rem 0 .8rem 0;}
.check {background:#111827; border:1px solid rgba(255,255,255,.08); border-radius:10px; padding:.6rem .75rem;}
.check .name {font-size:.82rem; color:#e5e7eb; font-weight:650; margin-bottom:.3rem;}
.check .hint {font-size:.72rem; color:#9ca3af; margin-top:.35rem; line-height:1.25;}
.module {background:#111827; border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:.9rem 1rem; min-height:118px;}
.module .name {font-weight:700; color:#f8fafc; font-size:.98rem;}
.module .text {color:#9ca3af; font-size:.84rem; margin-top:.3rem;}
.section {font-size:1.12rem; font-weight:700; color:#f8fafc; margin:1.2rem 0 .5rem 0;}
.note {color:#9ca3af; font-size:.83rem;}
.status-row {display:flex; justify-content:space-between; font-size:.8rem; color:#c3c2b7; margin:.15rem 0;}
.dot {display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; background:#0ca30c;}
.flow {display:flex; flex-wrap:wrap; gap:.35rem; align-items:stretch; margin:.2rem 0 .6rem 0;}
.flow .step {flex:1 1 0; min-width:120px; background:#111827; border:1px solid rgba(255,255,255,.08); border-radius:10px; padding:.6rem .7rem;}
.flow .step.hot {border-color:rgba(57,135,229,.6); background:linear-gradient(180deg,rgba(57,135,229,.18),#111827);}
.flow .num {font-size:.68rem; color:#86b6ef; font-weight:700; letter-spacing:.08em;}
.flow .name {font-weight:700; color:#f8fafc; font-size:.9rem; margin-top:.1rem;}
.flow .text {color:#9ca3af; font-size:.76rem; margin-top:.2rem; line-height:1.3;}
.flow .arrow {align-self:center; color:#64748b; font-size:1.1rem;}
.story {background:#111827; border:1px solid rgba(255,255,255,.08); border-radius:12px; padding:.95rem 1.05rem; height:100%; margin-bottom:.8rem;}
.story.hot {border-color:rgba(57,135,229,.6); background:linear-gradient(180deg,rgba(57,135,229,.16),#111827);}
.story .tag {font-size:.68rem; color:#86b6ef; font-weight:700; letter-spacing:.08em; text-transform:uppercase; margin-bottom:.25rem;}
.story .name {font-weight:700; color:#f8fafc; font-size:1.0rem;}
.story .text {color:#c3c2b7; font-size:.86rem; margin-top:.35rem; line-height:1.45;}
.flow .step .name {font-size:.95rem;}
[data-testid="stTabs"] button p {font-size:.95rem; font-weight:600;}
.legend {display:flex; gap:.5rem; flex-wrap:wrap; margin:.2rem 0 .9rem 0;}
.chip {padding:.18rem .7rem; border-radius:999px; font-size:.8rem; font-weight:650;}
.chip.data, .nd.data {background:#e5e7eb; color:#0b0f19; border:1px solid #e5e7eb;}
.chip.learn, .nd.learn {background:#173b6c; color:#fff; border:1px solid #3987e5;}
.chip.exact, .nd.exact {background:#b8420f; color:#fff; border:1px solid #fb923c;}
.nd.out {background:#0c2a4d; color:#fff; border:2px solid #3987e5; box-shadow:0 0 18px rgba(57,135,229,.35);}
.archlbl {font-size:.74rem; letter-spacing:.12em; text-transform:uppercase; color:#9ca3af; font-weight:700; margin:.3rem 0 .35rem 0;}
.arch {display:grid; grid-template-columns:minmax(0,1fr) 26px minmax(0,1fr) 26px minmax(0,1fr) 26px minmax(0,1fr) 26px minmax(0,1fr) 26px minmax(0,1fr); align-items:stretch;}
.arch.links {margin:.35rem 0 .2rem 0; min-height:1.6rem;}
.nd {border-radius:10px; padding:.6rem .65rem; text-align:center; display:flex; flex-direction:column; justify-content:center; min-height:74px;}
.nd .t {font-weight:750; font-size:.98rem; line-height:1.2;}
.nd .s {font-size:.76rem; opacity:.85; margin-top:.2rem; line-height:1.25;}
.ar {align-self:center; text-align:center; color:#94a3b8; font-size:1.25rem; position:relative;}
.ar .al {font-size:.68rem; color:#9ca3af; position:absolute; top:-1.1rem; left:50%; transform:translateX(-50%);}
.lk {font-size:.8rem; color:#86b6ef; text-align:center; font-weight:600; white-space:nowrap;}
.dec {display:flex; align-items:center; gap:.15rem; flex-wrap:nowrap; padding:.6rem 0 .4rem 0;}
.dec > .nd, .dec > .stack {flex:1 1 0; min-width:0;}
.dec .ar {flex:0 0 34px;}
.stack {display:flex; flex-direction:column; gap:.4rem;}
.stack .nd {min-height:52px; padding:.4rem .5rem;}
@media (max-width: 900px) {.checks {grid-template-columns:repeat(2,minmax(0,1fr));} .flow .arrow {display:none;}}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- cached loaders

def signature(paths):
    return tuple((str(p), p.stat().st_mtime_ns) for p in paths if p.exists())


@st.cache_data(show_spinner=False)
def load_npz(path, modified):
    return data.read_npz(path)


def arrays(path):
    path = Path(path)
    return load_npz(str(path), path.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def benchmark(market, source_signature):
    return data.generation_table(ROOT, market)


@st.cache_data(show_spinner=False)
def risk_data(source_signature):
    return risk_artifacts(ROOT)


@st.cache_data(show_spinner=False)
def checkpoint_summary(path, modified):
    return data.checkpoint_summary(path)


@st.cache_data(show_spinner=False)
def observed(market, modified):
    return data.observed_grids(ROOT, market)


@st.cache_resource(show_spinner=False)
def compute_device():
    import torch
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0), torch.__version__
    return "cpu", "CPU", torch.__version__


BENCH_SIGNATURE = signature(list((ROOT / "results").rglob("*results*.json")) + list((ROOT / "results/spy").rglob("metrics.json"))
                            + [ROOT / "results/noise_floors.json"])
RISK_SIGNATURE = signature(list((ROOT / "docs/independent_audit/evidence").glob("*.npz")) + list((ROOT / "results/verified").glob("*/forecasts.npz")))


# --------------------------------------------------------------------------- UI helpers

def head(title, sub):
    st.markdown(f"<div class='page-head'><div class='title'>{title}</div><div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def section(text):
    st.markdown(f"<div class='section'>{text}</div>", unsafe_allow_html=True)


def kpis(items):
    """items: (label, value, sub[, accent])"""
    for col, item in zip(st.columns(len(items)), items):
        label, value, sub = item[:3]
        accent = " accent" if len(item) > 3 and item[3] else ""
        col.markdown(f"<div class='kpi{accent}'><div class='label'>{label}</div><div class='value'>{value}</div>"
                     f"<div class='sub'>{sub}</div></div>", unsafe_allow_html=True)


def pill(ok, yes="✓ Pass", no="✗ Fail"):
    return f"<span class='pill {'pass' if ok else 'fail'}'>{yes if ok else no}</span>"


def check_cards(result):
    cards = "".join(f"<div class='check'><div class='name'>{CHECKS[key]}</div>{pill(bool(np.asarray(result[key]).ravel()[0]))}"
                    f"<div class='hint'>{CHECK_HELP[key]}</div></div>" for key in CHECKS)
    st.markdown(f"<div class='checks'>{cards}</div>", unsafe_allow_html=True)


def style(fig, height=380, title=None, legend=True):
    top = (34 if title else 8) + (30 if legend else 0) + 8
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="system-ui, -apple-system, Segoe UI, sans-serif", color=INK2, size=12),
                      margin=dict(l=10, r=10, t=top, b=10), showlegend=legend,
                      title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left", y=1, yref="container", yanchor="top",
                                 pad=dict(t=8)) if title else None,
                      legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, font=dict(color=INK2)),
                      hoverlabel=dict(bgcolor="#111827", bordercolor="#334155", font=dict(color=INK)))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#383835", linecolor="#383835")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#383835", linecolor="#383835")
    return fig


def legend_below(fig, gap=-.16):
    """Horizontal legend under the plot, for charts whose legend would wrap into the title."""
    fig.update_layout(legend=dict(orientation="h", yanchor="top", y=gap, xanchor="left", x=0),
                      margin=dict(t=46, b=90))
    return fig


def chart(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


def csv_button(frame, name, label="Download CSV"):
    st.download_button(label, frame.to_csv(index=False).encode("utf-8-sig"), name, "text/csv",
                       key=f"csv_{name}", icon=":material/download:")


def axis_label(market):
    return "Moneyness K/S" if market == "SPY" else "Moneyness x = log(K/F)/√T"


def market_grid(market):
    grid = arrays(data.grid_paths(ROOT, market))
    return grid["tenor_days"], grid["x_grid"]


def atm_1m(days, x, market):
    """(tenor index nearest 30 days, ATM strike index)."""
    return int(np.abs(np.asarray(days) - 30).argmin()), int(np.abs(np.asarray(x) - (1 if market == "SPY" else 0)).argmin())


def pct(value):
    return "—" if value is None or not np.isfinite(value) else f"{100 * value:.1f}%"


def surface_figures(iv, days, x, market, key, observed_iv=None, observed_name="Market"):
    """Shared surface panel: 3D/heatmap, smile and ATM term structure."""
    tau = days / 365
    c1, c2, c3 = st.columns([1.2, 1, 1])
    quantity = c1.radio("Quantity", ["Implied volatility", "Normalised call price"], horizontal=True, key=f"{key}_quantity")
    view = c2.radio("View", ["3D surface", "Heatmap"], horizontal=True, key=f"{key}_view")
    tenor = c3.selectbox("Smile maturity (days)", days.tolist(), format_func=lambda d: f"{d:.0f}", key=f"{key}_tenor_{market}")
    if quantity == "Implied volatility":
        z, zlabel = iv * 100, "IV (%)"
        zobs = observed_iv * 100 if observed_iv is not None else None
    else:
        kap = data.kappa_grid(days, x, market)
        to_price = lambda s: black_otm(kap, s * np.sqrt(tau)[:, None]) + np.maximum(1 - kap, 0)
        z, zlabel = to_price(iv), "C / (D·F)"
        zobs = to_price(np.where(np.isfinite(observed_iv), observed_iv, np.nan)) if observed_iv is not None else None
    if view == "3D surface":
        fig = go.Figure(go.Surface(z=z, x=x, y=days, colorscale=BLUES, name="Surface",
                                   colorbar=dict(title=dict(text=zlabel, font=dict(color=INK2)), thickness=12, len=.7, tickfont=dict(color=INK2)),
                                   hovertemplate="maturity %{y:.0f}d<br>moneyness %{x:.3f}<br>" + zlabel + " %{z:.3f}<extra></extra>"))
        if zobs is not None:
            gx, gy = np.meshgrid(x, days)
            fig.add_trace(go.Scatter3d(x=gx.ravel(), y=gy.ravel(), z=zobs.ravel(), mode="markers", name=observed_name,
                                       marker=dict(size=3.5, color=ORANGE, line=dict(color="#0b0f19", width=1))))
        axis = dict(gridcolor="#2c3443", backgroundcolor="rgba(0,0,0,0)", color=INK2)
        fig.update_layout(scene=dict(xaxis=dict(title=axis_label(market), **axis), yaxis=dict(title="Maturity (days)", **axis),
                                     zaxis=dict(title=zlabel, **axis), camera=dict(eye=dict(x=1.45, y=1.65, z=.85)),
                                     aspectratio=dict(x=1.25, y=1.25, z=.75)))
        chart(style(fig, 540, legend=zobs is not None))
    else:
        fig = go.Figure(go.Heatmap(z=z, x=x, y=days, colorscale=BLUES, colorbar=dict(title=zlabel, thickness=12),
                                   hovertemplate="maturity %{y:.0f}d<br>moneyness %{x:.3f}<br>" + zlabel + " %{z:.3f}<extra></extra>"))
        fig.update_layout(xaxis_title=axis_label(market), yaxis_title="Maturity (days)")
        chart(style(fig, 440, legend=False))
    it = days.tolist().index(tenor)
    atm = atm_1m(days, x, market)[1]
    s1, s2 = st.columns(2)
    with s1:
        fig = go.Figure(go.Scatter(x=x, y=iv[it] * 100, name="Model", mode="lines+markers", line=dict(color=ACCENT, width=2), marker=dict(size=8)))
        if observed_iv is not None:
            fig.add_trace(go.Scatter(x=x, y=observed_iv[it] * 100, name=observed_name, mode="markers", marker=dict(size=9, color=ORANGE, symbol="diamond")))
        fig.update_layout(xaxis_title=axis_label(market), yaxis_title="IV (%)")
        chart(style(fig, 330, f"Volatility smile · {tenor:g}-day", legend=observed_iv is not None))
    with s2:
        fig = go.Figure(go.Scatter(x=days, y=iv[:, atm] * 100, name="Model", mode="lines+markers", line=dict(color=ACCENT, width=2), marker=dict(size=8)))
        if observed_iv is not None:
            fig.add_trace(go.Scatter(x=days, y=observed_iv[:, atm] * 100, name=observed_name, mode="markers", marker=dict(size=9, color=ORANGE, symbol="diamond")))
        fig.update_layout(xaxis_title="Maturity (days)", yaxis_title="IV (%)")
        chart(style(fig, 330, "At-the-money term structure", legend=observed_iv is not None))


def validity_rates(bank, days, x, market, tol=1e-7):
    res = data.grid_check(bank, days, x, market, tol)
    return {CHECKS[k]: 100 * float(np.mean(v)) for k, v in res.items()}


# --------------------------------------------------------------------------- pages

def page_overview(market):
    nifty, _ = benchmark("NIFTY", BENCH_SIGNATURE)
    spy, _ = benchmark("SPY", BENCH_SIGNATURE)
    st.markdown("""<div class='hero'><div class='eyebrow'>Volatility surface engine · NIFTY & SPY</div>
<div class='title'>Arbitrage-free implied volatility surfaces, generated on demand</div>
<div class='text'>A latent flow-matching generator whose decoder is an option-pricing map: every sample is a convex mixture of
globally constrained eSSVI price surfaces, so static no-arbitrage holds by construction. No penalty terms, no filtering.</div></div>""",
                unsafe_allow_html=True)

    def ours(frame):
        rows = frame[frame["Model"] == data.EXACT3]
        return rows.iloc[0] if not rows.empty else None

    n, s = ours(nifty), ours(spy)
    phase1 = nifty.set_index("Model").get("SWD", pd.Series(dtype=float)).get("MRS-J + CFM (Phase 1)")
    adapted = spy.set_index("Model").get("SWD", pd.Series(dtype=float)).get("Adapted official latent FM")
    archive = ROOT / "data/processed/surfaces_NIFTY.npz"
    days_n = len(arrays(archive)["dates"]) if archive.exists() else (
        len(arrays(data.grid_paths(ROOT, "NIFTY"))["dates"]) if data.grid_paths(ROOT, "NIFTY").exists() else 0)
    days_s = len(arrays(data.grid_paths(ROOT, "SPY"))["dates"]) if data.grid_paths(ROOT, "SPY").exists() else 0
    items = [("Static validity", "100%", "Every benchmark sample, both markets", True)]
    if n is not None:
        items.append(("NIFTY fidelity · SWD", f"{n['SWD']:.3f} <small>± {n['SWD SD']:.3f}</small>",
                      f"{100 * (1 - n['SWD'] / phase1):.0f}% below Phase 1 MRS-J" if phase1 else "3 independent trainings"))
    if s is not None:
        items.append(("SPY fidelity · SWD", f"{s['SWD']:.3f} <small>± {s['SWD SD']:.3f}</small>",
                      f"{100 * (1 - s['SWD'] / adapted):.0f}% below adapted latent FM" if adapted else "3 independent trainings"))
    items.append(("Market history", f"{days_n:,} <small>+ {days_s:,} days</small>", "NIFTY 2019–2026 · SPY 2020–2023 trading days"))
    bp_spy = bp_tables("SPY")[0]
    ours_bp, theirs_bp = (bp_row(bp_spy, "Exact LFM eSSVIx3 + VIX (ours)"), bp_row(bp_spy, "CTMC-CVAE (VIX)")) if not bp_spy.empty else (None, None)
    if ours_bp is not None and theirs_bp is not None:
        items.append(("vs base paper · SPY W1", f"{ours_bp['W1']:.2f} <small>vs {theirs_bp['W1']:.2f}</small>",
                      f"{100 * (1 - ours_bp['W1'] / theirs_bp['W1']):.0f}% closer than Ning et al.'s best model", True))
    else:
        items.append(("Benchmark entries", f"{len(nifty) + len(spy) - 2}", "Generators evaluated across both markets"))
    kpis(items)

    section("System pipeline")
    steps = [("1", "Market data", "NSE bhavcopies · SPY option chains", False),
             ("2", "Surface builder", "Parity forwards · SVI smoothing · fixed grid", False),
             ("3", "Calibration engine", "GPU fits of eSSVI mixtures", False),
             ("4", "Surface VAE", "Encoder compresses each surface to z ∈ ℝ⁶", False),
             ("5", "Latent flow", "Flow matching: noise → latent code", False),
             ("6", "Exact decoder", "3 × eSSVI → shared price mixture", True),
             ("7", "Outputs", "Validator · benchmarks · risk engine", True)]
    cards = "<span class='arrow'>→</span>".join(
        f"<div class='step{' hot' if hot else ''}'><div class='num'>{num}</div><div class='name'>{name}</div><div class='text'>{text}</div></div>"
        for num, name, text, hot in steps)
    st.markdown(f"<div class='flow'>{cards}</div>", unsafe_allow_html=True)

    left, right = st.columns([1.3, 1])
    with left:
        section(f"Fidelity vs validity · {market}")
        frame = nifty if market == "NIFTY" else spy
        chart(frontier_figure(frame, 360))
        st.markdown("<div class='note'>Lower SWD = closer to the historical surface distribution; upper-left is best. "
                    "Hover a point for the model name.</div>", unsafe_allow_html=True)
    with right:
        section("Headline results")
        rows = []
        for label, f in (("NIFTY", nifty), ("SPY", spy)):
            o = ours(f)
            if o is None:
                continue
            others = f[(f["Model"] != data.EXACT3) & (f["Task"] != "Control")]
            best = others.loc[others["SWD"].idxmin()] if not others.empty else None
            rows.append({"Market": label, "Exact LFM ×3": f"{o['SWD']:.3f} · {o['Valid (%)']:.0f}% valid",
                         "Closest other model": best["Model"] if best is not None else "—",
                         "Its SWD · validity": f"{best['SWD']:.3f} · {best['Valid (%)']:.0f}% valid" if best is not None else "—"})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown("<div class='note'>On NIFTY the best penalised grid model is within the noise floor of Exact LFM ×3 but not fully "
                    "valid; on SPY the closest model is a conditional (next-day) diffusion model. Full tables on the Benchmarks page.</div>",
                    unsafe_allow_html=True)

    section("Engine modules")
    modules = [("Research Story", "Problem, prior work, the gap, our novelty and what changed relative to the base paper."),
               ("Live Pipeline", "Raw NSE quotes of any trading day → arbitrage-free surface → six numbers → brand-new surfaces, live."),
               ("Surface Generator", "Live inference: sample new surfaces from the trained flow and exact decoder."),
               ("Surface Explorer", "Browse generated surfaces, compare fits with market data, mix surfaces in price space."),
               ("Arbitrage Validator", "Run the static no-arbitrage battery on any model's samples or on market data."),
               ("Model Architecture", "Exact LFM internals, the exact decoder, decoder capacity and ablations."),
               ("Base-Paper Results", "Every model of Ning et al. (2023) on its own held-out protocol, with confidence intervals."),
               ("Benchmarks", "Leaderboard against penalty-based grid generators and structural baselines."),
               ("Risk Engine", "VaR / ES backtests of four option books with Kupiec coverage tests.")]
    for row in (modules[:3], modules[3:6], modules[6:]):
        for col, (name, text) in zip(st.columns(3), row):
            with col:
                st.markdown(f"<div class='module'><div class='name'>{name}</div><div class='text'>{text}</div></div>", unsafe_allow_html=True)
                st.button(f"Open {name}", key=f"open_{name}", on_click=st.session_state.update, kwargs={"page": name},
                          icon=":material/arrow_forward:", type="tertiary")


def frontier_figure(frame, height):
    frame = frame[frame["Task"] != "Control"].dropna(subset=["SWD", "Valid (%)"])
    fig = go.Figure()
    floor = None
    rows = frame[frame["Model"] != data.EXACT3]
    fig.add_trace(go.Scatter(x=rows["SWD"], y=rows["Valid (%)"], mode="markers", name="Other models",
                             marker=dict(size=11, color=MUTED, line=dict(color="#9ca3af", width=1)),
                             text=rows["Model"], customdata=rows["Task"],
                             hovertemplate="<b>%{text}</b><br>%{customdata}<br>SWD %{x:.3f}<br>valid %{y:.1f}%<extra></extra>"))
    ours = frame[frame["Model"] == data.EXACT3]
    if not ours.empty:
        fig.add_trace(go.Scatter(x=ours["SWD"], y=ours["Valid (%)"], mode="markers", name="Exact LFM ×3",
                                 marker=dict(size=15, color=ACCENT, line=dict(color="#0b0f19", width=2)),
                                 hovertemplate="<b>Exact LFM ×3</b><br>SWD %{x:.3f}<br>valid %{y:.1f}%<extra></extra>"))
        fig.add_annotation(x=ours["SWD"].iloc[0], y=ours["Valid (%)"].iloc[0], text="<b>Exact LFM ×3</b>", showarrow=True,
                           arrowcolor=ACCENT, ax=60, ay=-34, font=dict(color=INK, size=12))
    if not rows.empty:
        best = rows.loc[rows["SWD"].idxmin()]
        fig.add_annotation(x=best["SWD"], y=best["Valid (%)"], text=best["Model"], showarrow=True, arrowcolor=INK3,
                           ax=70, ay=40, font=dict(color=INK2, size=11))
    fig.update_layout(xaxis_title="SWD (vol points) ↓", yaxis_title="Whole-surface validity (%) ↑", yaxis_range=[-6, 118])
    return style(fig, height)


def page_generator(market):
    head("Surface Generator", f"Sample brand-new {market} surfaces from the trained flow and decode them through the exact eSSVI price mixture.")
    days, x = market_grid(market)
    device, device_name, _ = compute_device()
    left, right = st.columns([1, 2.6])
    with left:
        with st.container(border=True):
            st.markdown("**Generation settings**")
            with st.form("fresh_generation", border=False):
                mix = st.selectbox("Mixture components (M)", [3, 2, 1], key="fresh_mix", help="Number of eSSVI price surfaces in the decoder mixture")
                n = st.selectbox("Surfaces to generate", [8, 16, 32, 64, 128], index=2, key="fresh_n")
                seed = st.number_input("Random seed", 0, 2**31 - 1, 7, key="fresh_seed")
                steps = st.select_slider("ODE solver steps (Heun)", [16, 32, 64], value=32, key="fresh_steps")
                options = ["cuda", "cpu"] if device == "cuda" else ["cpu"]
                dev = st.selectbox("Compute device", options, key="fresh_device", format_func=lambda d: f"GPU · {device_name}" if d == "cuda" else "CPU")
                run = st.form_submit_button("Generate new surfaces", type="primary", icon=":material/auto_awesome:", width="stretch")
        st.markdown(f"<div class='note'>Grid: {len(days)} maturities × {len(x)} strikes · latent dimension 6.</div>", unsafe_allow_html=True)
    if run:
        started = time.perf_counter()
        try:
            with st.spinner("Integrating the latent flow and pricing through the eSSVI mixture…"):
                bank, checkpoint = data.sample_exact(ROOT, market, mix, n, seed, steps, dev)
            seconds = time.perf_counter() - started
            st.session_state[f"fresh_{market}"] = {"iv": bank, "seed": seed, "steps": steps, "device": dev, "seconds": seconds,
                                                   "mix": mix, "rates": validity_rates(bank, days, x, market)}
        except (FileNotFoundError, ValueError, RuntimeError) as exc:
            right.error(f"Generation failed: {exc}")
            return
    if not run and f"fresh_{market}" not in st.session_state:
        # First visit: run one batch with the default settings so the page opens on live output.
        try:
            started = time.perf_counter()
            bank, _ = data.sample_exact(ROOT, market, mix, n, seed, steps, dev)
            st.session_state[f"fresh_{market}"] = {"iv": bank, "seed": seed, "steps": steps, "device": dev, "mix": mix,
                                                   "seconds": time.perf_counter() - started, "rates": validity_rates(bank, days, x, market)}
        except (FileNotFoundError, ValueError, RuntimeError):
            pass
    batch = st.session_state.get(f"fresh_{market}")
    with right:
        if batch is None:
            st.info("Choose settings and press **Generate new surfaces**. Each run draws Gaussian noise, integrates the learned "
                    "latent flow and decodes every code through the arbitrage-free eSSVI mixture.", icon=":material/auto_awesome:")
            return
        bank = batch["iv"]
        st.success(f"Generated {len(bank)} surfaces in {batch['seconds']:.2f}s on {batch['device'].upper()} · "
                   f"M={batch['mix']} · seed {batch['seed']} · {batch['steps']} solver steps", icon=":material/check_circle:")
        valid = batch["rates"]["All constraints"]
        it, ia = atm_1m(days, x, market)
        atm = bank[:, it, ia]
        kpis([("Surfaces", f"{len(bank)}", "this batch"),
              ("Latency", f"{1000 * batch['seconds'] / len(bank):.0f} <small>ms / surface</small>", f"{batch['seconds']:.2f}s total incl. model load"),
              ("Batch validity", f"{valid:.0f}%", "all static constraints, every node", valid == 100),
              (f"ATM {days[it]:g}-day IV range", f"{pct(np.nanmin(atm))} – {pct(np.nanmax(atm))}", "spread of generated market regimes")])
    index = st.slider("Surface in batch", 0, len(bank) - 1, 0, key=f"fresh_index_{market}_{len(bank)}")
    iv = bank[index]
    section("Static no-arbitrage checks · displayed surface")
    check_cards(data.grid_check(iv, days, x, market))
    surface_figures(iv, days, x, market, "gen")
    c1, c2, _ = st.columns([1, 1, 2])
    with c1:
        st.download_button("Download batch (NPZ)", data.npz_bytes(iv=bank, tenor_days=days, x_grid=x, seed=batch["seed"], steps=batch["steps"],
                           market=market, mixture=batch["mix"]), f"surfaces_{market}_seed{batch['seed']}.npz", "application/octet-stream",
                           icon=":material/download:")
    with c2:
        st.download_button("Download surface (CSV)", pd.DataFrame(iv, index=days, columns=x).to_csv().encode(),
                           f"surface_{market}_{index}.csv", "text/csv", icon=":material/download:")


def page_explorer(market):
    head("Surface Explorer", "Inspect generated surfaces from every model, compare calibrated fits with market data, and mix surfaces in price space.")
    days, x = market_grid(market)
    mode = st.radio("Source", ["Model samples", "Market vs fitted", "Price-space mixture"], horizontal=True, key="surface_source")
    sources = data.sample_sources(ROOT, market)
    observed_iv, name = None, "Market"
    if mode in ("Model samples", "Price-space mixture"):
        if not sources:
            st.warning("No sample banks are installed for this market.")
            return
        c1, c2 = st.columns([1.2, 2])
        label = c1.selectbox("Model", list(sources), key="stored_model")
        bank = arrays(sources[label])["iv"]
        first = c2.slider("Sample", 0, len(bank) - 1, 0, key=f"sample_index_{market}_{label}")
        iv = bank[first]
        if mode == "Price-space mixture":
            c3, c4 = st.columns([2, 1.2])
            second = c3.slider("Second sample", 0, len(bank) - 1, min(137, len(bank) - 1), key=f"second_index_{market}_{label}")
            weight = c4.slider("Weight on first sample", 0., 1., .5, .05, key="blend_weight")
            iv = data.price_blend(bank[first], bank[second], weight, days, x, market)
            st.markdown("<div class='note'>Option prices of the two surfaces are mixed with one common weight at every strike and "
                        "maturity, then converted back to implied volatility. If both inputs are arbitrage-free, so is the mixture.</div>",
                        unsafe_allow_html=True)
    else:
        c1, c2 = st.columns([1, 2.2])
        mix = c1.selectbox("Decoder", [3, 2, 1], format_func=lambda m: f"eSSVI ×{m}", key="fitted_mix")
        fit_path = data.grid_paths(ROOT, market, mix)
        if not fit_path.exists():
            st.warning("Calibration for this decoder is not installed.")
            return
        fit = arrays(fit_path)
        dates = [str(d)[:10] for d in fit["dates"]]
        day = c2.select_slider("Trading date", list(range(len(dates))), value=len(dates) - 1, format_func=lambda i: dates[i], key=f"fit_date_{market}")
        observed_iv, iv, name = fit["iv_mkt"][day], fit["iv_fit"][day], "Market quotes"
        finite = np.isfinite(observed_iv) & np.isfinite(iv)
        rmse = 100 * np.sqrt(np.mean((observed_iv[finite] - iv[finite]) ** 2)) if finite.any() else np.nan
        it, ia = atm_1m(days, x, market)
        kpis([("Date", dates[day], "calibration panel"), ("Fit error (RMSE)", f"{rmse:.2f} <small>vol pts</small>", f"eSSVI ×{mix} vs market grid"),
              ("Observed nodes", f"{int(np.isfinite(observed_iv).sum())} <small>/ {observed_iv.size}</small>", "grid points with quotes"),
              (f"ATM {days[it]:g}-day IV", pct(observed_iv[it, ia]), "market level on this date")])
    section("Static no-arbitrage checks")
    check_cards(data.grid_check(iv, days, x, market))
    surface_figures(iv, days, x, market, "exp", observed_iv, name)
    st.download_button("Download displayed surface (CSV)", pd.DataFrame(iv, index=days, columns=x).to_csv().encode(),
                       f"surface_{market}.csv", "text/csv", icon=":material/download:")


def page_validator(market):
    head("Arbitrage Validator", "Run the static no-arbitrage battery on generated surfaces from any model, or on observed market grids.")
    st.markdown("".join(["<div class='checks'>"] + [f"<div class='check'><div class='name'>{CHECKS[k]}</div><div class='hint'>{CHECK_HELP[k]}</div></div>"
                                                     for k in CHECKS] + ["</div>"]), unsafe_allow_html=True)
    days, x = market_grid(market)
    sources = data.sample_sources(ROOT, market)
    options = list(sources) + ["Observed market grids"]
    with st.container(border=True):
        c1, c2, c3, c4 = st.columns([3, 1, 1, 1])
        chosen = c1.multiselect("Sources", options, default=options, key="val_models")
        count = c2.selectbox("Surfaces per source", [100, 500, 1000, 2000], index=3, key="val_n")
        tol = c3.selectbox("Tolerance", [1e-7, 1e-9, 1e-5], format_func=lambda a: f"{a:g}", key="grid_tol")
        c4.markdown("<div style='height:1.75rem'></div>", unsafe_allow_html=True)
        run = c4.button("Run validation", type="primary", key="batch_check", icon=":material/play_arrow:", width="stretch")
    if run or f"validation_{market}" not in st.session_state:
        rows = []
        started = time.perf_counter()
        with st.spinner("Checking bounds, call spreads, butterflies and calendars on every node…"):
            for label in chosen:
                if label == "Observed market grids":
                    bank = observed(market, data.grid_paths(ROOT, market).stat().st_mtime_ns)[0]
                else:
                    bank = arrays(sources[label])["iv"]
                bank = bank[:count]
                rows.append({"Source": label, "Surfaces": len(bank), **validity_rates(bank, days, x, market, tol)})
        runs = st.session_state.get(f"validation_{market}", {}).get("run", 0) + 1
        st.session_state[f"validation_{market}"] = {"rows": rows, "tol": tol, "run": runs, "seconds": time.perf_counter() - started,
                                                    "at": time.strftime("%H:%M:%S")}
        if run:
            st.toast(f"Validation run {runs} finished", icon=":material/verified:")
    result = st.session_state.get(f"validation_{market}")
    if not result:
        st.info("Select sources and press **Run validation**. Every surface is converted to call prices and checked at every grid node.",
                icon=":material/verified:")
        return
    frame = pd.DataFrame(result["rows"])
    if frame.empty:
        st.warning("No sources selected.")
        return
    frame = frame.sort_values("All constraints", ascending=False)
    st.success(f"Run {result['run']} at {result['at']}: {int(frame['Surfaces'].sum()):,} surfaces checked in {result['seconds']:.2f}s "
               f"at tolerance {result['tol']:g}.", icon=":material/verified:")
    pct = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=100, format="%.1f%%") for c in CHECKS.values()}
    st.dataframe(frame, hide_index=True, width="stretch", column_config=pct, height=38 * (len(frame) + 1) + 4)
    colours = [ACCENT if s.startswith("Exact LFM") else (CONTROL if s.startswith("Observed") else MUTED) for s in frame["Source"]]
    fig = go.Figure(go.Bar(y=frame["Source"], x=frame["All constraints"], orientation="h",
                           marker=dict(color=colours, cornerradius=4, pattern=dict(shape=["/" if s.startswith("Observed") else "" for s in frame["Source"]])),
                           text=[f"{v:.1f}%" for v in frame["All constraints"]], textposition="outside", textfont=dict(color=INK2),
                           hovertemplate="%{y}<br>%{x:.2f}% of surfaces fully valid<extra></extra>"))
    fig.update_layout(xaxis=dict(title="Surfaces passing every constraint (%)", range=[0, 112]), yaxis=dict(autorange="reversed"))
    chart(style(fig, 70 + 44 * len(frame), "Whole-surface validity", legend=False))
    st.markdown(f"<div class='note'>Tolerance {result['tol']:g}. A surface counts as valid only if every grid node passes every "
                f"condition. Hatched bar: observed market data, shown for reference (quote noise and asynchronous closes create violations).</div>",
                unsafe_allow_html=True)
    csv_button(frame, f"{market}_validation.csv", "Download results (CSV)")


def page_benchmarks(market):
    head("Benchmarks", f"Distributional fidelity and validity of every generator against the historical {market} surface distribution.")
    frame, missing = benchmark(market, BENCH_SIGNATURE)
    if frame.empty:
        st.warning("No benchmark results are installed.")
        return
    models = st.multiselect("Models", frame["Model"].tolist(), default=frame["Model"].tolist(), key=f"bench_models_{market}")
    selected = frame[frame["Model"].isin(models)].copy()
    if selected.empty:
        st.info("Select at least one model.")
        return
    ours = frame[frame["Model"] == data.EXACT3]
    rivals = frame[(frame["Model"] != data.EXACT3) & (frame["Task"] != "Control") & frame["Model"].str.match(r"^(?!Exact LFM)")]
    control = frame[frame["Task"] == "Control"]
    if not ours.empty and not rivals.empty:
        o = ours.iloc[0]
        best = rivals.loc[rivals["SWD"].idxmin()]
        valid_rivals = rivals[rivals["Valid (%)"] >= 99.99]
        kpis([("Exact LFM ×3 · SWD", f"{o['SWD']:.3f} <small>± {o['SWD SD']:.3f}</small>", "mean ± SD over 3 trainings", True),
              ("Best other model · SWD", f"{best['SWD']:.3f}", f"{best['Model']} · {best['Valid (%)']:.1f}% valid"),
              ("Best other 100%-valid · SWD", f"{valid_rivals['SWD'].min():.3f}" if not valid_rivals.empty else "—",
               valid_rivals.loc[valid_rivals['SWD'].idxmin(), 'Model'] if not valid_rivals.empty else "no other model is fully valid"),
              ("Noise floor · SWD", f"{control.iloc[0]['SWD']:.3f}" if not control.empty else "—", "real data resampled against itself")])

    section("Leaderboard")
    cols = ["Model", "Task", "SWD", "SWD SD", "W1", "MMD ×1,000", "Q01", "Q99", "W1_level", "W1_term", "W1_skew", "W1_curvature", "Valid (%)"]
    selected[cols[2:]] = selected[cols[2:]].apply(pd.to_numeric, errors="coerce")
    cols = cols[:2] + [c for c in cols[2:] if selected[c].notna().any()]
    board = selected[cols].sort_values(["Task", "SWD"], key=lambda s: s.map({"Control": 1}).fillna(0) if s.name == "Task" else s).reset_index(drop=True)
    best_cols = [c for c in ("SWD", "W1", "MMD ×1,000", "Q01", "Q99", "W1_level", "W1_term", "W1_skew", "W1_curvature") if c in cols]
    real = board[board["Task"] != "Control"]

    def highlight(row):
        base = "background-color: rgba(57,135,229,.20); font-weight: 700;" if row["Model"] == data.EXACT3 else ""
        return [base + ("color: #4ade80;" if c in best_cols and len(real) and row["Task"] != "Control" and row[c] == real[c].min() else "") for c in row.index]

    fmt = {c: "{:.3f}" for c in cols[2:] if c != "Valid (%)"}
    board["Valid (%)"] = ["—" if pd.isna(v) else f"{v:.1f}%" for v in board["Valid (%)"]]
    st.dataframe(board.style.apply(highlight, axis=1).format(fmt, na_rep="—"), hide_index=True, width="stretch",
                 height=36 * (len(board) + 1) + 4)
    st.markdown("<div class='note'>All distances in volatility points (lower is better); MMD ×1,000. Green = best per column among generators. "
                "Highlighted row = our model. SD for Exact LFM ×3 is across three independent trainings; for other rows, across sampling seeds."
                "</div>", unsafe_allow_html=True)
    csv_button(selected, f"{market}_benchmarks.csv", "Download full table (CSV)")

    left, right = st.columns([1.25, 1])
    with left:
        metric = st.selectbox("Comparison metric", [m for m in ("SWD", "W1", "MMD ×1,000", "Q01", "Q99", "Valid (%)") if m in cols], key="bench_metric")
        higher = metric == "Valid (%)"
        plot = selected.dropna(subset=[metric]).sort_values(metric, ascending=not higher)
        colours = [ACCENT if m == data.EXACT3 else (CONTROL if t == "Control" else MUTED) for m, t in zip(plot["Model"], plot["Task"])]
        error = plot.get(metric + " SD") if metric in ("SWD", "W1") else None
        fig = go.Figure(go.Bar(y=plot["Model"], x=plot[metric], orientation="h",
                               marker=dict(color=colours, cornerradius=4, pattern=dict(shape=["/" if t == "Control" else "" for t in plot["Task"]])),
                               error_x=dict(type="data", array=error, color="#9ca3af", thickness=1.2) if error is not None else None,
                               customdata=plot["Task"], hovertemplate="<b>%{y}</b><br>%{customdata}<br>" + metric + " %{x:.3f}<extra></extra>"))
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis_title=metric + (" ↑ higher is better" if higher else " ↓ lower is better"))
        chart(style(fig, 80 + 34 * len(plot), f"{metric} by model", legend=False))
    with right:
        st.markdown("<div style='height:4.6rem'></div>", unsafe_allow_html=True)
        chart(frontier_figure(selected, 420))

    section("Surface-shape fidelity")
    shapes = ["W1_level", "W1_term", "W1_skew", "W1_curvature"]
    plot = selected[selected["Task"] != "Control"].dropna(subset=shapes).sort_values("SWD")
    fig = make_subplots(rows=1, cols=4, shared_yaxes=True, horizontal_spacing=.03,
                        subplot_titles=["ATM level", "Term structure", "Skew", "Curvature"])
    colours = [ACCENT if m == data.EXACT3 else MUTED for m in plot["Model"]]
    for i, s in enumerate(shapes, 1):
        fig.add_trace(go.Bar(y=plot["Model"], x=plot[s], orientation="h", marker=dict(color=colours, cornerradius=3), showlegend=False,
                             hovertemplate="<b>%{y}</b><br>" + s + " %{x:.3f}<extra></extra>"), row=1, col=i)
    fig.update_yaxes(autorange="reversed")
    fig.update_annotations(font=dict(color=INK, size=12))
    chart(style(fig, 90 + 32 * len(plot), legend=False))
    st.markdown("<div class='note'>Wasserstein distance between real and generated distributions of each shape factor: ATM level, "
                "long-minus-short ATM (term), put-minus-call wing (skew), wings-minus-ATM (curvature). Lower is better.</div>", unsafe_allow_html=True)

    if market == "SPY":
        st.info("Baselines were run from each method's public code, adapted to this SPY dataset. Validity uses one strict whole-surface "
                "battery (tolerance 1e-7 over 512 nodes); the observed SPY cube passes 16.6% at that tolerance and 94.5% at 1e-4, while baselines stay near 0% even at 1e-3. Conditional models (DDPM, ASD, VolGAN) "
                "generate next-day surfaces from the previous day, a different task from unconditional generation.", icon=":material/info:")
        path = ROOT / "results/spy/reference_eval.json"
        if path.exists():
            with st.expander("Reference sensitivity: persistence control and fitted-surface reference"):
                rows = [{"Model": label, "SWD vs real": data.mean_sd(r["vs_real_SWD"])[0], "SWD vs eSSVI projection": data.mean_sd(r["vs_projection_SWD"])[0],
                         "Valid (%)": r["discrete_all"]} for label, r in data.read_json(path).items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption("Equal sample sizes (n = 2,000). Persistence repeats the previous day's surface; it scores close to the best models, "
                           "showing how much one-step conditional metrics reward staying near the input.")
    with st.expander("Metric glossary"):
        st.markdown("""
| Metric | What it measures |
|---|---|
| **SWD** ↓ | Sliced Wasserstein distance: mean 1-D Wasserstein distance over 300 random projections of whole surfaces (joint shape). |
| **W1** ↓ | Wasserstein distance between pooled IV values (overall volatility level). |
| **MMD** ↓ | RBF-kernel maximum mean discrepancy between real and generated surfaces (×1,000). |
| **Q01 / Q99** ↓ | Mean node-wise error of the 1% / 99% quantile surfaces (calm and stressed regimes). |
| **Shape W1** ↓ | Distance between distributions of level, term structure, skew and curvature. |
| **Valid** ↑ | Share of surfaces passing every static no-arbitrage condition at every node. |
| **Noise floor** | Score of real data resampled against itself: the best achievable with finite samples. |
""")


def page_architecture(market):
    head("Model Architecture", "Exact Latent Flow Matching: a surface VAE whose decoder is an arbitrage-free pricing map, with flow matching in latent space.")
    def node(kind, title, sub=""):
        return f"<div class='nd {kind}'><div class='t'>{title}</div><div class='s'>{sub}</div></div>"
    arrow = "<div class='ar'>→</div>"
    train = [node("data", "Market surface σ", "6×9 NIFTY · 16×32 SPY"), node("learn", "Encoder", "MLP 256 · 128 · 64"),
             node("data", "Code z ∈ ℝ⁶", "six numbers per day"), node("learn", "Decoder network", "z → u (56 / 146 numbers)"),
             node("exact", "Exact decoder Σ(u)", "3 × eSSVI price mixture"), node("data", "Rebuilt surface σ̂", "loss ‖σ̂ − σ‖² + β·KL")]
    gen = [node("data", "Noise x₀ ~ N(0, I)", "six random numbers"), node("learn", "Flow matching ODE", "v(x, t [| VIX]) · Heun steps"),
           node("data", "New code z ∈ ℝ⁶", "lands on the data cloud"), node("learn", "Decoder network", "same weights"),
           node("exact", "Exact decoder Σ(u)", "same mathematics"), node("out", "New surface", "always arbitrage-free")]
    links = ["", "", "", "", "<div class='lk'>↙ codes of real days train the flow</div>", "", "<div class='lk'>⇅ shared weights</div>", "",
             "<div class='lk'>⇅ same exact decoder</div>", "", ""]
    row = lambda cells: "".join(c + (arrow if i < len(cells) - 1 else "") for i, c in enumerate(cells))
    st.markdown("<div class='legend'><span class='chip data'>Data</span><span class='chip learn'>Learned neural network</span>"
                "<span class='chip exact'>Exact decoder: pure mathematics, no learned weights</span></div>"
                "<div class='archlbl'>Training · T1</div>"
                f"<div class='arch'>{row(train)}</div><div class='arch links'>{''.join(f'<div>{l}</div>' for l in links)}</div>"
                "<div class='archlbl'>Generation · T2 → G1 → G2</div>"
                f"<div class='arch'>{row(gen)}</div>", unsafe_allow_html=True)
    st.markdown("<div class='note'>Both rows end in the same exact decoder, so every surface the model can ever output, during training "
                "or generation, is arbitrage-free.</div>", unsafe_allow_html=True)
    with st.expander("Inside the exact decoder Σ(u)", expanded=True):
        stack = lambda kind, items: "<div class='stack'>" + "".join(node(kind, t, s_) for t, s_ in items) + "</div>"
        st.markdown("<div class='dec'>"
                    + node("data", "u ∈ ℝ⁵⁶", "from decoder network") + arrow
                    + node("exact", "Safety locks", "ρ = 0.999·tanh(·)<br>θ rising via exp(·)<br>ψ via sigmoid(·) in Mingone bounds") + arrow
                    + stack("exact", [(f"eSSVI surface {m}", "arbitrage-free for any input") for m in (1, 2, 3)])
                    + "<div class='ar'>→<div class='al'>Black</div></div>"
                    + stack("data", [(f"Call prices c{m}", "") for m in ("₁", "₂", "₃")]) + arrow
                    + "<div class='stack'>" + node("exact", "Σ ωₘ cₘ", "price-space mixture")
                    + node("exact", "ω = softmax(·)", "one weight vector shared by every strike and maturity") + "</div>" + arrow
                    + node("exact", "IV inversion", "prices → volatilities") + arrow
                    + node("out", "σ(k, T)", "arbitrage-free surface") + "</div>", unsafe_allow_html=True)
        st.caption("Each component is a global eSSVI surface, free of butterfly and calendar arbitrage for any parameter value "
                   "(Mingone 2022). The rules are linear in call prices, so a convex mixture with one weight vector for the whole "
                   "surface keeps them. Mixing implied volatilities instead would not.")
    path = data.exact_checkpoint(ROOT, market, 3)
    if path.exists():
        info = checkpoint_summary(str(path), path.stat().st_mtime_ns)
        cfg = info["config"]
        kpis([("Latent dimension", f"{cfg['latent']}", "surface compressed to 6 numbers"),
              ("Decoder parameters", f"{info['decoder_dim']}", f"{cfg['mix']} eSSVI components + mixture weights"),
              ("VAE weights", f"{info['vae_params'] / 1e3:.0f}k", f"{cfg['epochs']:,} epochs"),
              ("Flow weights", f"{info['flow_params'] / 1e6:.1f}M", f"{cfg['fm_hidden']}×{cfg['fm_depth']} residual MLP · {cfg['fm_steps']:,} steps")])
    st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**1 · eSSVI component**")
            st.latex(r"\small w(k)=\tfrac{\theta}{2}\big(1+\rho\varphi k+\sqrt{(\varphi k+\rho)^2+1-\rho^2}\big)")
            st.caption("Level θ, skew ρ and curvature φ per maturity. Unconstrained network outputs are mapped into Mingone's global "
                       "admissible set, so every component is free of butterfly and calendar arbitrage.")
    with c2:
        with st.container(border=True):
            st.markdown("**2 · Price-space mixture**")
            st.latex(r"c(K,T)=\textstyle\sum_{m}\omega_m\,c_m(K,T),\ \ \omega\in\Delta_M")
            st.caption("Static no-arbitrage conditions are linear inequalities in call prices, so a convex mixture (ω ≥ 0, Σω = 1) with "
                       "weights shared across all strikes and maturities preserves them while adding expressiveness.")
    with c3:
        with st.container(border=True):
            st.markdown("**3 · Latent flow matching**")
            st.latex(r"\mathcal L=\mathbb E\,\big\|v_\eta(x_s,s)-(x_1-x_0)\big\|^2")
            st.caption("With x_s = (1−s)·x₀ + s·x₁, a velocity field transports Gaussian noise to the latent codes; sampling integrates "
                       "the ODE with Heun steps. Generation quality affects realism only, never validity.")

    section(f"Decoder capacity · {market}")
    fit, abl = family_fit(), data.ablation_table(ROOT, market)
    left, right = st.columns(2)
    with left:
        if not fit.empty:
            colours = [ACCENT if k == "ESSVIx3" else ("#5b8fd0" if g == "Ours" else MUTED) for k, g in zip(fit["Key"], fit["Group"])]
            short = [f.replace("Double-exponential JD (Kou)", "Kou JD").replace("Gaussian-mixture JD", "GM JD").replace("CTMC regime switching", "CTMC")
                     .replace(" mixture", "").replace("Global eSSVI", "eSSVI ×1").replace("CGMY / KoBoL", "CGMY") for f in fit["Family"]]
            values = fit[f"{market} RMSE"]
            fig = go.Figure(go.Bar(x=short, y=values, marker=dict(color=colours, cornerradius=4),
                                   text=[f"{v:.2f}" for v in values], textposition="outside", textfont=dict(color=INK2),
                                   customdata=fit["Group"], hovertemplate="%{x} (%{customdata})<br>RMSE %{y:.3f} vol pts<extra></extra>"))
            fig.add_vrect(x0=-.5, x1=3.5, fillcolor="rgba(255,255,255,.04)", line_width=0, annotation_text="base paper",
                          annotation_position="top left", annotation_font_color=INK3)
            fig.update_layout(yaxis_title="Panel fit RMSE, all days (vol points) ↓", yaxis_range=[0, values.max() * 1.25])
            chart(style(fig, 360, "Calibration error by decoder family", legend=False))
    with right:
        if not abl.empty:
            abl = abl.copy()
            abl["Configuration"] = [f"M={m} · z={z}" for m, z in zip(abl["Components M"], abl["Latent z"])]
            fig = go.Figure(go.Bar(x=abl["Configuration"], y=abl["SWD"], marker=dict(color=[ACCENT if (m, z) == (3, 6) else MUTED for m, z in
                                   zip(abl["Components M"], abl["Latent z"])], cornerradius=4), text=[f"{v:.3f}" for v in abl["SWD"]],
                                   textposition="outside", textfont=dict(color=INK2), customdata=abl["Reconstruction RMSE"],
                                   hovertemplate="%{x}<br>SWD %{y:.3f}<br>reconstruction RMSE %{customdata:.3f}<extra></extra>"))
            fig.update_layout(yaxis_title="Generation SWD ↓", yaxis_range=[0, abl["SWD"].max() * 1.2])
            chart(style(fig, 360, "Ablation: mixture size M and latent size z", legend=False))
    if not abl.empty:
        st.dataframe(abl[["Configuration", "Reconstruction RMSE", "SWD"]], hide_index=True, width="stretch",
                     column_config={"Reconstruction RMSE": st.column_config.NumberColumn(format="%.3f"), "SWD": st.column_config.NumberColumn(format="%.3f")})
        st.markdown("<div class='note'>Mixture size is the main driver of fidelity; latent size has a smaller effect. "
                    "Ablation rows are single trainings.</div>", unsafe_allow_html=True)
    with st.expander("Conditional generator used by the Risk Engine"):
        st.latex(r"(r_{t+1},\,\Delta z_{t+1})\sim \text{CFM}\big(\cdot \mid z_t,\ r_t,\ RV^{5}_t,\ RV^{22}_t,\ VIX_t\ [,\ \mathrm{GRU}(\text{21-day history})]\big)")
        st.caption("Given today's latent code and market state, a conditional flow samples tomorrow's index return and latent increment; "
                   "the exact decoder turns each scenario into a surface for repricing option books. An optional 21-day GRU encodes recent history.")


# --------------------------------------------------------------------------- research story

def card(title, text, tag=None, hot=False):
    tag_html = f"<div class='tag'>{tag}</div>" if tag else ""
    return (f"<div class='story{' hot' if hot else ''}'>{tag_html}<div class='name'>{title}</div>"
            f"<div class='text'>{text}</div></div>")


def cards(items, per_row=3):
    for start in range(0, len(items), per_row):
        row = items[start:start + per_row]
        for col, item in zip(st.columns(per_row), row):
            col.markdown(card(*item), unsafe_allow_html=True)


def black_call(F, K, sigma, tau):
    kap = np.asarray(K, float) / F
    return F * (black_otm(kap, np.asarray(sigma, float) * np.sqrt(tau)) + np.maximum(1 - kap, 0))


def page_story(market):
    head("Research Story", "The problem, what earlier work achieved, the gap we addressed, and what is new in this project.")
    audit = data.read_json(ROOT / "data/processed/audit_NIFTY.json") if (ROOT / "data/processed/audit_NIFTY.json").exists() else {}
    t1, t2, t3, t4, t5 = st.tabs(["① The problem", "② Prior work", "③ Our approach & novelty", "④ Base paper vs ours",
                                  "⑤ Limitations & future work"])
    with t1:
        st.markdown("""<div class='hero'><div class='eyebrow'>Problem statement</div>
<div class='title' style='font-size:1.55rem'>Generate option volatility surfaces that are realistic <i>and</i> provably free of arbitrage</div>
<div class='text'>An <b>implied volatility surface</b> gives, for every strike and maturity, the volatility that reproduces an option's market
price in Black's formula. Banks and exchanges need many plausible surfaces for stress tests, risk limits and synthetic data. A surface
that looks plausible can still imply <b>static arbitrage</b>: prices that allow a risk-free profit. Such a surface is rejected by any
pricing engine. The goal: surfaces that are (1) exactly arbitrage-free, (2) as realistic as modern deep generators, (3) compared fairly
with the base paper on its own protocol, and (4) useful downstream for risk.</div></div>""", unsafe_allow_html=True)
        section("The four static no-arbitrage rules")
        st.markdown("".join(["<div class='checks'>"] + [f"<div class='check'><div class='name'>{CHECKS[k]}</div><div class='hint'>{CHECK_HELP[k]}</div></div>"
                                                         for k in CHECKS] + ["</div>"]), unsafe_allow_html=True)
        st.markdown("<div class='note'>All four rules are <b>linear inequalities in call prices</b>. That single fact is what makes "
                    "the price-space mixture decoder of this project exact.</div>", unsafe_allow_html=True)
        section("Why mixing prices keeps the rules: a live butterfly check")
        c1, c2, c3, c4 = st.columns(4)
        atm_a = c1.slider("Calm surface A · ATM vol (%)", 8., 30., 12., .5, key="bf_a") / 100
        atm_b = c2.slider("Stressed surface B · ATM vol (%)", 12., 60., 24., .5, key="bf_b") / 100
        weight = c3.slider("Weight on A", 0., 1., .7, .05, key="bf_w")
        days = c4.slider("Maturity (days)", 7, 182, 30, key="bf_t")
        F, tau, strikes = 24000., days / 365, np.array([23500., 24000., 24500.])
        smile = lambda atm, skew: atm + skew * np.log(strikes / F)
        pa, pb = black_call(F, strikes, smile(atm_a, -.35), tau), black_call(F, strikes, smile(atm_b, -.8), tau)
        pm = weight * pa + (1 - weight) * pb
        fly = lambda p: p[0] - 2 * p[1] + p[2]
        rows = [{"Surface": "A (calm)", **{f"Call K={k:,.0f}": v for k, v in zip(strikes, pa)}, "Butterfly C₁−2C₂+C₃": fly(pa)},
                {"Surface": "B (stressed)", **{f"Call K={k:,.0f}": v for k, v in zip(strikes, pb)}, "Butterfly C₁−2C₂+C₃": fly(pb)},
                {"Surface": f"{weight:.0%} A + {1 - weight:.0%} B (prices)", **{f"Call K={k:,.0f}": v for k, v in zip(strikes, pm)},
                 "Butterfly C₁−2C₂+C₃": fly(pm)}]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="₹%.1f") for c in rows[0] if c != "Surface"})
        st.markdown(f"<div class='note'>NIFTY forward 24,000; Black call prices. The mixture's butterfly "
                    f"{fly(pm):.2f} equals {weight:.2f} × {fly(pa):.2f} + {1 - weight:.2f} × {fly(pb):.2f}: a weighted average of "
                    "non-negative numbers is non-negative, for every weight. The same argument covers bounds, call spreads and calendars.</div>",
                    unsafe_allow_html=True)
        section("Real market data is not arbitrage-free either")
        raw_rate = audit.get("raw_slice_violation_rate", {}).get("any")
        grid_ok = audit.get("grid_battery_complete_days", {}).get("all")
        kpis([("Raw NIFTY expiry slices", pct(raw_rate), "violate at least one rule (non-synchronous closing prices)"),
              ("Smoothed NIFTY grids", pct(grid_ok), "of complete daily grids pass every rule"),
              ("Observed SPY surfaces", "16.6%", "pass the strict 512-node battery (94.5% at tolerance 1e-4)"),
              ("Data check vs India VIX", f"{audit.get('corr_vix_atm1M', np.nan):.3f}", "correlation of our 1M ATM vol with NSE's index")])
        st.markdown("<div class='note'>Generators trained on raw grids learn to copy these violations. An exact decoder cannot.</div>",
                    unsafe_allow_html=True)
    with t2:
        section("Two schools of surface generators")
        cards([("Grid generators", "VAEs, GANs, diffusion and latent flow matching treat the surface as an image. Realistic, but the network "
                "knows nothing about arbitrage, so a <b>penalty</b> only discourages violations on average. The best reports about 91% "
                "valid surfaces under its own tests: roughly 1 in 11 samples is unusable.", "Realistic · not guaranteed"),
               ("Structural generators (base paper)", "Ning, Jaimungal, Zhang & Bergeron (2023) generate the <b>parameters</b> of one "
                "stochastic market model and let it price the surface, so samples are valid by construction. But one model is stiff: "
                "fit error 0.57–2.62 vol points on NIFTY and SPY.", "Valid · less realistic"),
               ("The gap", "No method combined <b>exact validity</b> with the <b>fidelity of modern deep generators</b>. This project "
                "fills that corner: a deep latent generator whose decoder is an exact, expressive pricing map.", "Our target", True)])
        section("Literature timeline")
        lit = [("2014", "Gatheral & Jacquier · SSVI", "Arbitrage-free parametric surfaces and static no-arbitrage conditions", "Foundation", "Mathematical basis of our checks"),
               ("2019", "Hendriks & Martini · eSSVI", "SSVI with maturity-dependent correlation", "Foundation", "Component family of our decoder"),
               ("2021", "Zhang, Li & Zhang", "Predict surface features, reconstruct a constrained surface", "Constrained reconstruction", "Antecedent of features + constrained decoding"),
               ("2021–22", "Cohen, Reisinger & Wang", "Constrained neural-SDE price dynamics; option-book VaR", "Hard constraints", "Hard constraints and risk tests predate us"),
               ("2022", "Mingone · global eSSVI", "Global admissible parameterisation of the whole surface", "By construction", "Gives our 'safety locks' on every parameter"),
               ("2023", "Ning, Jaimungal, Zhang & Bergeron (base paper)", "β-VAE / CVAE over calibrated CTMC and Lévy model parameters", "By construction (structural)",
                "Our base paper: re-implemented in full; coarse fit; CTMC normalisation admits calendar arbitrage"),
               ("2024", "Vuletić & Cont · VolGAN", "Conditional GAN for joint return and surface; arbitrage penalty and reweighting", "Penalty (soft)", "Public-code SPY baseline"),
               ("2025", "Jin & Agarwal · DDPM", "History-conditioned diffusion with SNR-weighted arbitrage penalties", "Penalty (soft)", "Public-code SPY baseline"),
               ("2026", "Han et al. · ASD", "Transformer diffusion with LoRA arbitrage refinement", "Penalty (soft)", "SPY baseline"),
               ("2026", "Brooks et al. · latent flow matching", "Penalised surface VAE + flow matching in latent space; 90.8% valid on SPX (own tests)",
                "Penalty (soft)", "Closest architecture: we keep VAE + latent flow, replace the decoder")]
        st.dataframe(pd.DataFrame(lit, columns=["Year", "Work", "Approach", "Validity", "Relation to this project"]), hide_index=True,
                     width="stretch", height=36 * (len(lit) + 1) + 4)
        st.markdown("<div class='note'>Years are publication or preprint years. Baselines were run from public code adapted to our SPY "
                    "cube; results on the Benchmarks page are not the original papers' own numbers.</div>", unsafe_allow_html=True)
    with t3:
        st.markdown("""<div class='hero'><div class='eyebrow'>Core idea · Exact Latent Flow Matching</div>
<div class='title' style='font-size:1.5rem'>Learn the shape with a neural network. Guarantee the rules with exact mathematics.</div>
<div class='text'>A network compresses each real surface into six numbers and a flow learns how to generate new codes. The last step is a
hand-built <b>exact decoder</b>: a convex mixture, in call-price space, of globally constrained eSSVI surfaces with weights shared across
every strike and maturity. Any six numbers decode to an arbitrage-free surface, so validity is a property of the decoder, not of training.
A poorly trained network gives a less realistic surface, never an illegal one.</div></div>""", unsafe_allow_html=True)
        section("Contributions")
        cards([("1 · Exact, expressive decoder", "Shared-weight price-space mixture of global eSSVI surfaces used as a generative decoder. "
                "Fit error 0.45 (NIFTY) / 0.38 (SPY) vol points vs 0.57–0.79 / 0.72–2.62 for every base-paper family.", "Novel integration", True),
               ("2 · Exact Latent Flow Matching", "Surface-trained VAE through the exact decoder + flow matching in a 6-D latent space. "
                "SWD 0.178 ± 0.004 (NIFTY), 0.159 ± 0.024 (SPY) with 100% static validity.", "Generator"),
               ("3 · NIFTY 50 surface dataset", f"Built from official NSE bhavcopies: {audit.get('n_days', 1909):,} trading days, "
                f"{audit.get('n_quotes', 689329):,} traded OTM quotes, 6 × 9 grid; tracks India VIX at "
                f"{audit.get('corr_vix_atm1M', .986):.3f}. Input arbitrage audited.", "New market"),
               ("4 · Full base-paper comparison", "All four model families, the β-VAE grid (96 networks per market), CTMC-CVAE and "
                "benchmarks re-implemented on the base paper's own protocol. SPY: W1 37.67 vs 65.49 for its best model.", "Fair evaluation"),
               ("5 · Calendar-arbitrage finding", "The base paper's CTMC per-maturity normalisation can create calendar arbitrage; "
                "confirmed with the authors' pricer and measured on 3.1% of fitted SPY days. Our decoder excludes it by construction.", "Analysis"),
               ("6 · Downstream risk test", "Daily VaR / ES for four NIFTY option books over 554 days with Kupiec coverage tests. "
                "Memoryless causal model accepted on 3 of 4 books at 99%; results reported as they came out.", "Application")])
        with st.expander("What we do not claim"):
            st.markdown("""
- eSSVI (Hendriks–Martini, Mingone) and the convexity of arbitrage-free prices are **known results**; the novelty is their integration as the exact decoder of a latent flow-matching generator.
- The guarantee holds at the **represented maturities**; between maturities an arbitrage-free interpolation is still needed.
- On NIFTY the best penalised grid model is within noise of our SWD (but not fully valid); on SPY a conditional DDPM is statistically tied on SWD.
- Unconditionally, no model (ours or the base paper's) beats the empirical training set on the regime-shifted test periods.
- The 21-day history risk model fails all four books; the risk window was also used during development (retrospective, not a fresh holdout).
""")
    with t4:
        section("What changed relative to Ning et al. (2023)")
        comp = [("Market data", "FX options (AUD, EUR, CAD vs USD), 2012–2019, 5 strikes × 8 maturities",
                 "NIFTY 50 (1,909 days, 6 × 9) built from NSE files + SPY (1,008 days, 16 × 32)"),
                ("Pricing map (decoder)", "One stochastic model: CTMC regime switching or a Lévy jump family",
                 "Convex mixture of 3 global eSSVI call-price surfaces with shared weights"),
                ("Fit to real surfaces (RMSE, vol pts)", "0.57–0.79 NIFTY · 0.72–2.62 SPY", "0.45 NIFTY · 0.38 SPY"),
                ("Calendar arbitrage", "CTMC per-maturity normalisation can violate it (3.1% of SPY days)", "Excluded by construction"),
                ("What the generator learns", "β-VAE / CVAE on daily calibrated parameters (noisy, non-identifiable)",
                 "VAE trained on surface error through the exact decoder, then flow matching on 6-D codes"),
                ("Model selection", "Best of 16 (β, latent) settings, picked on the test set", "One configuration fixed in advance"),
                ("Best conditional result (W1 to test set)", "SPY 65.49 · NIFTY 8.00 (CTMC-CVAE)", "SPY 37.67 · NIFTY 7.75 (Exact LFM + VIX)"),
                ("Downstream use", "Not evaluated", "VaR / ES backtests of four option books with Kupiec tests")]
        st.dataframe(pd.DataFrame(comp, columns=["Aspect", "Base paper (Ning et al. 2023)", "This project"]), hide_index=True,
                     width="stretch", height=36 * (len(comp) + 1) + 4)
        st.markdown("<div class='note'>Kept from the base paper: validity by construction through a pricing map. Full numbers and "
                    "confidence intervals are on the Base-Paper Results page.</div>", unsafe_allow_html=True)
        st.button("Open Base-Paper Results", key="story_to_bp", on_click=st.session_state.update, kwargs={"page": "Base-Paper Results"},
                  icon=":material/arrow_forward:", type="tertiary")
    with t5:
        cards([("Interpolation between maturities", "The guarantee is at the represented maturities. A proven arbitrage-free "
                "interpolation in maturity is future work.", "Limitation"),
               ("Regime shift in test periods", "Held-out periods differ from training regimes; unconditional models do not transfer. "
                "Conditioning on VIX is what closes the gap.", "Limitation"),
               ("Dynamics vs static validity", "Static validity and realism do not guarantee correct day-to-day risk; the history-"
                "conditioned risk model under-covers.", "Limitation"),
               ("SPY approximation", "SPY options are American and pay dividends; they are treated as European on a forward.", "Limitation"),
               ("Matched conditional baselines", "Retrain conditional grid generators on NIFTY and evaluate on an untouched test window.",
                "Future work", True),
               ("Richer conditioning", "Condition the flow on history, macro state or scenario labels for stress-testing.", "Future work", True)])


# --------------------------------------------------------------------------- live pipeline

@st.cache_resource(show_spinner=False)
def generator(market, mix=3):
    return data.load_generator(ROOT, market, mix, "cpu")


@st.cache_data(show_spinner=False)
def trading_dates():
    return data.pipeline_dates(ROOT)


@st.cache_data(show_spinner=False)
def latent_atlas(market):
    """Codes of every complete historical surface and a 2-D principal-component view of them."""
    vae, _, blob = generator(market)
    obs, dates = observed(market, data.grid_paths(ROOT, market).stat().st_mtime_ns)
    codes = data.encode_surfaces(vae, blob, obs)
    centre = codes.mean(0)
    _, s, vt = np.linalg.svd(codes - centre, full_matrices=False)
    return codes, dates, centre, vt[:2], (s[:2] ** 2).sum() / (s ** 2).sum()


@st.cache_data(show_spinner=False)
def regime_dates():
    """Latest day, the most stressed March-2020 day and the calmest 2023 day among complete grids."""
    dates = trading_dates()
    grid = arrays(data.grid_paths(ROOT, "NIFTY"))
    gd = grid["dates"].astype("datetime64[D]")
    it, ia = atm_1m(grid["tenor_days"], grid["x_grid"], "NIFTY")
    atm = pd.Series(grid["iv_mkt"][:, it, ia], index=pd.to_datetime(gd))
    atm = atm[atm.index.isin(pd.to_datetime(dates))].dropna()
    out = {"Latest": str(dates[-1])}
    covid = atm["2020-03"]
    if not covid.empty:
        out["COVID stress"] = str(covid.idxmax().date())
    calm = atm["2023"]
    if not calm.empty:
        out["Calm market"] = str(calm.idxmin().date())
    return out


def maturity_colours(n):
    from plotly.colors import sample_colorscale
    return sample_colorscale(BLUES, list(np.linspace(.3, 1, max(n, 2))))[:n]


def pipeline_strip(steps):
    cards_html = "<span class='arrow'>→</span>".join(
        f"<div class='step{' hot' if hot else ''}'><div class='num'>{num}</div><div class='name'>{name}</div><div class='text'>{text}</div></div>"
        for num, name, text, hot in steps)
    st.markdown(f"<div class='flow'>{cards_html}</div>", unsafe_allow_html=True)


def run_pipeline(day):
    started = time.perf_counter()
    out = data.build_day(ROOT, day)
    vae, fm, blob = generator("NIFTY")
    t = time.perf_counter()
    z = data.encode_surfaces(vae, blob, out["iv"])
    dec = data.exact_decode(vae, z)
    out["timings"]["Encode + exact decode"] = time.perf_counter() - t
    out.update(z=z, dec=dec, seconds=time.perf_counter() - started)
    return out


def page_pipeline(market):
    head("Live Pipeline", "One trading day of raw NSE option quotes → an arbitrage-free surface → six numbers → brand-new surfaces. "
         "Every step runs live with the project's own code and saved weights.")
    if market != "NIFTY":
        st.info("The live pipeline starts from public NSE bhavcopies, so it runs on NIFTY (SPY option chains are licensed data).",
                icon=":material/info:")
    dates = trading_dates()
    if not len(dates):
        st.warning("Raw NSE files or the processed NIFTY dataset are not installed.")
        return
    labels = [str(d) for d in dates]
    presets = regime_dates()
    if "pipe_date" not in st.session_state:
        st.session_state["pipe_date"] = presets["Latest"]
    with st.container(border=True):
        c1, c2 = st.columns([2.4, 1.6])
        with c1:
            st.select_slider("Trading date", labels, key="pipe_date")
        with c2:
            st.markdown("<div style='font-size:.875rem;margin-bottom:.35rem'>Jump to a market regime</div>", unsafe_allow_html=True)
            cols = st.columns(len(presets))
            for col, (name, value) in zip(cols, presets.items()):
                col.button(name, key=f"preset_{name}", on_click=st.session_state.update, kwargs={"pipe_date": value},
                           width="stretch")
        run = st.button("Run pipeline on this day", type="primary", key="pipe_run", icon=":material/play_arrow:")
    day = st.session_state["pipe_date"]
    state = st.session_state.get("pipe_result")
    if run or state is None or state["label"] != day:
        try:
            with st.spinner(f"Reading the NSE bhavcopy for {day}, fitting smiles and encoding the surface…"):
                state = {"label": day, **run_pipeline(day)}
            st.session_state["pipe_result"] = state
            st.session_state.pop("pipe_gen", None)
        except Exception as exc:  # noqa: BLE001 - shown to the user, page stays usable
            st.error(f"Pipeline failed for {day}: {exc}")
            return
    out, dec = state, state["dec"]
    days, x = out["tenor_days"], out["x_grid"]
    raw, quotes, fwd, slices = out["raw"], out["quotes"], out["forwards"], out["slices"]
    options = raw[raw["instrument"] == "OPT"]
    traded = options[(options["contracts"] > 0) & (options["close"] > 0)]
    rec = dec["iv"][0]
    rmse = 100 * np.sqrt(np.mean((rec - out["iv"]) ** 2))
    rec_ok = bool(data.grid_check(rec, days, x, "NIFTY")["all"].item())
    pipeline_strip([("1 · NSE BHAVCOPY", f"{len(raw):,} rows", f"{len(traded):,} traded options · {options['expiry'].nunique()} expiries", False),
                    ("2 · PUT-CALL PARITY", f"{len(fwd)} forwards", "F from C − P = D(F − K)", False),
                    ("3 · IMPLIED VOLS", f"{len(quotes):,} OTM quotes", "Black-76 inversion by bisection", False),
                    ("4 · SVI SMILES", f"{len(slices)} slices", f"median fit {100 * slices['rmse'].median():.2f} vol pts", False),
                    ("5 · MODEL GRID", f"{len(days)} × {len(x)} = {out['iv'].size}", "fixed maturities × moneyness", False),
                    ("6 · ENCODER", "6 numbers", "latent code z", True),
                    ("7 · EXACT DECODER", f"{rmse:.2f} vol pts", "100% arbitrage-free" if rec_ok else "check failed", True)])
    it, ia = atm_1m(days, x, "NIFTY")
    same = out["archived"] is not None and np.allclose(out["iv"], out["archived"], equal_nan=True, atol=1e-12)
    kpis([("Trading day", pd.Timestamp(day).strftime("%d %b %Y"), f"NIFTY 50 close {out['spot']:,.2f}"),
          ("1-month ATM vol", pct(out["iv"][it, ia]), "from the live-built grid"),
          ("Pipeline time", f"{state['seconds']:.2f}s", " · ".join(f"{k.split()[0]} {v:.2f}s" for k, v in out["timings"].items())),
          ("Reproducibility", "Identical" if same else "Differs", "live rebuild vs archived training dataset", same)])

    tabs = st.tabs(["① Raw exchange data", "② Forwards & implied vols", "③ SVI smoothing", "④ Model-ready grid",
                    "⑤ Encode → exact decode", "⑥ Generate new surfaces"])
    expiries = sorted(traded["expiry"].unique())
    exp_label = lambda e: f"{pd.Timestamp(e).strftime('%d %b %Y')} ({(pd.Timestamp(e) - pd.Timestamp(day)).days} days)"
    fitted_exp = list(slices["expiry"]) if not slices.empty else expiries
    with tabs[0]:
        left, right = st.columns([1.15, 1])
        with left:
            st.markdown(f"**NSE F&O bhavcopy · NIFTY · {day}**")
            show = options[["expiry", "strike", "opt_type", "open", "high", "low", "close", "contracts", "oi"]].sort_values(["expiry", "strike", "opt_type"])
            show = show.assign(expiry=show["expiry"].dt.strftime("%Y-%m-%d"))
            st.dataframe(show, hide_index=True, width="stretch", height=380,
                         column_config={"opt_type": "Type", "oi": st.column_config.NumberColumn("Open interest", format="%d"),
                                        "contracts": st.column_config.NumberColumn("Contracts", format="%d")})
            st.caption(f"{len(options):,} option rows ({len(traded):,} traded) and {int((raw['instrument'] == 'FUT').sum())} futures rows. "
                       "Contracts that did not trade carry stale theoretical closes and are removed.")
        with right:
            pick = st.selectbox("Expiry", fitted_exp, format_func=exp_label, key="pipe_raw_exp")
            g = traded[traded["expiry"] == pick]
            fig = go.Figure()
            for kind, colour, name in (("CE", ACCENT, "Calls"), ("PE", ORANGE, "Puts")):
                s = g[g["opt_type"] == kind].sort_values("strike")
                fig.add_trace(go.Scatter(x=s["strike"], y=s["close"], mode="markers+lines", name=name, line=dict(color=colour, width=1.5),
                                         marker=dict(size=np.clip(3 + np.log1p(s["contracts"]), 4, 14), color=colour),
                                         customdata=s["contracts"], hovertemplate="K %{x:,.0f}<br>close ₹%{y:,.2f}<br>%{customdata:,} contracts<extra></extra>"))
            fig.add_vline(x=out["spot"], line=dict(color=INK3, dash="dot"), annotation_text="spot", annotation_font_color=INK2)
            fig.update_layout(xaxis_title="Strike", yaxis_title="Closing price (₹)", yaxis_type="log")
            chart(style(fig, 400, "Traded option closes (marker size = volume)"))
    with tabs[1]:
        left, right = st.columns([1, 1.2])
        with left:
            st.markdown("**Forward and discount factor per expiry**")
            f = fwd.assign(expiry=fwd["expiry"].dt.strftime("%Y-%m-%d"))[["expiry", "days", "F", "D", "n_pairs"]]
            st.dataframe(f, hide_index=True, width="stretch", height=36 * (len(f) + 1) + 4,
                         column_config={"F": st.column_config.NumberColumn("Forward F", format="%.2f"),
                                        "D": st.column_config.NumberColumn("Discount D", format="%.5f"),
                                        "n_pairs": "Parity pairs", "days": "Days"})
            pick = st.selectbox("Parity detail for expiry", list(fwd["expiry"]), format_func=exp_label, key="pipe_par_exp")
            row = fwd[fwd["expiry"] == pick].iloc[0]
            g = traded[traded["expiry"] == pick]
            pair = g[g["opt_type"] == "CE"][["strike", "close", "contracts"]].merge(
                g[g["opt_type"] == "PE"][["strike", "close", "contracts"]], on="strike", suffixes=("_c", "_p"))
            pair = pair[(pair["strike"] / out["spot"] - 1).abs() < .04]
            implied = pair["strike"] + (pair["close_c"] - pair["close_p"]) / row["D"]
            fig = go.Figure(go.Scatter(x=pair["strike"], y=implied, mode="markers", name="K + (C − P)/D",
                                       marker=dict(size=9, color=ACCENT), hovertemplate="K %{x:,.0f}<br>implied F %{y:,.2f}<extra></extra>"))
            fig.add_hline(y=row["F"], line=dict(color=ORANGE, width=2), annotation_text=f"F = {row['F']:,.2f} (volume-weighted median)",
                          annotation_font_color=INK2)
            fig.update_layout(xaxis_title="Strike", yaxis_title="Implied forward")
            chart(style(fig, 300, "Put-call parity: each strike pair implies a forward", legend=False))
        with right:
            fig = go.Figure()
            colours = maturity_colours(quotes["expiry"].nunique())
            for colour, (e, q) in zip(colours, quotes.groupby("expiry")):
                fig.add_trace(go.Scatter(x=q["k"] / np.sqrt(q["tau"]), y=100 * q["iv"], mode="markers", name=f"{int(q['days'].iloc[0])}d",
                                         marker=dict(size=7, color=colour, line=dict(color="#0b0f19", width=.5)),
                                         customdata=np.c_[q["strike"], q["opt_type"]],
                                         hovertemplate="K %{customdata[0]:,.0f} %{customdata[1]}<br>x %{x:.3f}<br>IV %{y:.2f}%<extra></extra>"))
            fig.update_layout(xaxis_title="Moneyness x = log(K/F)/√T", yaxis_title="Implied volatility (%)")
            chart(style(fig, 560, "Out-of-the-money quotes → Black-76 implied vols, every expiry"))
            st.caption("Puts below the forward and calls above it (the liquid side), priced in forward units and inverted by bisection.")
    with tabs[2]:
        from niftyvol.surface import svi_w, durrleman_g
        if slices.empty:
            st.warning("No expiry had enough quotes for an SVI fit on this day.")
        else:
            left, right = st.columns([1.3, 1])
            with left:
                pick = st.selectbox("Expiry", list(slices["expiry"]), format_func=exp_label, key="pipe_svi_exp")
                sl = slices[slices["expiry"] == pick].iloc[0]
                q = quotes[quotes["expiry"] == pick]
                params = sl[["a", "b", "rho", "m", "s"]].to_numpy(float)
                kk = np.linspace(min(q["k"].min(), -.4 * np.sqrt(sl["tau"])) - .02, max(q["k"].max(), .18 * np.sqrt(sl["tau"])) + .02, 200)
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=q["k"], y=100 * q["iv"], mode="markers", name="Market quotes",
                                         marker=dict(size=np.clip(4 + np.log1p(q["contracts"]), 5, 15), color=ORANGE, line=dict(color="#0b0f19", width=.5))))
                fig.add_trace(go.Scatter(x=kk, y=100 * np.sqrt(np.maximum(svi_w(params, kk), 1e-12) / sl["tau"]), mode="lines",
                                         name="SVI fit", line=dict(color=ACCENT, width=2.5)))
                fig.update_layout(xaxis_title="Log-moneyness k = log(K/F)", yaxis_title="Implied volatility (%)")
                chart(style(fig, 400, f"Raw SVI fit · {exp_label(pick)} · RMSE {100 * sl['rmse']:.2f} vol pts"))
            with right:
                fig = go.Figure()
                for colour, (_, s) in zip(maturity_colours(len(slices)), slices.sort_values("days").iterrows()):
                    k2 = np.linspace(-.35, .2, 120)
                    fig.add_trace(go.Scatter(x=k2, y=svi_w(s[["a", "b", "rho", "m", "s"]].to_numpy(float), k2), mode="lines",
                                             name=f"{int(s['days'])}d", line=dict(color=colour, width=2)))
                fig.update_layout(xaxis_title="Log-moneyness k", yaxis_title="Total variance w = σ²T")
                chart(style(fig, 400, "Total variance of every slice (should rise with maturity)"))
            table = slices[["expiry", "days", "n", "rmse", "a", "b", "rho", "m", "s", "kmin", "kmax"]].copy()
            table["Butterfly-free in quoted range"] = [bool(durrleman_g(r[["a", "b", "rho", "m", "s"]].to_numpy(float),
                                                                         np.linspace(r["kmin"], r["kmax"], 200)).min() >= -1e-10)
                                                       for _, r in slices.iterrows()]
            table["rmse"] = 100 * table["rmse"]
            table["expiry"] = table["expiry"].dt.strftime("%Y-%m-%d")
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"rmse": st.column_config.NumberColumn("RMSE (vol pts)", format="%.2f"), "n": "Quotes",
                                        **{c: st.column_config.NumberColumn(format="%.4f") for c in ("a", "b", "rho", "m", "s", "kmin", "kmax")}})
            st.caption("Raw SVI: w(k) = a + b(ρ(k − m) + √((k − m)² + s²)), fitted per expiry with volume weights and a soft "
                       "Durrleman (butterfly) penalty. Smoothing removes most of the noise in the raw closes.")
    with tabs[3]:
        st.markdown(f"<div class='note'>SVI slices are interpolated in total variance onto {len(days)} fixed maturities "
                    f"({', '.join(f'{d:g}' for d in days)} days) × {len(x)} moneyness points. "
                    f"{int(out['extrap'].sum())} of {out['iv'].size} nodes are extrapolated beyond quoted strikes. "
                    + ("This live rebuild is <b>identical</b> to the archived dataset used for training." if same else "")
                    + "</div>", unsafe_allow_html=True)
        section("Static no-arbitrage checks · observed market grid")
        check_cards(data.grid_check(out["iv"], days, x, "NIFTY"))
        surface_figures(out["iv"], days, x, "NIFTY", "pipe_grid")
    with tabs[4]:
        left, right = st.columns([1, 1.35])
        with left:
            z = state["z"]
            fig = go.Figure(go.Bar(x=[f"z{i + 1}" for i in range(len(z))], y=z, marker=dict(color=ACCENT, cornerradius=4),
                                   text=[f"{v:+.2f}" for v in z], textposition="outside", textfont=dict(color=INK2)))
            fig.update_layout(yaxis_title="Value", yaxis_range=[min(z.min(), 0) * 1.35 - .2, max(z.max(), 0) * 1.35 + .2])
            chart(style(fig, 300, f"{pd.Timestamp(day).strftime('%d %b %Y')} as six numbers (latent code)", legend=False))
            w = dec["weights"][0]
            atm_terms = dec["comp_iv"][0][:, :, ia] * 100
            fig = go.Figure()
            for m, colour in zip(range(len(w)), (ACCENT, ORANGE, AQUA)):
                fig.add_trace(go.Scatter(x=days, y=atm_terms[m], mode="lines+markers", name=f"Component {m + 1} · ω = {w[m]:.2f}",
                                         line=dict(color=colour, width=2, dash="dot"), marker=dict(size=6)))
            fig.add_trace(go.Scatter(x=days, y=rec[:, ia] * 100, mode="lines+markers", name="Mixture (decoded)", line=dict(color=INK, width=3)))
            fig.update_layout(xaxis_title="Maturity (days)", yaxis_title="ATM IV (%)")
            chart(legend_below(style(fig, 380, "Three eSSVI 'worlds' mixed in price space"), -.22))
        with right:
            kpis([("Reconstruction RMSE", f"{rmse:.2f} <small>vol pts</small>", "exact decoder vs market grid"),
                  ("Decoded validity", "100%" if rec_ok else "fail", "bounds · spread · butterfly · calendar", rec_ok)])
            fig = make_subplots(rows=2, cols=3, subplot_titles=[f"{d:g} days" for d in days], horizontal_spacing=.06, vertical_spacing=.16)
            for i in range(len(days)):
                r, c = divmod(i, 3)
                fig.add_trace(go.Scatter(x=x, y=out["iv"][i] * 100, mode="markers", marker=dict(size=7, color=ORANGE, symbol="diamond"),
                                         name="Market grid", showlegend=i == 0), row=r + 1, col=c + 1)
                fig.add_trace(go.Scatter(x=x, y=rec[i] * 100, mode="lines", line=dict(color=ACCENT, width=2.5),
                                         name="Exact decoder", showlegend=i == 0), row=r + 1, col=c + 1)
            fig.update_annotations(font=dict(color=INK, size=12))
            chart(legend_below(style(fig, 500, "Smiles: market grid vs exact decoder output"), -.08))
        section("Static no-arbitrage checks · decoded surface")
        check_cards(data.grid_check(rec, days, x, "NIFTY"))
        with st.expander("eSSVI parameters of each component (level θ, skew ρ, curvature ψ per maturity)"):
            rows = []
            for m, p in enumerate(dec["params"]):
                for i, d in enumerate(days):
                    rows.append({"Component": m + 1, "Weight ω": float(w[m]), "Maturity (days)": d, "θ (ATM total variance)": float(p["theta"][0, i]),
                                 "ρ (skew)": float(p["rho"][0, i]), "ψ (curvature)": float(p["psi"][0, i])})
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ("Weight ω", "θ (ATM total variance)", "ρ (skew)", "ψ (curvature)")})
            st.caption("θ rises with maturity and ψ stays inside Mingone's bounds for any network output: that is the admissibility map "
                       "(tanh · exp · sigmoid) at work.")
    with tabs[5]:
        with st.form("pipe_gen_form", border=True):
            c1, c2, c3, c4 = st.columns([1, 1, 1, 1.2])
            n = c1.selectbox("New surfaces", [4, 8, 16], index=1, key="pipe_n")
            seed = c2.number_input("Random seed", 0, 2**31 - 1, 11, key="pipe_seed")
            steps = c3.select_slider("Heun steps", [16, 32, 64], value=32, key="pipe_steps")
            c4.markdown("<div style='height:1.7rem'></div>", unsafe_allow_html=True)
            go_gen = c4.form_submit_button("Generate from noise", type="primary", icon=":material/auto_awesome:", width="stretch")
        gen = st.session_state.get("pipe_gen")
        if go_gen or gen is None:
            vae, fm, blob = generator("NIFTY")
            t = time.perf_counter()
            path, zg = data.flow_paths(vae, fm, blob, n, seed, steps)
            ivg = data.exact_decode(vae, zg)["iv"]
            obs, odates = observed("NIFTY", data.grid_paths(ROOT, "NIFTY").stat().st_mtime_ns)
            gen = {"path": path, "z": zg, "iv": ivg, "seconds": time.perf_counter() - t, "seed": seed, "steps": steps,
                   "nearest": data.nearest_days(ivg, obs, odates), "rates": validity_rates(ivg, days, x, "NIFTY")}
            st.session_state["pipe_gen"] = gen
        codes, cdates, centre, basis, explained = latent_atlas("NIFTY")
        proj = lambda a: (np.asarray(a) - centre) @ basis.T
        left, right = st.columns([1.15, 1])
        with left:
            hist = proj(codes)
            fig = go.Figure(go.Scatter(x=hist[:, 0], y=hist[:, 1], mode="markers", name="Historical days (encoded)",
                                       marker=dict(size=4, color=MUTED, opacity=.55), text=[str(d)[:10] for d in cdates],
                                       hovertemplate="%{text}<extra></extra>"))
            for j in range(gen["path"].shape[1]):
                p = proj(gen["path"][:, j])
                fig.add_trace(go.Scatter(x=p[:, 0], y=p[:, 1], mode="lines", line=dict(color=ACCENT, width=1.4), opacity=.8,
                                         showlegend=j == 0, name="Flow trajectory", hoverinfo="skip"))
            start, end = proj(gen["path"][0]), proj(gen["path"][-1])
            fig.add_trace(go.Scatter(x=start[:, 0], y=start[:, 1], mode="markers", name="Gaussian noise (start)",
                                     marker=dict(size=8, color="rgba(0,0,0,0)", line=dict(color=INK2, width=1.5))))
            fig.add_trace(go.Scatter(x=end[:, 0], y=end[:, 1], mode="markers+text", name="New codes", text=[str(i) for i in range(len(end))],
                                     textposition="top center", textfont=dict(color=INK, size=10), marker=dict(size=10, color=ACCENT, line=dict(color="#0b0f19", width=1))))
            today = proj(state["z"][None])[0]
            fig.add_trace(go.Scatter(x=[today[0]], y=[today[1]], mode="markers", name=f"{day} (encoded)",
                                     marker=dict(size=16, color=ORANGE, symbol="star", line=dict(color="#0b0f19", width=1))))
            fig.update_layout(xaxis_title="Latent principal component 1", yaxis_title="Latent principal component 2")
            chart(legend_below(style(fig, 560, f"Latent space: noise flows onto the cloud of real days ({100 * explained:.0f}% of variance shown)"), -.12))
        with right:
            valid = gen["rates"]["All constraints"]
            kpis([("Generated", f"{len(gen['iv'])}", f"{gen['seconds']:.2f}s on CPU · {gen['steps']} steps"),
                  ("Validity", f"{valid:.0f}%", "every node, every rule", valid == 100)])
            fig = go.Figure()
            for j, s in enumerate(gen["iv"]):
                fig.add_trace(go.Scatter(x=days, y=s[:, ia] * 100, mode="lines", line=dict(color=ACCENT, width=1.5), opacity=.75,
                                         name="Generated", showlegend=j == 0, hovertemplate=f"sample {j}<br>%{{x}}d · %{{y:.1f}}%<extra></extra>"))
            fig.add_trace(go.Scatter(x=days, y=out["iv"][:, ia] * 100, mode="lines+markers", line=dict(color=ORANGE, width=3),
                                     name=f"Market {day}"))
            fig.update_layout(xaxis_title="Maturity (days)", yaxis_title="ATM IV (%)")
            chart(style(fig, 340, "ATM term structures of the new surfaces"))
        near = pd.DataFrame([{"Sample": j, "1M ATM IV": pct(s[it, ia]), "Closest real day": d, "Distance to it (vol pts RMSE)": r}
                             for j, (s, (d, r)) in enumerate(zip(gen["iv"], gen["nearest"]))])
        st.dataframe(near, hide_index=True, width="stretch", column_config={"Distance to it (vol pts RMSE)": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Each new surface resembles real market days without copying any of them (distance to the closest of "
                   f"{len(codes):,} historical surfaces is above zero).")
        pick = st.selectbox("Inspect generated surface", list(range(len(gen["iv"]))), key="pipe_gen_pick")
        obs, odates = observed("NIFTY", data.grid_paths(ROOT, "NIFTY").stat().st_mtime_ns)
        match = [str(d)[:10] for d in odates].index(gen["nearest"][pick][0])
        section(f"Generated surface {pick} · static checks")
        check_cards(data.grid_check(gen["iv"][pick], days, x, "NIFTY"))
        surface_figures(gen["iv"][pick], days, x, "NIFTY", "pipe_new", obs[match], f"Closest real day ({gen['nearest'][pick][0]})")


# --------------------------------------------------------------------------- base-paper results

@st.cache_data(show_spinner=False)
def bp_tables(market):
    return data.basepaper_table(ROOT, market), data.basepaper_bootstrap(ROOT, market), data.basepaper_meta(ROOT, market)


@st.cache_data(show_spinner=False)
def family_fit():
    return data.family_calibration(ROOT)


def bp_row(table, model):
    rows = table[table["Model"] == model]
    return rows.iloc[0] if not rows.empty else None


def bp_gap(boot, ours, base):
    rows = boot[(boot["Ours"] == ours) & (boot["Base model"] == base)]
    return rows.iloc[0] if not rows.empty else None


def page_basepaper(market):
    head("Base-Paper Results", "Exact LFM against every model of Ning, Jaimungal, Zhang & Bergeron (SIAM J. Financial Math., 2023), "
         "re-implemented and run on that paper's own held-out protocol.")
    tables = {m: bp_tables(m) for m in MARKETS}
    if all(t[0].empty for t in tables.values()):
        st.warning("Base-paper comparison results are not installed.")
        return
    head_items = []
    for m in ("SPY", "NIFTY"):
        table, boot, _ = tables[m]
        ours, theirs = bp_row(table, "Exact LFM eSSVIx3 + VIX (ours)"), bp_row(table, "CTMC-CVAE (VIX)")
        gap = bp_gap(boot, "Exact LFM eSSVIx3 + VIX", "CTMC-CVAE")
        if ours is None or theirs is None:
            continue
        if gap is not None and gap["High"] < 0:
            sub = f"{100 * (1 - ours['W1'] / theirs['W1']):.0f}% lower than their best model · 95% CI of gap [{gap['Low']:+.1f}, {gap['High']:+.1f}]"
        elif gap is not None:
            sub = f"statistical tie with their best model · 95% CI of gap [{gap['Low']:+.2f}, {gap['High']:+.2f}]"
        else:
            sub = "vs CTMC-CVAE"
        head_items.append((f"{m} · VIX-conditioned W1 ↓", f"{ours['W1']:.2f} <small>vs {theirs['W1']:.2f}</small>", sub, m == "SPY"))
    fit = family_fit()
    base_fit = fit[fit["Group"] == "Base paper"]
    e3 = fit[fit["Key"] == "ESSVIx3"].iloc[0]
    head_items.append(("Decoder fit error ↓", f"{e3['NIFTY RMSE']:.2f} · {e3['SPY RMSE']:.2f}",
                       f"NIFTY · SPY vol pts; base-paper families {base_fit['NIFTY RMSE'].min():.2f}–{base_fit['NIFTY RMSE'].max():.2f} · "
                       f"{base_fit['SPY RMSE'].min():.2f}–{base_fit['SPY RMSE'].max():.2f}"))
    head_items.append(("Static validity", "100%", "every Exact LFM sample; their CTMC fits violate calendar on "
                       f"{fit[fit['Key'] == 'NJZB'].iloc[0]['SPY calendar-violating days (%)']:.1f}% of SPY days"))
    kpis(head_items)

    table, boot, meta = tables[market]
    t1, t2, t3, t4 = st.tabs(["Head-to-head", "Every base-paper model", "Calibration of every family", "Protocol & how to read it"])
    with t1:
        if table.empty:
            st.info(f"No base-paper results for {market}.")
        else:
            left, right = st.columns([1.1, 1])
            with left:
                plot = table.sort_values("W1", ascending=False)
                label = [m + ("  ◆VIX" if c else "") for m, c in zip(plot["Model"], plot["Conditional"])]
                colours = [ACCENT if g == "Ours" else (CONTROL if g == "Reference" else MUTED) for g in plot["Group"]]
                fig = go.Figure(go.Bar(y=label, x=plot["W1"], orientation="h",
                                       marker=dict(color=colours, cornerradius=4, pattern=dict(shape=["/" if g == "Reference" else "" for g in plot["Group"]])),
                                       error_x=dict(type="data", array=plot["W1 SD"].fillna(0), color="#9ca3af", thickness=1.2),
                                       text=[f"{v:.2f}" for v in plot["W1"]], textposition="outside", textfont=dict(color=INK2),
                                       customdata=plot["Setting"], hovertemplate="<b>%{y}</b><br>W1 %{x:.2f}<br>%{customdata}<extra></extra>"))
                fig.update_layout(xaxis=dict(title="W1 to the held-out test surfaces (vol points) ↓", range=[0, plot["W1"].max() * 1.16]))
                chart(style(fig, 120 + 34 * len(plot), f"{market} · every model, best setting (◆ = conditioned on VIX)", legend=False))
            with right:
                if not boot.empty:
                    fig = go.Figure()
                    for (ours, conditional), colour in ((("Exact LFM eSSVIx3", False), MUTED), (("Exact LFM eSSVIx3 + VIX", True), ACCENT)):
                        b = boot[boot["Ours"] == ours]
                        if b.empty:
                            continue
                        fig.add_trace(go.Scatter(x=b["Difference"], y=b["Base model"], mode="markers", orientation="h", name=ours + (" (conditional)" if conditional else " (unconditional)"),
                                                 marker=dict(size=11, color=colour, symbol="diamond", line=dict(color="#0b0f19", width=1)),
                                                 error_x=dict(type="data", symmetric=False, array=b["High"] - b["Difference"],
                                                              arrayminus=b["Difference"] - b["Low"], color=colour, thickness=2),
                                                 hovertemplate="vs %{y}<br>gap %{x:+.2f}<extra></extra>"))
                    fig.add_vline(x=0, line=dict(color=INK3, dash="dash"))
                    fig.update_layout(xaxis_title="W1(ours) − W1(theirs), 95% bootstrap CI  ← ours better", yaxis=dict(autorange="reversed"),
                                      scattermode="group", scattergap=.45)
                    chart(style(fig, 470, "Gap to each base-paper model (best of its 16 settings)"))
            st.markdown("<div class='note'>Ours: one configuration fixed in advance (mean ± SD over three trainings where available). "
                        "Base-paper models: the best of 16 (β, latent) settings for each, selected on the test set, which favours them. "
                        "An interval entirely left of zero means ours is significantly closer to the real test surfaces.</div>",
                        unsafe_allow_html=True)
    with t2:
        if not table.empty:
            cols = ["Model", "z=3", "z=5", "z=10", "z=15", "W1", "W1 SD", "SWD", "MMD", "Valid (%)", "Calendar valid (%)", "Setting"]
            board = table[cols].copy()

            def shade(row):
                return ["background-color: rgba(57,135,229,.20); font-weight: 700;" if "(ours)" in row["Model"] else "" for _ in row.index]
            fmt = {c: "{:.2f}" for c in cols[1:9]}
            fmt.update({"Valid (%)": "{:.1f}", "Calendar valid (%)": "{:.1f}"})
            st.dataframe(board.style.apply(shade, axis=1).format(fmt, na_rep="—"), hide_index=True, width="stretch",
                         height=36 * (len(board) + 1) + 4)
            st.markdown(f"<div class='note'>z = latent size, W1 averaged over β ∈ {{0.01, 0.1, 1, 10}} as in the base paper's Table 4; "
                        f"W1 = best single setting. {meta.get('n_train', '?')} training / {meta.get('n_test', '?')} test surfaces; "
                        f"real test surfaces pass every static rule on {meta.get('real_test', {}).get('valid_all', np.nan):.1f}% of days. "
                        "Exact LFM + VIX: the VAE is frozen and only the latent flow is conditioned on log VIX, matching the CTMC-CVAE's input.</div>",
                        unsafe_allow_html=True)
            csv_button(board, f"{market}_basepaper.csv", "Download table (CSV)")
    with t3:
        fig = go.Figure()
        for m, colour in (("NIFTY", ACCENT), ("SPY", ORANGE)):
            fig.add_trace(go.Bar(x=fit["Family"], y=fit[f"{m} RMSE"], name=m, marker=dict(color=colour, cornerradius=3),
                                 text=[f"{v:.2f}" for v in fit[f"{m} RMSE"]], textposition="outside", textfont=dict(color=INK2, size=11)))
        fig.add_vrect(x0=-.5, x1=3.5, fillcolor="rgba(255,255,255,.04)", line_width=0, annotation_text="Base paper's families",
                      annotation_position="top left", annotation_font_color=INK2)
        fig.add_vrect(x0=3.5, x1=7.5, fillcolor="rgba(57,135,229,.08)", line_width=0, annotation_text="Ours",
                      annotation_position="top left", annotation_font_color="#86b6ef")
        fig.update_layout(barmode="group", yaxis=dict(title="Panel fit RMSE (vol points) ↓", range=[0, fit[["NIFTY RMSE", "SPY RMSE"]].max().max() * 1.22]))
        chart(style(fig, 430, "How closely each pricing family can draw real surfaces (all calibrated days)"))
        show = fit[["Family", "Group", "NIFTY dim", "NIFTY RMSE", "SPY dim", "SPY RMSE", "NIFTY calendar-violating days (%)",
                    "SPY calendar-violating days (%)"]]
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.2f") for c in show.columns if "RMSE" in c or "%" in c})
        st.markdown("<div class='note'>Same panel objective for every family. dim = parameters per day. Calendar-violating days: share "
                    "of days whose fitted parameters admit calendar arbitrage in a continuum test; eSSVI families are calendar-free by "
                    "construction. The 0.45 / 0.38 of eSSVI ×3 is the decoder used by Exact LFM.</div>", unsafe_allow_html=True)
    with t4:
        st.markdown(f"""
**Protocol (from the base paper).** Each family is calibrated daily; a β-VAE is trained on the parameters for β ∈ {{0.01, 0.1, 1, 10}} and
latent size ∈ {{3, 5, 10, 15}} (16 settings × 4 families + CVAE + IV-VAE: 96 networks per market), sampled from the posterior, and scored by
the 1-Wasserstein distance between generated and **held-out test** surfaces (exact optimal assignment, 5 generated sets).
Split: NIFTY trains before 1 July 2024 and tests after; SPY trains on 2020–2021 and tests on 2022–2023. Exact LFM was retrained on the
training half only.

**How to read the results.**
- *Conditional (the base paper's best class).* With the same VIX input, Exact LFM is far closer on SPY (37.67 vs 65.49, CI entirely
  below zero) and ties on NIFTY (7.75 vs 8.00), with no grid search and exact validity.
- *Unconditional.* The test periods are different volatility regimes from training, so no unconditional model, ours or theirs, beats
  simply resampling the training set by a meaningful margin. The base paper's best single settings here are heavily regularised VAEs picked on the test set.
- *Why VIX helps so much.* VIX is computed from the same index options, so it nearly reveals the surface level (India VIX vs our 1M ATM
  vol: correlation 0.986). Both conditional models receive exactly this information.
- *Validity.* Every Exact LFM sample passes every static rule. The CTMC normalisation of the base paper admits calendar arbitrage on
  {fit[fit['Key'] == 'NJZB'].iloc[0]['SPY calendar-violating days (%)']:.1f}% of fitted SPY days.
""")


def risk_label(name):
    return data.RISK_DISPLAY.get(name, name)


def coverage_status(k, n, p, level):
    if p is not None and p > .05:
        return 0
    return 1 if k < n * (1 - level) else 2


def page_risk(market):
    head("Risk Engine", "Daily VaR and expected-shortfall forecasts for four NIFTY option books, backtested against realised P&L.")
    if market != "NIFTY":
        st.info("The risk engine runs on NIFTY; showing NIFTY results.", icon=":material/info:")
    artifacts = risk_data(RISK_SIGNATURE)
    if not artifacts:
        st.warning("No forecast archives are installed.")
        return
    rank = {name: i for i, name in enumerate(data.RISK_DISPLAY)}
    names = sorted((a[0] for a in artifacts), key=lambda name: rank.get(name, len(rank)))
    with st.container(border=True):
        c1, c2, c3 = st.columns([1, 2, 1.4])
        level = c1.selectbox("VaR confidence", [.99, .975], format_func=lambda a: f"{100 * a:g}%", key="risk_level")
        choice = c2.selectbox("Forecast model", names, index=names.index("Causal memoryless") if "Causal memoryless" in names else 0,
                              format_func=risk_label, key="risk_artifact")
        book = c3.selectbox("Option book", list(BOOK_NAMES), format_func=lambda b: data.BOOK_LABELS[b], key="risk_book")
    frame = data.risk_rows(artifacts, level)
    label, status, path, method, result = next(a for a in artifacts if a[0] == choice)
    score = result["books"][book][str(level)]["methods"][method]
    k, n, p = score["k"], score["n"], score["kupiec_LR_p"][1]
    expected = n * (1 - level)
    verdict = coverage_status(k, n, p, level)
    verdict_html = {0: "<span class='pill pass'>✓ Coverage accepted</span>", 1: "<span class='pill warn'>↓ Too conservative</span>",
                    2: "<span class='pill fail'>↑ Risk under-estimated</span>"}[verdict]
    kpis([("VaR breaches", f"{k} <small>/ {n} days</small>", f"expected ≈ {expected:.1f}"),
          ("Breach rate", f"{100 * k / n:.2f}%", f"target {100 * (1 - level):.1f}%"),
          ("Kupiec p-value", f"{p:.3g}" if p is not None else "—", "accept if p > 0.05"),
          ("Coverage test", verdict_html, "unconditional coverage (POF)", verdict == 0)])

    full = data.forecast_frame(path, method, book, level)
    origin = full["Origin"].to_numpy()
    if np.issubdtype(origin.dtype, np.integer):
        panel = arrays(data.grid_paths(ROOT, "NIFTY"))["dates"]
        if origin.max() < len(panel):
            full["Origin"] = panel[origin]
    full["Origin"] = pd.to_datetime(full["Origin"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=full["Origin"], y=full["Negative ES"], name="−ES forecast", mode="lines", line=dict(color=AQUA, width=1.5)))
    fig.add_trace(go.Scatter(x=full["Origin"], y=full["Negative VaR"], name="−VaR forecast", mode="lines", line=dict(color=ORANGE, width=1.5)))
    fig.add_trace(go.Scatter(x=full["Origin"], y=full["Realised P&L"], name="Realised P&L", mode="lines", line=dict(color=ACCENT, width=1.5)))
    hit = full[full["Exception"]]
    fig.add_trace(go.Scatter(x=hit["Origin"], y=hit["Realised P&L"], name="VaR breach", mode="markers",
                             marker=dict(color=BAD, size=11, symbol="x-thin", line=dict(color=BAD, width=3))))
    fig.update_layout(yaxis_title="Index points", xaxis=dict(rangeslider=dict(visible=True, thickness=.06, bgcolor="#111827")),
                      hovermode="x unified")
    chart(style(fig, 470, f"{risk_label(label)} · {data.BOOK_LABELS[book]} · {100 * level:g}% VaR"))

    section("Coverage matrix · all models and books")
    shown_names = st.multiselect("Models", names, default=names, format_func=risk_label, key="risk_models")
    sub = frame[frame["Model / artifact"].isin(shown_names)]
    if not sub.empty:
        books = [data.BOOK_LABELS[b] for b in BOOK_NAMES]
        order = [m for m in names if m in shown_names]
        zs, texts, hovers = [], [], []
        for m in order:
            rowz, rowt, rowh = [], [], []
            for b in books:
                r = sub[(sub["Model / artifact"] == m) & (sub["Book"] == b)].iloc[0]
                code = coverage_status(r["Exceptions"], r["Days"], r["Kupiec p"], level)
                p_text = "—" if r["Kupiec p"] is None or pd.isna(r["Kupiec p"]) else f"{r['Kupiec p']:.3g}"
                rowz.append(code)
                rowt.append(f"{r['Exceptions']} {['✓', '↓', '↑'][code]}")
                rowh.append(f"{risk_label(m)}<br>{b}<br>breaches {r['Exceptions']} / {r['Days']} (expected {r['Expected exceptions']:.1f})<br>Kupiec p = {p_text}")
            zs.append(rowz)
            texts.append(rowt)
            hovers.append(rowh)
        scale = [[0, GOOD], [.33, GOOD], [.34, WARN], [.66, WARN], [.67, BAD], [1, BAD]]
        fig = go.Figure(go.Heatmap(z=zs, x=books, y=[risk_label(m) for m in order], colorscale=scale, zmin=0, zmax=2, showscale=False,
                                   xgap=3, ygap=3, hovertext=hovers, hoverinfo="text"))
        for i, row in enumerate(texts):
            for j, t in enumerate(row):
                fig.add_annotation(x=books[j], y=risk_label(order[i]), text=f"<b>{t}</b>", showarrow=False,
                                   font=dict(color="#0b0b0b" if zs[i][j] == 1 else "#ffffff", size=13))
        fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(side="top"))
        chart(style(fig, 70 + 42 * len(order), legend=False))
        st.markdown("<span class='pill pass'>✓ accepted</span> &nbsp; <span class='pill warn'>↓ too few breaches (over-conservative)</span> &nbsp; "
                    "<span class='pill fail'>↑ too many breaches (risk under-estimated)</span> &nbsp; "
                    f"<span class='note'>Cell = number of VaR breaches over the backtest; Kupiec test at 5%.</span>", unsafe_allow_html=True)
        table = sub.drop(columns=["Source"]).copy()
        table["Model / artifact"] = table["Model / artifact"].map(risk_label)
        csv_button(table, f"NIFTY_risk_{level:g}.csv", "Download backtest table (CSV)")

    with st.expander("Option books"):
        st.dataframe(pd.DataFrame(data.BOOK_DETAILS, columns=["Book", "Position", "Risk exposure"]), hide_index=True, width="stretch")
        st.caption("Fixed strikes opened at each close and repriced on the next day's joint return/surface scenarios. P&L in index points; "
                   "transaction costs, lot sizes and margin are not modelled.")
    with st.expander(f"Breach dates · {risk_label(label)} · {data.BOOK_LABELS[book]}"):
        breaches = full[full["Exception"]].copy()
        breaches["Origin"] = breaches["Origin"].dt.strftime("%Y-%m-%d")
        st.dataframe(breaches.drop(columns=["Exception", "Forecast available"]), hide_index=True, width="stretch",
                     column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ("Realised P&L", "Negative VaR", "Negative ES")})
    with st.expander("Backtest protocol and model selection"):
        st.markdown("554 daily forecast origins (Jul 2024 – Sep 2026), 1,000 scenarios per origin. **Causal** models are fitted only on data "
                    "available before the validation window, with daily calibrations computed independently and the noise level chosen on "
                    "validation CRPS. **Retrospective** models use the earlier jointly smoothed calibration panel. The evaluation window was "
                    "also used during development, so all results are retrospective rather than a fresh holdout.")
        rows = []
        for folder, name in (("memoryless_seed0", "Memoryless"), ("history_seed0", "21-day history")):
            source = ROOT / "results/verified" / folder / "selection.json"
            if source.exists():
                sel = data.read_json(source)
                for noise, scores in sel["scores"].items():
                    rows.append({"Model": name, "Condition noise": float(noise), "Surface CRPS (vol pts)": scores["surface_crps"],
                                 "Return CRPS (%)": scores["return_crps"], "Selected": float(noise) == sel["selected_noise"]})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def page_system(market):
    head("System & Artifacts", "Model registry, integrity verification, data inventory and documentation.")
    device, device_name, torch_version = compute_device()
    registry = data.model_registry(ROOT)
    kpis([("Compute", "GPU" if device == "cuda" else "CPU", device_name),
          ("PyTorch", torch_version.split("+")[0], torch_version),
          ("Registered models", f"{len(registry)}", f"{sum(r['Size (MB)'] for r in registry):.0f} MB of weights"),
          ("Markets", "2", "NIFTY · SPY")])
    section("Model registry")
    reg = pd.DataFrame([{k: (str(v.relative_to(ROOT)).replace("\\", "/") if k == "Path" else v) for k, v in r.items()} for r in registry])
    if not reg.empty:
        st.dataframe(reg[["Model", "Market", "Role", "Size (MB)", "Path"]], hide_index=True, width="stretch", height=36 * (len(reg) + 1) + 4)
    section("Integrity verification")
    c1, c2 = st.columns([1, 3])
    if c1.button("Verify artifact hashes", type="primary", key="verify_hashes", icon=":material/fingerprint:"):
        with st.spinner("Recomputing SHA-256 digests…"):
            st.session_state["hash_checks"] = data.verify_artifacts(ROOT)
    c2.markdown("<div class='note'>Recomputes the SHA-256 digest of every registered model and risk artifact and compares it with "
                "the recorded value, proving that the results shown here come from these exact files.</div>", unsafe_allow_html=True)
    checks = st.session_state.get("hash_checks")
    if checks:
        if all(row["Matches"] for row in checks):
            st.success(f"All {len(checks)} files match recorded hashes.", icon=":material/verified:")
        else:
            st.error("Some artifacts are missing or changed; see the table.")
        st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
    section("Data inventory")
    rows = []
    for m in MARKETS:
        path = data.grid_paths(ROOT, m)
        if path.exists():
            grid = arrays(path)
            obs, _ = observed(m, path.stat().st_mtime_ns)
            rows.append({"Market": m, "Trading days": len(grid["dates"]), "Complete grids": len(obs),
                         "From": str(grid["dates"][0])[:10], "To": str(grid["dates"][-1])[:10],
                         "Grid": f"{len(grid['tenor_days'])} maturities × {len(grid['x_grid'])} strikes",
                         "Maturities (days)": ", ".join(f"{d:.0f}" for d in grid["tenor_days"][:6]) + (f" … {grid['tenor_days'][-1]:.0f}" if len(grid["tenor_days"]) > 6 else "")})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    audit_path = ROOT / "data/processed/audit_NIFTY.json"
    if audit_path.exists():
        audit = data.read_json(audit_path)
        st.markdown(f"<div class='note'>NIFTY source data: {audit['n_quotes']:,} traded out-of-the-money option quotes from NSE bhavcopies; "
                    f"{100 * audit['raw_slice_violation_rate']['any']:.1f}% of raw expiry slices contain a static-arbitrage violation before smoothing.</div>",
                    unsafe_allow_html=True)
    section("Documentation")
    cols = st.columns(4)
    for col, (rel, label, mime) in zip(cols, (("paper/research_paper/main.pdf", "Research paper (PDF)", "application/pdf"),
                                              ("REPORT.md", "Technical report", "text/markdown"),
                                              ("README.md", "README", "text/markdown"),
                                              ("protocols/causal_risk_v1.json", "Risk backtest protocol", "application/json"))):
        path = ROOT / rel
        if path.exists():
            col.download_button(label, path.read_bytes(), path.name, mime, key=f"download_{path.name}", icon=":material/description:", width="stretch")
    logs = sorted((ROOT / "docs/independent_audit/evidence").glob("remediation_*.txt"))
    if logs:
        with st.expander("Verification logs"):
            chosen = st.selectbox("Log", logs, format_func=lambda p: p.stem.replace("remediation_", "").replace("_", " "), key="verification_log")
            raw = chosen.read_bytes()
            text = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8-sig", errors="replace")
            st.code(text[-15000:], language="text")


# --------------------------------------------------------------------------- shell

def slug(name):
    return name.lower().replace(" & ", "-").replace(" ", "-")


names = list(PAGES)
if "page" not in st.session_state:
    wanted = st.query_params.get("page")
    st.session_state["page"] = next((p for p in names if slug(p) == wanted), names[0])
if "market" not in st.session_state:
    wanted = str(st.query_params.get("market", "NIFTY")).upper()
    st.session_state["market"] = wanted if wanted in MARKETS else "NIFTY"

with st.sidebar:
    st.markdown("<div class='brand'><div class='logo'>IV</div><div><div class='name'>ArbFreeIVS</div>"
                "<div class='tag'>Volatility Surface Engine</div></div></div>", unsafe_allow_html=True)
    page = st.radio("Navigation", names, key="page", format_func=lambda p: f"{PAGES[p]} {p}", label_visibility="collapsed")
    st.divider()
    market = st.selectbox("Market", MARKETS, key="market", format_func=lambda m: {"NIFTY": "NIFTY 50 · NSE India", "SPY": "SPY · US equity ETF"}[m])
    device, device_name, _ = compute_device()
    n_models = len(data.model_registry(ROOT))
    st.markdown(f"""<div style='margin-top:.6rem'>
<div class='status-row'><span><span class='dot'></span>Engine</span><span>online</span></div>
<div class='status-row'><span><span class='dot'></span>Compute</span><span>{'GPU' if device == 'cuda' else 'CPU'}</span></div>
<div class='status-row'><span><span class='dot'></span>Models</span><span>{n_models} registered</span></div>
</div>""", unsafe_allow_html=True)
    st.markdown("<div class='note' style='margin-top:1.4rem'>B.Tech Computer Engineering · VJTI Mumbai</div>", unsafe_allow_html=True)

st.query_params["page"] = slug(page)
st.query_params["market"] = market
{"Overview": page_overview, "Research Story": page_story, "Live Pipeline": page_pipeline,
 "Surface Generator": page_generator, "Surface Explorer": page_explorer, "Arbitrage Validator": page_validator,
 "Model Architecture": page_architecture, "Base-Paper Results": page_basepaper, "Benchmarks": page_benchmarks,
 "Risk Engine": page_risk, "System & Artifacts": page_system}[page](market)
