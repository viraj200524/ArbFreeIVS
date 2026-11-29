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
    "Surface Generator": ":material/auto_awesome:",
    "Surface Explorer": ":material/view_in_ar:",
    "Arbitrage Validator": ":material/verified:",
    "Benchmarks": ":material/leaderboard:",
    "Model Architecture": ":material/account_tree:",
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
    days_n = len(arrays(data.grid_paths(ROOT, "NIFTY"))["dates"]) if data.grid_paths(ROOT, "NIFTY").exists() else 0
    days_s = len(arrays(data.grid_paths(ROOT, "SPY"))["dates"]) if data.grid_paths(ROOT, "SPY").exists() else 0
    items = [("Static validity", "100%", "Every benchmark sample, both markets", True)]
    if n is not None:
        items.append(("NIFTY fidelity · SWD", f"{n['SWD']:.3f} <small>± {n['SWD SD']:.3f}</small>",
                      f"{100 * (1 - n['SWD'] / phase1):.0f}% below Phase 1 MRS-J" if phase1 else "3 independent trainings"))
    if s is not None:
        items.append(("SPY fidelity · SWD", f"{s['SWD']:.3f} <small>± {s['SWD SD']:.3f}</small>",
                      f"{100 * (1 - s['SWD'] / adapted):.0f}% below adapted latent FM" if adapted else "3 independent trainings"))
    items.append(("Market history", f"{days_n:,} <small>+ {days_s:,} days</small>", "NIFTY 2019–2026 · SPY 2020–2023"))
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
    modules = [("Surface Generator", "Live inference: sample new surfaces from the trained flow and exact decoder."),
               ("Surface Explorer", "Browse generated surfaces, compare fits with market data, mix surfaces in price space."),
               ("Arbitrage Validator", "Run the static no-arbitrage battery on any model's samples or on market data."),
               ("Benchmarks", "Leaderboard and metric comparisons against penalty-based and structural baselines."),
               ("Model Architecture", "Exact LFM internals, decoder capacity and ablations."),
               ("Risk Engine", "VaR / ES backtests of four option books with Kupiec coverage tests.")]
    for row in (modules[:3], modules[3:]):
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
    st.graphviz_chart("""
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.4; pad=0.2;
  node [shape=box, style="rounded,filled", fillcolor="#111827", color="#334155", fontcolor="#e5e7eb", fontname="Helvetica", fontsize=11, margin="0.16,0.09"];
  edge [color="#64748b", arrowsize=0.7, fontcolor="#9ca3af", fontname="Helvetica", fontsize=9];
  subgraph cluster_train { label="Training"; fontcolor="#9ca3af"; fontname="Helvetica"; fontsize=10; color="#263041"; style="rounded";
    iv [label="Market IV surface"]; enc [label="Encoder MLP\\n256 · 128 · 64"]; z [label="Latent z ∈ ℝ⁶"]; }
  subgraph cluster_gen { label="Generation"; fontcolor="#9ca3af"; fontname="Helvetica"; fontsize=10; color="#263041"; style="rounded";
    noise [label="Gaussian noise"]; flow [label="Flow matching ODE\\nresidual MLP · Heun"]; }
  subgraph cluster_dec { label="Exact decoder (always arbitrage-free)"; fontcolor="#86b6ef"; fontname="Helvetica"; fontsize=10; color="#3987e5"; style="rounded";
    mlp [label="Parameter MLP"]; lock [label="Admissibility maps\\ntanh · exp · sigmoid"]; es [label="M × global eSSVI\\ncall-price surfaces"]; mixn [label="Shared-weight\\nprice mixture"]; inv [label="IV inversion"]; }
  out [label="Arbitrage-free\\nIV surface", fillcolor="#0c2a4d", color="#3987e5", fontcolor="#ffffff"];
  iv -> enc -> z; noise -> flow -> z [style=dashed]; z -> mlp -> lock -> es -> mixn -> inv -> out;
}""", width="stretch")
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
    cal, abl = data.calibration_table(ROOT, market), data.ablation_table(ROOT, market)
    left, right = st.columns(2)
    with left:
        if not cal.empty:
            colours = [ACCENT if d == "eSSVI ×3" else MUTED for d in cal["Decoder"]]
            short = [d.replace(" (Phase 1)", "").replace(" (local adaptation)", "") for d in cal["Decoder"]]
            fig = go.Figure(go.Bar(x=short, y=cal["RMSE (vol points)"], marker=dict(color=colours, cornerradius=4),
                                   text=[f"{v:.2f}" for v in cal["RMSE (vol points)"]], textposition="outside", textfont=dict(color=INK2),
                                   hovertemplate="%{x}<br>RMSE %{y:.3f} vol pts<extra></extra>"))
            fig.update_layout(yaxis_title="Calibration RMSE (vol points) ↓", yaxis_range=[0, cal["RMSE (vol points)"].max() * 1.2])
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
    for col, (rel, label, mime) in zip(cols, (("paper/springer_nature/sn-article.pdf", "Research paper (PDF)", "application/pdf"),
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
{"Overview": page_overview, "Surface Generator": page_generator, "Surface Explorer": page_explorer,
 "Arbitrage Validator": page_validator, "Benchmarks": page_benchmarks, "Model Architecture": page_architecture,
 "Risk Engine": page_risk, "System & Artifacts": page_system}[page](market)
