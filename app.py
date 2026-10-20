"""Read-only professor demonstration: python -m streamlit run app.py."""
from pathlib import Path
import hashlib
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from niftyvol import dashboard as data
from niftyvol.black import black_otm
from niftyvol.publication import risk_artifacts
from niftyvol.risk import BOOK_NAMES

ROOT = Path(__file__).resolve().parent
PAGES = ["1 · Project overview", "2 · Interactive surface lab", "3 · Generation benchmarks",
         "4 · Architecture & ablations", "5 · Four-book risk study",
         "6 · Validation & artifacts", "7 · Professor walkthrough"]
st.set_page_config(page_title="ArbFreeIVS | FYP demonstration", page_icon="📈", layout="wide")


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


def table_csv(frame, name):
    st.download_button("Download this table (CSV)", frame.to_csv(index=False).encode("utf-8-sig"),
                       name, "text/csv", key=f"csv_{name}")


def tip(text):
    if st.session_state.get("presenter_tips", True):
        with st.expander("What to explain to your professor"):
            st.markdown(text)


def chart(fig):
    fig.update_layout(template="plotly_dark", margin=dict(l=15, r=15, t=45, b=25))
    st.plotly_chart(fig, width="stretch")


def overview():
    st.header("A generator whose decoder is an option-pricing model")
    st.write("We generate realistic implied-volatility surfaces while building static no-arbitrage constraints into the decoder. "
             "The project combines global eSSVI price mixtures, a surface VAE, latent flow matching, two-market benchmarking and a derivative-risk study.")
    cols = st.columns(3)
    for col, market in zip(cols[:2], ("NIFTY", "SPY")):
        frame, _ = benchmark(market, BENCH_SIGNATURE)
        ours = frame[frame["Model"] == data.EXACT3] if not frame.empty else frame
        if not ours.empty:
            row = ours.iloc[0]
            col.metric(f"{market} generation SWD ↓", f"{row['SWD']:.3f} ± {row['SWD SD']:.3f}")
            col.caption("Volatility points; SD across three trainings.")
    cols[2].metric("Represented markets", "2")
    cols[2].caption("Static validity and risk calibration are separate properties.")
    st.subheader("What we developed")
    st.markdown("""
1. **Structural decoder:** convex mixtures of global eSSVI **option prices**, with weights shared across all strikes and maturities within each scenario.
2. **Exact LFM integration:** a surface VAE compresses the grid; a flow learns the latent distribution; draws pass through the constrained pricing map.
3. **Engineering and evaluation:** NIFTY data preparation, differentiable pricing/calibration, MRS-J and neural baselines, two-market metrics, saved-model replay and auditable artifacts.
4. **Temporal research:** a causal 21-day GRU and multi-book VaR/ES experiment. The history configuration failed the repaired risk study; reporting this is part of the research result.
""")
    st.code("Quotes → IV grids → calibration → surface VAE → latent flow\n"
            "                                                  ↓\n"
            "        option-price mixture ← constrained eSSVI components\n"
            "                    ↓\n"
            "       IV surfaces → validity + fidelity + derivative risk", language="text")
    st.dataframe(pd.DataFrame([
        ["Phase 1", "NIFTY, NJZB/MRS-J, grid VAE/flow baselines", "Structural validity; limited fidelity and calendar-risk dispersion"],
        ["Phase 2", "Global eSSVI mixture + surface VAE + Exact LFM", "More flexible decoder and competitive generation fidelity"],
        ["Phase 3", "History, Kaggle scaling, risk, packaging and audit", "Causal refits and reproducible negative findings"]
    ], columns=["Stage", "Built", "Lesson"]), hide_index=True, width="stretch")
    st.subheader("Data behind the demonstration")
    inventory = []
    for market in ("NIFTY", "SPY"):
        path = data.grid_paths(ROOT, market)
        if path.exists():
            grid = arrays(path)
            inventory.append({"Market": market, "Calibration-panel dates": len(grid["dates"]),
                              "First date": str(grid["dates"][0])[:10], "Last date": str(grid["dates"][-1])[:10],
                              "Grid": f"{len(grid['tenor_days'])} tenors × {len(grid['x_grid'])} nodes",
                              "Generation reference": "Complete pre-July-2024 dates" if market == "NIFTY" else "Entire historical cube"})
    if inventory:
        st.dataframe(pd.DataFrame(inventory), hide_index=True, width="stretch")
    audit_path = ROOT / "data/processed/audit_NIFTY.json"
    if audit_path.exists():
        audit = data.read_json(audit_path)
        st.caption(f"NIFTY input audit: {audit['n_quotes']:,} OTM quotes, {audit['n_days']:,} gridded dates, "
                   f"{audit['days_complete_grid']:,} complete grids. {100*audit['raw_slice_violation_rate']['any']:.1f}% of tested raw expiry slices violate at least one discrete condition. "
                   "Raw quotes, gridded dates and retained calibration dates have different denominators.")
    st.info("Research prototype: the static decoder is the main supported contribution. Descriptive generation scores do not establish independent forecasting skill or trading profitability.")
    tip("Start with inconsistent option prices and arbitrage. We change the decoder so the model learns inside a constrained family. "
        "Then show a generated surface, baseline tables, capacity ablations, and the honest risk results.")


def surface_lab(market):
    st.header(f"Interactive surface lab · {market}")
    grid_path = data.grid_paths(ROOT, market)
    if not grid_path.exists():
        st.warning(f"Missing grid/calibration: {grid_path.relative_to(ROOT)}. Other pages remain usable.")
        return
    grid = arrays(grid_path)
    days, x = grid["tenor_days"], grid["x_grid"]
    tau = days / 365
    xlabel = "K/S (zero-carry benchmark convention)" if market == "SPY" else "x = log(K/F) / √T"
    mode = st.radio("Surface source", ["Stored generated samples", "Observed vs fitted date", "Generate fresh samples"], horizontal=True, key="surface_source")
    bank, observed, info = None, None, ""
    if mode == "Stored generated samples":
        sources = data.sample_sources(ROOT, market)
        if not sources:
            st.warning("No stored sample banks are installed for this market.")
            return
        label = st.selectbox("Stored model", list(sources), key="stored_model")
        path = sources[label]
        bank = arrays(path)["iv"]
        info = str(path.relative_to(ROOT))
        first = st.slider("Stored surface index", 0, len(bank) - 1, 0, key=f"sample_index_{market}_{label}")
        iv = bank[first]
        if st.checkbox("Demonstrate a shared price-space mixture", key="blend"):
            second = st.slider("Second surface index", 0, len(bank) - 1, min(137, len(bank) - 1), key=f"second_index_{market}_{label}")
            weight = st.slider("Weight of the first surface", 0., 1., .5, .05, key="blend_weight")
            iv = data.price_blend(bank[first], bank[second], weight, days, x, market)
            st.caption("One common weight mixes option prices, followed by IV inversion. Preservation requires admissible inputs; blending invalid baseline samples does not repair them.")
    elif mode == "Observed vs fitted date":
        mix = st.selectbox("Fitted decoder components", [1, 2, 3], index=2, key="fitted_mix")
        fit_path = data.grid_paths(ROOT, market, mix)
        if not fit_path.exists():
            st.warning(f"Missing calibration: {fit_path.relative_to(ROOT)}")
            return
        fit = arrays(fit_path)
        day = st.slider("Panel date index", 0, len(fit["dates"]) - 1, 0, key=f"fit_date_{market}")
        observed, iv = fit["iv_mkt"][day], fit["iv_fit"][day]
        info = f"{fit_path.relative_to(ROOT)} | {str(fit['dates'][day])[:10]}"
        finite = np.isfinite(observed) & np.isfinite(iv)
        rmse = 100 * np.sqrt(np.mean((observed[finite] - iv[finite]) ** 2)) if finite.any() else np.nan
        st.metric("This date's fitted-surface RMSE", f"{rmse:.3f} vol points")
        st.caption("Historical panel smoothing may use adjacent future dates. This is a fit illustration, not an out-of-sample forecast.")
    else:
        st.write("Run genuine inference from saved unconditional weights. No retraining; a small demo batch does not reproduce the multi-seed benchmark.")
        import torch
        with st.form("fresh_generation"):
            cols = st.columns(3)
            mix = cols[0].selectbox("Mixture components", [1, 2, 3], index=2, key="fresh_mix")
            n = cols[1].selectbox("Number of fresh surfaces", [8, 16, 32, 64, 128], index=1, key="fresh_n")
            seed = cols[2].number_input("Sampling seed", 0, 2**31 - 1, 7, key="fresh_seed")
            steps = st.select_slider("Heun integration steps", [16, 32, 64], value=32, key="fresh_steps")
            device = st.selectbox("Inference device", ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"], index=1 if torch.cuda.is_available() else 0, key="fresh_device")
            run = st.form_submit_button("Generate new surfaces", type="primary")
        if run:
            started = time.perf_counter()
            try:
                with st.spinner("Sampling saved flow and decoding through eSSVI…"):
                    batch, checkpoint = data.sample_exact(ROOT, market, mix, n, seed, steps, device)
                st.session_state[f"fresh_{market}"] = {"iv": batch, "checkpoint": str(checkpoint.relative_to(ROOT)),
                    "seed": seed, "steps": steps, "device": device, "seconds": time.perf_counter() - started, "mix": mix}
            except (FileNotFoundError, ValueError, RuntimeError) as exc:
                st.error(f"Inference failed: {exc}. Stored samples remain available.")
                return
        batch = st.session_state.get(f"fresh_{market}")
        if batch is None:
            st.info("Press Generate new surfaces to run the saved model.")
            return
        bank = batch["iv"]
        st.success(f"Generated {len(bank)} surfaces in {batch['seconds']:.2f}s on {batch['device']} · M={batch['mix']} · seed={batch['seed']} · {batch['steps']} Heun steps")
        st.caption("Displaying the last successful batch. Press Generate again to apply changed form settings.")
        info = batch["checkpoint"]
        iv = bank[st.slider("Fresh surface index", 0, len(bank) - 1, 0, key=f"fresh_index_{market}_{len(bank)}")]
        st.download_button("Download fresh batch (NPZ)", data.npz_bytes(iv=bank, tenor_days=days, x_grid=x,
                           seed=batch["seed"], steps=batch["steps"], market=market, checkpoint=batch["checkpoint"]),
                           f"fresh_{market}_seed{batch['seed']}.npz", "application/octet-stream")
    st.caption(f"Source: {info}")
    tol = st.selectbox("Live grid-test tolerance", [1e-7, 1e-9, 1e-5], format_func=lambda a: f"{a:g}", key="grid_tol")
    result = data.grid_check(iv, days, x, market, tol)
    for col, (key, values) in zip(st.columns(5), result.items()):
        col.metric(key.replace("_", " ").title(), "Pass" if values[0] else "Fail")
    st.caption("Flags apply to the entire displayed surface, not pointwise failure percentages. Changing this tolerance does not change recorded benchmark tables.")
    display = st.radio("Surface quantity", ["Implied volatility (%)", "Normalised call price"], horizontal=True, key="surface_quantity")
    if display == "Implied volatility (%)":
        z, zlabel = iv * 100, "IV (%)"
    else:
        kap = data.kappa_grid(days, x, market)
        z, zlabel = black_otm(kap, iv * np.sqrt(tau)[:, None]) + np.maximum(1 - kap, 0), "C / (D F)"
    view = st.selectbox("Surface view", ["3D surface", "Heatmap"], key="surface_view")
    if view == "3D surface":
        fig = go.Figure(go.Surface(z=z, x=x, y=days, colorscale="Viridis"))
        fig.update_layout(height=480, scene=dict(xaxis_title=xlabel, yaxis_title="Tenor (days)", zaxis_title=zlabel))
    else:
        fig = go.Figure(go.Heatmap(z=z, x=x, y=days, colorbar_title=zlabel, colorscale="Viridis"))
        fig.update_layout(xaxis_title=xlabel, yaxis_title="Tenor (days)", height=420)
    chart(fig)
    tenor = st.selectbox("Smile tenor (days)", days.tolist(), key=f"smile_tenor_{market}")
    it = days.tolist().index(tenor)
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Scatter(x=x, y=iv[it] * 100, name="Displayed / fitted IV", mode="lines+markers"))
        if observed is not None:
            fig.add_trace(go.Scatter(x=x, y=observed[it] * 100, name="Observed IV", mode="lines+markers"))
        fig.update_layout(title=f"{tenor:g}-day volatility smile", xaxis_title=xlabel, yaxis_title="IV (%)")
        chart(fig)
    with c2:
        atm = np.abs(x - (1 if market == "SPY" else 0)).argmin()
        fig = go.Figure(go.Scatter(x=days, y=iv[:, atm] * 100, name="Displayed / fitted ATM", mode="lines+markers"))
        if observed is not None:
            fig.add_trace(go.Scatter(x=days, y=observed[:, atm] * 100, name="Observed ATM", mode="lines+markers"))
        fig.update_layout(title="ATM term structure", xaxis_title="Tenor (days)", yaxis_title="IV (%)")
        chart(fig)
    st.download_button("Download displayed IV grid (CSV)", pd.DataFrame(iv, index=days, columns=x).to_csv().encode(),
                       f"displayed_{market}_iv_decimal.csv", "text/csv")
    if bank is not None:
        st.subheader("Check an ensemble, not just a favourable surface")
        count = st.select_slider("Surfaces to check", sorted(set(min(a, len(bank)) for a in (16, 100, 500))), key=f"check_count_{market}")
        if st.button("Run batch grid checks", key="batch_check"):
            checked = data.grid_check(bank[:count], days, x, market, tol)
            st.dataframe(pd.DataFrame([{"Constraint": k, "Passes": int(v.sum()), "Tested": count, "Pass (%)": v.mean() * 100} for k, v in checked.items()]), hide_index=True, width="stretch")
            st.caption("First N samples without filtering. Diagnostic subset, distinct from the recorded 5-seed benchmark.")
    st.info("Analytic admissibility is distinct from floating-point inversion and grid interpolation. A past 10-sigma latent stress found 2 numerical failures out of 200; we do not claim numerical infallibility.")
    tip("Rotate the surface and change a sample and tenor. Explain the smile and term structure. Use the mixture slider to demonstrate mixing prices. "
        "Switch to SPY and an adapted baseline, then run a batch check. Generate fresh samples to demonstrate actual saved-model inference.")


def generation(market):
    st.header(f"Generation benchmarks · {market}")
    frame, missing = benchmark(market, BENCH_SIGNATURE)
    if frame.empty:
        st.warning("No benchmark JSON files are available.")
        return
    st.caption("Recorded descriptive comparisons: volatility-point distances; MMD ×1,000. Exact ×3 SD is across three trainings; other SDs generally describe sampling seeds of one training.")
    if missing:
        st.warning("Unavailable experiments are omitted: " + ", ".join(missing))
    models = st.multiselect("Models in comparison", frame["Model"].tolist(), default=frame["Model"].tolist(), key=f"bench_models_{market}")
    selected = frame[frame["Model"].isin(models)]
    main = ["Model", "Task", "W1", "SWD", "SWD SD", "MMD ×1,000", "Q01", "Q99", "Valid (%)"]
    st.dataframe(selected[main], hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.4f") for c in main[2:]})
    table_csv(selected, f"{market}_generation_benchmarks.csv")
    if not selected.empty:
        metric = st.selectbox("Comparison metric", ["SWD", "W1", "MMD ×1,000", "Q99", "W1_level", "W1_term", "W1_skew", "W1_curvature", "Valid (%)"], key="bench_metric")
        uncertainty = st.checkbox("Show available SD bars (different sources of variability)", value=True, key="show_sd")
        error = metric + " SD" if uncertainty and metric in ("SWD", "W1") else None
        chart(px.bar(selected, x="Model", y=metric, color="Task", error_y=error, title=f"{metric}: " + ("higher is better" if metric == "Valid (%)" else "lower is better")))
        with st.expander("All shape, band-coverage and provenance columns"):
            st.dataframe(selected, hide_index=True, width="stretch")
    st.subheader("Strong results supported by these artifacts")
    indexed = frame.set_index("Model")
    comparator = "MRS-J + CFM (Phase 1)" if market == "NIFTY" else "Adapted official latent FM"
    if data.EXACT3 in indexed.index and comparator in indexed.index:
        ours, base = indexed.loc[data.EXACT3], indexed.loc[comparator]
        st.success(f"{100*(1-ours['SWD']/base['SWD']):.1f}% lower recorded SWD than {comparator}: {base['SWD']:.3f} → {ours['SWD']:.3f} vol points. "
                   f"Exact ×3 recorded whole-surface validity: {ours['Valid (%)']:.1f}%.")
    if market == "SPY":
        st.warning("Saved adapted baseline samples have 0% whole-surface validity under this strict 1e−7 battery on the 512-node SPY cube. "
                   "The real cube itself is about 16.6% valid. This is not the original papers' reported result and does not mean every node violates.")
        st.write("DDPM has competitive SWD and lower pooled W1. Exact's small SWD advantage is below its training variability; significant dominance is not established. "
                 "Conditional and unconditional generators solve different tasks. ASD LoRA used only 17 updates versus the reference 200.")
        path = ROOT / "results/spy/reference_eval.json"
        if path.exists():
            with st.expander("Reference sensitivity: persistence and fitted eSSVI projection"):
                rows = [{"Model": label, "SWD vs real": data.mean_sd(r["vs_real_SWD"])[0], "SWD vs eSSVI projection": data.mean_sd(r["vs_projection_SWD"])[0],
                         "Valid (%)": r["discrete_all"]} for label, r in data.read_json(path).items()]
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
                st.caption("Separate equal-n=2,000 experiment. The projection belongs to our decoder family and favours it. Persistence is an essential control.")
    else:
        st.write("Local penalised latent FM has slightly lower SWD than Exact ×3, but lower grid validity. NIFTY grid baselines retain 94.6–97.4% validity. "
                 "NJZB's saved grid validity does not give its family a continuum calendar guarantee.")
    with st.expander("Metric definitions and financial meaning", expanded=True):
        st.markdown("""
| Metric | Meaning |
|---|---|
| W1 ↓ | Pooled-IV Wasserstein distance: overall volatility distribution. |
| SWD ↓ | Distance over projections of entire surfaces: joint geometry. |
| MMD ↓ | RBF-kernel distribution discrepancy; displayed ×1,000. |
| Q01 / Q99 ↓ | Mean nodewise extreme-quantile error: low/high volatility tails, not IV levels. |
| Level / term / skew / curvature W1 ↓ | Distances between distributions of economically meaningful surface shapes. |
| 98% band coverage | Real nodes inside generated pointwise 1–99% bands; not future forecast coverage. |
| Valid (%) ↑ | Whole surfaces passing every grid constraint; distinct from pointwise validity. |
| Resampler control | Samples drawn from the real set; even this has finite-sample error. Its validity is unreported in this table. |
""")
    st.caption("Sources are included in the CSV. Historical aggregates were cross-checked and stored samples audited; this UI does not retrain every baseline. "
               "Published base-paper scores on different markets/tests are not direct head-to-head results and are not mixed into this table.")
    tip("Show both SWD and validity. NIFTY: explain ~58% lower SWD than Phase 1. SPY: show the gap to adapted latent FM alongside DDPM's competitive fidelity. "
        "Say 'our adapted run on this cube', rather than claiming the original paper failed.")


def architecture(market):
    st.header("Architecture, mathematics and capacity experiments")
    st.subheader("Why mixing option prices matters")
    st.latex(r"c(K,T)=\sum_m\omega_m c_m(K,T),\qquad \omega_m\geq0,\quad\sum_m\omega_m=1")
    st.write("Call-price bounds, strike monotonicity, strike convexity and calendar inequalities survive a convex combination when the components share normalisation "
             "and weights are common across strikes and maturities. Our contribution is the architecture; convexity preservation is established mathematics.")
    st.latex(r"w(k,T)=\frac{\theta_T}{2}\left[1+\rho_T\varphi_T k+\sqrt{(\varphi_T k+\rho_T)^2+1-\rho_T^2}\right]")
    st.caption("SSVI/eSSVI component total variance; the global parameter map supplies sufficient admissibility constraints and cross-maturity coupling.")
    st.latex(r"g(k)=\left(1-\frac{kw'}{2w}\right)^2-\frac{(w')^2}{4}\left(\frac1w+\frac14\right)+\frac{w''}{2}\geq0,\qquad\partial_T w(k,T)\geq0")
    st.caption("Butterfly/Durrleman and calendar conditions. The proof applies at represented maturities in exact arithmetic; arbitrary interpolation needs separate checks.")
    st.subheader("Surface VAE → latent flow → exact decoder")
    st.code("IV grid → encoder → z ∈ R⁶\nGaussian noise → learned flow → sampled z\n"
            "z → parameter MLP → constrained eSSVI components\n→ global Black-price mixture → IV inversion", language="text")
    st.latex(r"x_s=(1-s)x_0+s x_1,\qquad\mathcal L_{FM}=\mathbb E\|v_\eta(x_s,s)-(x_1-x_0)\|^2")
    st.write("Heun integration transports noise in latent space. The pricing decoder supplies the static constraint. The descriptive ×3 model and later ×2 risk refits are distinct checkpoints.")
    st.subheader(f"Decoder calibration and VAE capacity · {market}")
    cal, abl = data.calibration_table(ROOT, market), data.ablation_table(ROOT, market)
    if not cal.empty:
        st.dataframe(cal, hide_index=True, width="stretch")
        essvi = cal[cal["Decoder"].str.startswith("eSSVI")]
        if len(essvi) == 3:
            old, new = essvi.iloc[0]["RMSE (vol points)"], essvi.iloc[-1]["RMSE (vol points)"]
            st.success(f"Single → three components: panel RMSE {old:.3f} → {new:.3f} vol points ({100*(1-new/old):.1f}% lower).")
    if not abl.empty:
        st.dataframe(abl, hide_index=True, width="stretch")
        table_csv(abl, f"{market}_ablation.csv")
        chart(px.scatter(abl, x="Reconstruction RMSE", y="SWD", color="Components M", symbol="Latent z", hover_data=["Source key"], title="Single-training capacity ablation: lower left is better"))
    st.caption("Calibration RMSE, VAE reconstruction RMSE and generation SWD measure different things. Ablations use single trainings; the main ×3 table averages three. Historical panel fits are retrospective.")
    st.latex(r"\operatorname{RMSE}_{\mathrm{vol\ points}}=100\sqrt{\frac1N\sum_{i=1}^{N}(\sigma_i^{\mathrm{fit/recon}}-\sigma_i^{\mathrm{observed}})^2}")
    st.caption("Calibration measures the parametric family's fit; reconstruction additionally measures compression through the VAE. Lower RMSE means closer IV at observed nodes, not guaranteed better future risk.")
    st.subheader("Temporal branch and MRS-J")
    st.latex(r"h_t=\operatorname{GRU}([(z_{t-\ell},r_{t-\ell},RV5_{t-\ell},RV22_{t-\ell},VIX_{t-\ell})]_{\ell=20,\ldots,0})")
    st.write("The 21-day unidirectional GRU includes observed day t and predicts t+1 after the close. The repaired risk flow models return and latent increment, "
             "using a shared pre-validation representation and validation-CRPS noise selection.")
    st.write("MRS-J is an established Markov regime-switching compensated-jump model, implemented with differentiable pricing/calibration and parameter-space learning. It is not a newly invented stochastic-process family.")
    st.subheader("Literature and defensible novelty")
    st.dataframe(pd.DataFrame([
        ["SSVI / eSSVI", "Constrained parametric surfaces", "Flexible global price-mixture decoder"],
        ["Ning et al. / Cohen et al.", "Prior constrained generative/SDE modelling", "Our integration; not the first exact generator"],
        ["VolGAN / DDPM / latent FM / ASD", "Neural generation and/or soft controls", "Adapted two-market fidelity/validity study"],
        ["Convex price mixtures", "Existing preservation principle", "Integration with surface VAE and latent flow"],
        ["Risk backtesting", "Established VaR/ES tests", "Multi-book, filtering and failed-history diagnostics"]
    ], columns=["Prior work", "Already known", "Our scoped contribution"]), hide_index=True, width="stretch")
    tip("Use the panel-fit table to explain decoder capacity, then the VAE ablation for compression. SPY's ~1.22 → 0.38 improvement is a fit result. "
        "Present the mixture proposition as justification for the architecture, not a first-ever theorem.")


def risk_study():
    st.header("Four-book VaR / ES backtest · NIFTY")
    st.warning("Previously inspected 554-origin period: repaired runs are retrospective reused-holdout evaluations, not independent future validation. Failed configurations are retained.")
    artifacts = risk_data(RISK_SIGNATURE)
    if not artifacts:
        st.warning("No forecast archives are installed; see README.")
        return
    level = st.selectbox("VaR confidence level", [.99, .975], format_func=lambda a: f"{100*a:g}%", key="risk_level")
    frame = data.risk_rows(artifacts, level)
    frame["Source"] = frame["Source"].map(lambda p: str(Path(p).relative_to(ROOT)))
    st.dataframe(pd.DataFrame(data.BOOK_DETAILS, columns=["Book", "Implemented position", "Financial exposure"]), hide_index=True, width="stretch")
    st.caption("Fixed strikes; aged maturities; joint return/surface repricing; units are index points; 5% carry proxy. No fees, multipliers, liquidity or margin. No corresponding SPY four-book study.")
    names = list(dict.fromkeys(frame["Model / artifact"]))
    chosen = st.multiselect("Risk artifacts in comparison", names, default=names, key="risk_models")
    shown = frame[frame["Model / artifact"].isin(chosen)]
    st.dataframe(shown.drop(columns=["Source"]), hide_index=True, width="stretch", column_config={"Kupiec p": st.column_config.NumberColumn(format="%.6g"), "FZ0": st.column_config.NumberColumn(format="%.4f")})
    table_csv(shown, f"NIFTY_risk_{level:g}.csv")
    st.subheader("Repaired runs: retained outcomes")
    for col, label in zip(st.columns(2), ("Causal memoryless", "Causal history")):
        rows = frame[frame["Model / artifact"] == label]
        if not rows.empty:
            col.metric(label + " · POF non-rejections", f"{(rows['POF result (5%)']=='Not rejected').sum()}/4")
            col.caption("Exceptions: " + ", ".join(map(str, rows["Exceptions"])) + " · book order above")
    with st.expander("Frozen refit protocol and pre-test noise selection"):
        selection_rows = []
        for folder, label in (("memoryless_seed0", "Memoryless"), ("history_seed0", "History")):
            source = ROOT / "results/verified" / folder / "selection.json"
            if source.exists():
                selected = data.read_json(source)
                for noise, scores in selected["scores"].items():
                    selection_rows.append({"Model": label, "Condition noise": float(noise),
                        "Surface CRPS (vol points)": scores["surface_crps"], "Return CRPS (%)": scores["return_crps"],
                        "Selected before test": float(noise) == selected["selected_noise"]})
        if selection_rows:
            st.dataframe(pd.DataFrame(selection_rows), hide_index=True, width="stretch")
        st.caption("Selection minimises the sum of validation surface and return CRPS; no test-book p-value is used by this repaired selector. "
                   "This does not undo earlier test exposure. Both refits use the same pre-validation representation; final risk flows use 6,000 steps and 1,000 scenarios per test origin.")
    st.subheader("Forecasts and actual exception dates")
    choice = st.selectbox("Forecast artifact", names, index=names.index("Causal memoryless") if "Causal memoryless" in names else 0, key="risk_artifact")
    label, status, path, method, result = next(a for a in artifacts if a[0] == choice)
    book = st.selectbox("Book to plot", list(BOOK_NAMES), format_func=lambda b: data.BOOK_LABELS[b], key="risk_book")
    full = data.forecast_frame(path, method, book, level)
    window = st.slider("Visible origin range (plot only)", 0, len(full) - 1, (0, len(full) - 1), key="risk_window")
    plot = full.iloc[window[0]:window[1] + 1]
    fig = go.Figure()
    for col in ("Realised P&L", "Negative VaR", "Negative ES"):
        fig.add_trace(go.Scatter(x=plot["Origin"], y=plot[col], name=col, mode="lines", connectgaps=False))
    hit = plot[plot["Exception"]]
    fig.add_trace(go.Scatter(x=hit["Origin"], y=hit["Realised P&L"], name="VaR exception", mode="markers", marker=dict(color="#ef4444", size=8, symbol="x")))
    fig.update_layout(title=f"{label} · {data.BOOK_LABELS[book]}", yaxis_title="P&L / negative risk forecast (index points)", xaxis_title="Origin date / archived origin index", height=450)
    chart(fig)
    st.caption(f"Protocol: {status} · Method: {method} · Source: {path.relative_to(ROOT)}. Plot zoom never changes the scored period.")
    st.dataframe(full[full["Exception"]], hide_index=True, width="stretch")
    table_csv(full, f"{choice.replace(' ', '_')}_{book}_{level:g}_forecasts.csv")
    st.write("At 99% VaR, about 1% of losses should exceed VaR: 5.54 expected exceptions in 554 days. Too many or too few can be rejected. "
             "Kupiec checks unconditional frequency only; p > 0.05 is non-rejection, not proof of accuracy. ES is mean loss in the forecast tail.")
    st.write("FZ0 jointly scores VaR and ES; lower is better only with comparable units, valid domains and matched dates. Blank scores mean a nonpositive loss-ES "
             "forecast invalidates this form; counts are reported without clipping. Keep/discard rows have different available dates and native denominators. "
             "Do not rank FZ0 across historical and repaired protocols or claim a universal filtering-bias direction.")
    tip("At 99%, memoryless has 7/10/4/11 exceptions; history has 252/187/271/244. Show exception markers and switch to 97.5%. "
        "Memoryless then has four non-rejections, but that is not independent validation. A statically admissible surface can still have incorrect dynamics.")


def validation():
    st.header("Validation, reproducibility and artifacts")
    paths = [ROOT / p for p in ("results/verified/memoryless_seed0/release_verification.json", "results/verified/history_seed0/release_verification.json",
        "protocols/causal_risk_v1.json", "models/manifest.json", "environment/verified-2026-10-20.json", "docs/independent_audit/evidence/remediation_pytest.txt",
        "docs/independent_audit/evidence/remediation_replay.txt", "paper/research_paper/main.pdf")]
    st.dataframe(pd.DataFrame([{"Artifact": str(p.relative_to(ROOT)), "Installed": p.exists(), "Size (KB)": round(p.stat().st_size / 1024, 1) if p.exists() else None} for p in paths]), hide_index=True, width="stretch")
    if st.button("Verify release artifact hashes", key="verify_hashes"):
        checks = []
        for name in ("memoryless_seed0", "history_seed0"):
            run = ROOT / "results/verified" / name
            record = run / "release_verification.json"
            if not record.exists():
                checks.append({"Run": name, "File": "release_verification.json", "Matches": False})
                continue
            for fname, expected in data.read_json(record)["files"].items():
                path = run / fname
                actual = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
                checks.append({"Run": name, "File": fname, "Matches": actual == expected})
        st.dataframe(pd.DataFrame(checks), hide_index=True, width="stretch")
        if all(row["Matches"] for row in checks):
            st.success("All listed files match recorded hashes. This verifies artifact identity, not forecasting validity.")
        else:
            st.error("Missing or changed artifacts: inspect the table before presenting.")
    logs = sorted((ROOT / "docs/independent_audit/evidence").glob("remediation_*.txt"))
    if logs:
        chosen = st.selectbox("Saved verification log", logs, format_func=lambda p: p.name, key="verification_log")
        raw = chosen.read_bytes()
        text = raw.decode("utf-16") if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else raw.decode("utf-8-sig", errors="replace")
        st.code(text[-15000:], language="text")
        st.caption("Saved release evidence, not a fresh test invocation. Run tests again after code changes.")
    st.code("python -m pytest tests -q\npython -m pytest tests/test_dashboard.py -q\npython docs/independent_audit/verify_remediation.py replay\npython scripts/check_tex.py", language="powershell")
    st.subheader("Downloads")
    for rel, label, mime in (("paper/research_paper/main.pdf", "Research manuscript", "application/pdf"), ("README.md", "Master README", "text/markdown"),
        ("REPORT.md", "Project REPORT", "text/markdown"), ("docs/PROFESSOR_DEMO.md", "Professor guide", "text/markdown"),
        ("docs/UI_AUDIT.md", "UI audit", "text/markdown"), ("protocols/causal_risk_v1.json", "Frozen risk protocol", "application/json")):
        path = ROOT / rel
        if path.exists():
            st.download_button("Download " + label, path.read_bytes(), path.name, mime, key=f"download_{path.name}")
    st.caption("Manuscript author/supervisor/email placeholders remain as requested. Kaggle's October 16 ×2 jobs saved weights, then evaluation dtype errors prevented completion "
               "and chained ×3 runs. Older unconditional ×3 results are distinct. This demo launches no training or Kaggle jobs.")
    tip("Use the hash button and replay evidence to show reproducibility. Download the paper and README. Explain why passing software tests is separate from forecasting validation.")


BENCH_SIGNATURE = signature(list((ROOT / "results").rglob("*results*.json")) + list((ROOT / "results/spy").rglob("metrics.json")) + [ROOT / "results/noise_floors.json"])
RISK_SIGNATURE = signature(list((ROOT / "docs/independent_audit/evidence").glob("*.npz")) + list((ROOT / "results/verified").glob("*/forecasts.npz")))
with st.sidebar:
    st.title("ArbFreeIVS")
    st.caption("VJTI · B.Tech Computer Engineering FYP")
    page = st.radio("Demonstration page", PAGES, key="demo_page")
    market = st.selectbox("Market", ["NIFTY", "SPY"], key="market")
    st.checkbox("Show presenter tips", value=True, key="presenter_tips")
    st.caption("Market affects surfaces, generation and ablations. Risk is NIFTY-only.")
    st.divider()
    st.caption("Read-only: recorded artifacts plus optional fresh inference. No training or result rewriting.")
st.title("Arbitrage-free implied volatility surface generation")
st.caption("Exact latent flow matching with global eSSVI price mixtures · NIFTY + SPY")
if page == PAGES[0]:
    overview()
elif page == PAGES[1]:
    surface_lab(market)
elif page == PAGES[2]:
    generation(market)
elif page == PAGES[3]:
    architecture(market)
elif page == PAGES[4]:
    risk_study()
elif page == PAGES[5]:
    validation()
else:
    st.header("Professor walkthrough · 10–15 minutes")
    path = ROOT / "docs/PROFESSOR_DEMO.md"
    if path.exists():
        st.markdown(path.read_text(encoding="utf-8"))
    else:
        st.info("Follow the numbered pages: overview → surface → benchmarks → architecture → risk → artifacts.")
