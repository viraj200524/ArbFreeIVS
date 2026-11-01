"""Financial-unit and interaction regressions for the research demonstration."""
from pathlib import Path

import numpy as np
import pytest

from niftyvol import dashboard as d
from niftyvol.publication import risk_artifacts
from niftyvol.risk import BOOK_NAMES

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("market", ["NIFTY", "SPY"])
def test_recorded_metrics_have_consistent_units_and_provenance(market):
    table, missing = d.generation_table(ROOT, market)
    assert not missing
    ours = table.set_index("Model").loc[d.EXACT3]
    folder, key = ("generation_v2", "ExactLFM_ESSVIx3_z6_complete_fm512_3trainings") if market == "NIFTY" else ("spy", "SPY_ExactLFM_ESSVIx3_z6_fm512_3trainings")
    raw = d.read_json(ROOT / f"results/{folder}/gen_results_v2.json")[key]
    assert ours["MMD ×1,000"] == pytest.approx(raw["MMD"]["mean_over_trainings"] * (1 if market == "NIFTY" else 1000))
    assert ours["SWD"] == raw["SWD"]["mean_over_trainings"]
    assert ours["SWD SD"] == raw["SWD"]["sd_over_trainings"]
    assert ours["Valid (%)"] == 100
    assert all((ROOT / p).exists() for p in table["Source"])
    control = table.set_index("Model").loc["Empirical resampler (control)"]
    assert np.isnan(control["Valid (%)"])
    assert len(d.ablation_table(ROOT, market)) == 5


def test_missing_experiments_are_not_fabricated(tmp_path):
    table, missing = d.generation_table(tmp_path, "SPY")
    assert table.empty and missing
    assert not d.sample_sources(tmp_path, "SPY")
    assert d.calibration_table(tmp_path, "SPY").empty


@pytest.mark.parametrize("market", ["NIFTY", "SPY"])
def test_price_mixture_preserves_endpoints_and_normal_samples(market):
    grid = d.read_npz(d.grid_paths(ROOT, market))
    bank = d.read_npz(next(iter(d.sample_sources(ROOT, market).values())))["iv"]
    a, b = bank[0], bank[137]
    args = grid["tenor_days"], grid["x_grid"], market
    np.testing.assert_array_equal(d.price_blend(a, b, 1, *args), a)
    np.testing.assert_array_equal(d.price_blend(a, b, 0, *args), b)
    blend = d.price_blend(a, b, .5, *args)
    assert d.grid_check(blend, *args)["all"].item()
    invalid = blend.copy()
    invalid[0, 0] = np.nan
    assert not d.grid_check(invalid, *args)["all"].item()
    with pytest.raises(ValueError):
        d.price_blend(a, b, 1.1, *args)


def test_risk_plot_exceptions_match_actual_array_scores_at_both_levels():
    artifacts = risk_artifacts(ROOT)
    for level in (.99, .975):
        rows = d.risk_rows(artifacts, level)
        assert len(rows) == 4 * len(artifacts)
        for label, status, path, method, result in artifacts:
            for book in BOOK_NAMES:
                series = d.forecast_frame(path, method, book, level)
                score = result["books"][book][str(level)]["methods"][method]
                assert series["Exception"].sum() == score["k"]
                assert series["Forecast available"].sum() == score["n"]
                assert len(series) == 554


@pytest.mark.parametrize("market", ["NIFTY", "SPY"])
@pytest.mark.parametrize("mix", [1, 2, 3])
def test_fresh_saved_model_inference_is_deterministic_and_isolates_rng(market, mix):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.get_rng_state().clone()
    cuda_state = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    first, checkpoint = d.sample_exact(ROOT, market, mix, 8, 7, 16, device)
    np.testing.assert_array_equal(torch.get_rng_state(), state)
    if cuda_state is not None:
        np.testing.assert_array_equal(torch.cuda.get_rng_state(), cuda_state)
    again, _ = d.sample_exact(ROOT, market, mix, 8, 7, 16, device)
    changed, _ = d.sample_exact(ROOT, market, mix, 8, 8, 16, device)
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, changed)
    assert np.isfinite(first).all() and (first > 0).all()
    assert checkpoint.exists()


def test_cpu_inference_and_export_roundtrip():
    from io import BytesIO
    values, _ = d.sample_exact(ROOT, "NIFTY", 3, 8, 7, 16, "cpu")
    exported = d.npz_bytes(iv=values, seed=7, market="NIFTY")
    with np.load(BytesIO(exported), allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["iv"], values)
        assert archive["seed"].item() == 7
        assert archive["market"].item() == "NIFTY"


def test_registry_and_integrity_checks_cover_saved_models():
    registry = d.model_registry(ROOT)
    assert {"NIFTY", "SPY"} <= {row["Market"] for row in registry}
    assert all(row["Path"].exists() for row in registry)
    checks = d.verify_artifacts(ROOT)
    assert checks and all(row["Matches"] for row in checks)
    observed, dates = d.observed_grids(ROOT, "NIFTY")
    assert len(observed) == len(dates) and np.isfinite(observed).all()


PAGES = ("Overview", "Surface Generator", "Surface Explorer", "Arbitrage Validator", "Benchmarks",
         "Model Architecture", "Risk Engine", "System & Artifacts")


def ui():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def clean(app):
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def goto(app, page):
    app.radio(key="page").set_value(page).run()
    clean(app)


def test_every_page_both_markets_and_benchmark_filters():
    app = ui()
    labels = app.radio(key="page").options
    assert len(labels) == len(PAGES) and all(label.endswith(page) for label, page in zip(labels, PAGES))
    for market in ("NIFTY", "SPY"):
        app.selectbox(key="market").set_value(market).run()
        for page in PAGES:
            goto(app, page)
        goto(app, "Benchmarks")
        app.multiselect(key=f"bench_models_{market}").set_value([]).run()
        clean(app)
        app.multiselect(key=f"bench_models_{market}").set_value([d.EXACT3]).run()
        for metric in app.selectbox(key="bench_metric").options:
            app.selectbox(key="bench_metric").set_value(metric).run()
            clean(app)
    goto(app, "System & Artifacts")
    app.button(key="verify_hashes").click().run()
    clean(app)
    assert "match recorded hashes" in app.success[0].value


def test_no_presenter_or_professor_text_in_console():
    source = (ROOT / "app.py").read_text(encoding="utf-8").lower()
    assert "professor" not in source and "presenter" not in source


def test_explorer_validator_and_fresh_generation():
    app = ui()
    for market in ("NIFTY", "SPY"):
        app.selectbox(key="market").set_value(market).run()
        goto(app, "Surface Explorer")
        app.radio(key="surface_source").set_value("Price-space mixture").run()
        for weight in (0., .5, 1.):
            app.slider(key="blend_weight").set_value(weight).run()
            clean(app)
        app.radio(key="exp_view").set_value("Heatmap").run()
        app.radio(key="exp_quantity").set_value("Normalised call price").run()
        clean(app)
        last_tenor = d.read_npz(d.grid_paths(ROOT, market))["tenor_days"][-1].item()
        app.selectbox(key=f"exp_tenor_{market}").set_value(last_tenor).run()
        clean(app)
        app.radio(key="surface_source").set_value("Model samples").run()
        for label in app.selectbox(key="stored_model").options:
            app.selectbox(key="stored_model").set_value(label).run()
            clean(app)
        app.radio(key="surface_source").set_value("Market vs fitted").run()
        for mix in (1, 2, 3):
            app.selectbox(key="fitted_mix").set_value(mix).run()
            clean(app)
        app.select_slider(key=f"fit_date_{market}").set_value(0).run()
        clean(app)
        goto(app, "Arbitrage Validator")
        for tolerance in (1e-9, 1e-5, 1e-7):
            app.selectbox(key="grid_tol").set_value(tolerance).run()
        app.button(key="batch_check").click().run()
        clean(app)
        table = app.dataframe[0].value.set_index("Source")
        assert table.loc["Exact LFM ×3", "All constraints"] == 100
        assert table.loc["Observed market grids", "All constraints"] < 100
        goto(app, "Surface Generator")
        app.selectbox(key="fresh_n").set_value(8)
        app.select_slider(key="fresh_steps").set_value(16)
        next(b for b in app.button if b.label == "Generate new surfaces").click().run()
        clean(app)
        assert "Generated 8 surfaces" in app.success[0].value


def test_risk_controls_every_artifact_book_and_level():
    app = ui()
    goto(app, "Risk Engine")
    for level in (.99, .975):
        app.selectbox(key="risk_level").set_value(level).run()
        for name in app.selectbox(key="risk_artifact").options:
            app.selectbox(key="risk_artifact").set_value(name).run()
            clean(app)
        for book in BOOK_NAMES:
            app.selectbox(key="risk_book").set_value(book).run()
            clean(app)
    app.multiselect(key="risk_models").set_value([]).run()
    clean(app)
