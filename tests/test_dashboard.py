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


def ui():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not app.exception, [e.message for e in app.exception]
    return app


def clean(app):
    assert not app.exception, [e.message for e in app.exception]
    assert not app.error, [e.value for e in app.error]


def goto(app, number):
    app.radio(key="demo_page").set_value(app.radio(key="demo_page").options[number - 1]).run()
    clean(app)


def test_every_page_both_markets_and_benchmark_filters():
    app = ui()
    for market in ("NIFTY", "SPY"):
        app.selectbox(key="market").set_value(market).run()
        for page in range(1, 8):
            goto(app, page)
        goto(app, 3)
        app.multiselect(key=f"bench_models_{market}").set_value([]).run()
        clean(app)
        app.multiselect(key=f"bench_models_{market}").set_value([d.EXACT3]).run()
        for metric in app.selectbox(key="bench_metric").options:
            app.selectbox(key="bench_metric").set_value(metric).run()
            clean(app)
    goto(app, 6)
    app.button(key="verify_hashes").click().run()
    clean(app)
    assert "match recorded hashes" in app.success[0].value


def test_surface_controls_baselines_fit_blend_and_fresh_generation():
    app = ui()
    for market in ("NIFTY", "SPY"):
        app.selectbox(key="market").set_value(market).run()
        goto(app, 2)
        app.radio(key="surface_source").set_value("Stored generated samples").run()
        app.checkbox(key="blend").check().run()
        for weight in (0., .5, 1.):
            app.slider(key="blend_weight").set_value(weight).run()
            clean(app)
        app.selectbox(key="surface_view").set_value("Heatmap").run()
        app.radio(key="surface_quantity").set_value("Normalised call price").run()
        for tolerance in (1e-9, 1e-5, 1e-7):
            app.selectbox(key="grid_tol").set_value(tolerance).run()
            clean(app)
        last_tenor = d.read_npz(d.grid_paths(ROOT, market))["tenor_days"][-1].item()
        app.selectbox(key=f"smile_tenor_{market}").set_value(last_tenor).run()
        app.button(key="batch_check").click().run()
        clean(app)
        for label in app.selectbox(key="stored_model").options:
            app.selectbox(key="stored_model").set_value(label).run()
            clean(app)
        app.radio(key="surface_source").set_value("Observed vs fitted date").run()
        for mix in (1, 2, 3):
            app.selectbox(key="fitted_mix").set_value(mix).run()
            clean(app)
        app.slider(key=f"fit_date_{market}").set_value(app.slider(key=f"fit_date_{market}").max).run()
        clean(app)
        app.radio(key="surface_source").set_value("Generate fresh samples").run()
        app.selectbox(key="fresh_n").set_value(8)
        app.select_slider(key="fresh_steps").set_value(16)
        next(b for b in app.button if b.label == "Generate new surfaces").click().run()
        clean(app)
        assert "Generated 8 surfaces" in app.success[0].value


def test_risk_controls_every_artifact_book_and_level():
    app = ui()
    goto(app, 5)
    for level in (.99, .975):
        app.selectbox(key="risk_level").set_value(level).run()
        for name in app.selectbox(key="risk_artifact").options:
            app.selectbox(key="risk_artifact").set_value(name).run()
            clean(app)
        for book in BOOK_NAMES:
            app.selectbox(key="risk_book").set_value(book).run()
            clean(app)
    app.slider(key="risk_window").set_value((10, 100)).run()
    clean(app)
    app.multiselect(key="risk_models").set_value([]).run()
    clean(app)
