"""Build the self-contained HTML results report: python scripts/build_report.py

Every figure comes from the result files, so nothing on the page is typed by hand. Output:
    report/index.html      full offline document (no network needed; open it directly)
    --fragment PATH        the same page without the document wrapper, for hosted publishing
Fonts are read from report/fonts/ and embedded.
"""
from pathlib import Path
import argparse
import base64
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from niftyvol import dashboard as d  # noqa: E402
from niftyvol.publication import risk_artifacts  # noqa: E402
from niftyvol.risk import BOOK_NAMES  # noqa: E402

REPORT = ROOT / "report"
N_LIVE = {"NIFTY": 300, "SPY": 100}
GROUPS = {"Exact LFM ×3 (3 trainings)": ("ours", "Exact LFM ×3"), "Exact LFM ×2": ("ours2", "Exact LFM ×2"),
          "NJZB + VAE (local)": ("ning", "Ning et al. recipe: NJZB + VAE"), "NJZB + CFM (local)": ("ning", "NJZB + flow matching"),
          "Local penalised latent FM": ("bajalica", "Bajalica-style latent FM (local build)"),
          "Adapted official latent FM": ("bajalica", "Bajalica et al. latent FM (official code)"),
          "MRS-J + CFM (Phase 1)": ("phase", "MRS-J + flow matching (Phase 1)"), "MRS-J + VAE (Phase 1)": ("phase", "MRS-J + VAE (Phase 1)"),
          "eSSVI ×2 parameter CFM": ("phase", "eSSVI ×2, flow on parameters"),
          "Empirical resampler (control)": ("control", "Real data resampled (noise floor)")}
METRICS = ("SWD", "W1", "MMD ×1,000", "Q01", "Q99", "W1_level", "W1_term", "W1_skew", "W1_curvature")
# Published in arXiv:2608.00616v2 on SPX 2020-2023; W1/SWD converted from decimals to vol points.
PUBLISHED = {"source": "Bajalica, Brooks, Ben Tahar, Liu, arXiv:2608.00616v2", "data": "SPX, Jan 2020 – Dec 2023, 1,000 surfaces, 32 × 16 grid",
             "rows": [["Latent FM", 0.283, 0.697, 1.56, 90.8], ["Diffusion", 0.694, 0.782, 8.72, 46.7],
                      ["VolGAN", 3.447, 2.960, 22.99, 69.7], ["VolGAN raw", 0.287, 0.491, 2.57, 32.1]], "data_compliance": 51.2}


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else round(float(value), 6)
    if isinstance(value, np.integer):
        return int(value)
    return value


def bench_rows(market):
    frame = d.generation_table(ROOT, market)[0]
    rows = []
    for _, r in frame.iterrows():
        group, name = GROUPS.get(r["Model"], ("other", r["Model"].replace("Adapted ", "").replace("limited ", "")))
        row = {"key": r["Model"], "name": name, "group": group, "task": r["Task"], "valid": r["Valid (%)"], "swd_sd": r.get("SWD SD"), "w1_sd": r.get("W1 SD")}
        row.update({m: r.get(m) for m in METRICS})
        rows.append(row)
    return rows


def bank_payload(market):
    days, x = (d.read_npz(d.grid_paths(ROOT, market))[k] for k in ("tenor_days", "x_grid"))
    sources = dict(d.sample_sources(ROOT, market))
    banks = []
    # SPY quotes are OptionsDX-derived and not redistributable, so only generated SPY surfaces are embedded;
    # the page shows the recorded audit results for the SPY market row.
    extra = [("Observed market grids", None)] if market == "NIFTY" else []
    for label, path in list(sources.items()) + extra:
        arr = d.observed_grids(ROOT, market)[0] if path is None else d.read_npz(path)["iv"]
        rows = np.linspace(0, len(arr) - 1, min(N_LIVE[market], len(arr))).round().astype(int)    # banks can be day-ordered
        sub = np.ascontiguousarray(arr[rows], dtype=np.float64)
        group = {"Exact LFM ×3": "ours", "Exact LFM ×2": "ours2", "Observed market grids": "control"}.get(label, GROUPS.get(label, ("other",))[0])
        name = GROUPS.get(label, (None, label))[1]
        banks.append({"label": name, "group": group, "n": len(sub), "total": len(arr), "b64": base64.b64encode(sub.tobytes()).decode()})
    return {"days": days.tolist(), "x": x.tolist()}, banks


def fits(market):
    grid = d.read_npz(d.grid_paths(ROOT, market))
    level = np.nanmean(grid["iv_mkt"], axis=(1, 2))
    picks = {"Stress peak": int(np.nanargmax(level)), "Calmest day": int(np.nanargmin(level)), "Latest day": len(level) - 1}
    out = []
    for name, i in picks.items():
        out.append({"name": name, "date": str(grid["dates"][i])[:10], "fit": np.round(grid["iv_fit"][i], 5).tolist(),
                    "mkt": [[None if not np.isfinite(v) else round(float(v), 5) for v in row] for row in grid["iv_mkt"][i]]})
    return out


def risk_payload():
    artifacts = risk_artifacts(ROOT)
    rank = {name: i for i, name in enumerate(d.RISK_DISPLAY)}
    artifacts = sorted(artifacts, key=lambda a: rank.get(a[0], 99))
    models, series = [], {}
    panel = d.read_npz(d.grid_paths(ROOT, "NIFTY"))["dates"]
    dates = None
    for label, status, path, method, result in artifacts:
        cells = {}
        for level in (.99, .975):
            frame = []
            for book in BOOK_NAMES:
                r = result["books"][book][str(level)]["methods"][method]
                frame.append({"k": r["k"], "n": r["n"], "p": r["kupiec_LR_p"][1], "fz0": r["fz0"], "bad": r["fz0_domain_failures"]})
            cells[str(level)] = frame
        models.append({"key": label, "name": d.RISK_DISPLAY[label], "status": status, "cells": cells})
        if label in ("Causal memoryless", "Causal history", "Historical FHS", "Historical memoryless"):
            per = {}
            for book in BOOK_NAMES:
                for level in (.99, .975):
                    f = d.forecast_frame(path, method, book, level)
                    if dates is None:
                        origin = f["Origin"].to_numpy()
                        origin = panel[origin] if np.issubdtype(origin.dtype, np.integer) else origin
                        dates = [str(v)[:10] for v in origin]
                    per[f"{book}|{level}"] = {"pnl": np.round(f["Realised P&L"], 1).tolist(), "var": np.round(f["Negative VaR"], 1).tolist(),
                                              "es": np.round(f["Negative ES"], 1).tolist()}
            series[label] = per
    return {"books": [d.BOOK_LABELS[b] for b in BOOK_NAMES], "book_keys": list(BOOK_NAMES), "details": d.BOOK_DETAILS,
            "models": models, "series": series, "dates": dates}


def fresh_summary():
    path = ROOT / "results/benchmark_fresh_draws.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for market, models in data.items():
        rows = {}
        groups = {"Exact LFM ×3 (3 trainings)": [v for k, v in models.items() if k.startswith("Exact")]}
        groups.update({k: [v] for k, v in models.items() if not k.startswith("Exact")})
        for label, runs in groups.items():
            means = {m: [float(np.mean([s[m] for s in run])) for run in runs] for m in ("W1", "SWD", "valid")}
            rows[label] = {m: float(np.mean(v)) for m, v in means.items()}
            rows[label]["swd_seed_sd"] = float(np.mean([np.std([s["SWD"] for s in run]) for run in runs]))
            rows[label]["draws"] = sum(len(run) for run in runs)
        out[market] = rows
    return out


def basepaper_payload():
    """Base-paper protocol (Ning et al. 2023): best setting of each base-paper model, our models, empirical control."""
    out = {}
    for market in ("NIFTY", "SPY"):
        f = ROOT / "results/basepaper" / market.lower() / "basepaper_results.json"
        if not f.exists():
            continue
        R = json.loads(f.read_text(encoding="utf-8"))
        rows = []
        for model, name in R.get("_base_best", {}).items():
            r = R[name]
            setting = f"β={r['beta']:g}, z={r['latent']}" if "beta" in r else (f"k={r['latent']}" if "latent" in r else "")
            rows.append(dict(model=f"{model} (Ning et al.)" if model != "Empirical" else "Empirical training set",
                             group="control" if model == "Empirical" else "base", W1=r["W1_ning"][0], W1_sd=None,
                             SWD=r["SWD"][0], valid=r["valid_all"][0], cal=r["valid_calendar"][0],
                             conditional=model.endswith("CVAE"), setting=setting))
        ours = {}
        for n, r in R.items():
            if not n.startswith("_") and r.get("group") == "ours":
                ours.setdefault((r["model"], bool(r.get("conditional"))), []).append(r)
        for (model, cond), rs in ours.items():
            w = [r["W1_ning"][0] for r in rs]
            rows.append(dict(model=model.replace("x3", "×3").replace("x2", "×2") + " (ours)", group="ours",
                             W1=sum(w) / len(w), W1_sd=(float(np.std(w)) if len(w) > 1 else None),
                             SWD=sum(r["SWD"][0] for r in rs) / len(rs), valid=sum(r["valid_all"][0] for r in rs) / len(rs),
                             cal=sum(r["valid_calendar"][0] for r in rs) / len(rs), conditional=cond,
                             setting=f"{len(rs)} training{'s' if len(rs) > 1 else ''}"))
        rows.sort(key=lambda r: r["W1"])
        meta = R["_meta"]
        out[market] = dict(rows=rows, n_train=meta["n_train"], n_test=meta["n_test"], real_valid=R["_real_test"]["valid_all"],
                           split="train before 1 July 2024" if market == "NIFTY" else "train 2020–2021, test 2022–2023",
                           grid="6 × 9" if market == "NIFTY" else "16 × 32")
    return out


def payload():
    audit = json.loads((ROOT / "results/benchmark_audit.json").read_text(encoding="utf-8"))
    for market in audit:                      # bank-level detail stays in the JSON; the page needs the summary
        for row in audit[market]["models"].values():
            row["validity"].pop("battery_1e-7", None)
    floors = d.read_json(ROOT / "results/noise_floors.json")
    grids, banks, calib, ablation = {}, {}, {}, {}
    for market in ("NIFTY", "SPY"):
        grids[market], banks[market] = bank_payload(market)
        grids[market]["fits"] = fits(market) if market == "NIFTY" else []
        calib[market] = d.calibration_table(ROOT, market)[["Decoder", "RMSE (vol points)"]].values.tolist()
        ablation[market] = d.ablation_table(ROOT, market)[["Components M", "Latent z", "Reconstruction RMSE", "SWD"]].values.tolist()
    reference = d.read_json(ROOT / "results/spy/reference_eval.json")
    persistence = {k: d.mean_sd(v["vs_real_SWD"]) for k, v in reference.items()}
    verified = {name: d.read_json(ROOT / "results/verified" / name / "selection.json") for name in ("memoryless_seed0", "history_seed0")}
    return clean({"bench": {m: bench_rows(m) for m in ("NIFTY", "SPY")}, "audit": audit, "fresh": fresh_summary(), "published": PUBLISHED,
                  "floors": {m: {k: v for k, v in floors[m].items()} for m in floors}, "grids": grids, "calib": calib, "ablation": ablation,
                  "risk": risk_payload(), "persistence": persistence, "selection": {k: v["selected_noise"] for k, v in verified.items()},
                  "data_audit": d.read_json(ROOT / "data/processed/audit_NIFTY.json"),
                  "basepaper": basepaper_payload()}), banks


def font_css():
    faces = (("Bricolage Grotesque", "BricolageGrotesque.woff2", "500 800"), ("IBM Plex Sans", "IBMPlexSans.woff2", "400 600"),
             ("IBM Plex Mono", "IBMPlexMono-400.woff2", "400"), ("IBM Plex Mono", "IBMPlexMono-500.woff2", "500"))
    rules = []
    for family, name, weight in faces:
        data = base64.b64encode((REPORT / "fonts" / name).read_bytes()).decode()
        rules.append(f"@font-face{{font-family:'{family}';font-weight:{weight};font-style:normal;font-display:swap;"
                     f"src:url(data:font/woff2;base64,{data}) format('woff2')}}")
    return "\n".join(rules)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fragment", help="also write the page without the document wrapper")
    args = parser.parse_args()
    data, banks = payload()
    template = (REPORT / "template.html").read_text(encoding="utf-8")
    page = (template.replace("/*__FONTS__*/", font_css())
            .replace("/*__DATA__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
            .replace("/*__BANKS__*/null", json.dumps(banks, ensure_ascii=False, separators=(",", ":"))))
    doc = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
           '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">\n</head>\n<body>\n' + page + "\n</body>\n</html>\n")
    (REPORT / "index.html").write_text(doc, encoding="utf-8")
    print("report/index.html", round(len(doc) / 2**20, 2), "MB")
    if args.fragment:
        Path(args.fragment).write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
