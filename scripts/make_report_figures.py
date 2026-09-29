"""Render every figure used in REPORT.md and collect the numbers quoted there.

Outputs: figures/report/*.png and results/report_stats.json.   Run from anywhere:
    python scripts/make_report_figures.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from niftyvol import eda  # noqa: E402

OUT = ROOT / "figures" / "report"
OUT.mkdir(parents=True, exist_ok=True)
eda.style()
stats = {}


def save(name, fig_stats):
    fig, st = fig_stats
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    stats[name] = st
    print("saved", name)


d = eda.load(ROOT, raw=True)
save("eda_01_liquidity", eda.liquidity(d))
save("eda_02_term_structure", eda.term_structure(d))
save("eda_03_smiles", eda.smiles(d))
save("eda_04_skew_vs_vix", eda.skew_vs_vix(d))
save("eda_05_pca", eda.pca_changes(d))
save("eda_06_leverage_returns", eda.leverage_and_returns(d))
save("eda_07_fit_quality", eda.fit_quality(d))

res = eda.load_results(ROOT)
save("res_01_calibration_errors", eda.calibration_errors(res))
save("res_02_fit_examples", eda.fit_examples(res))
save("res_03_regime_paths", eda.regime_paths(res, d["feat"]))
save("res_04_generation_summary", eda.generation_summary(res))
train = res["cal"]["MRSJ"]["dates"] < np.datetime64("2024-07-01")
mkt = res["cal"]["MRSJ"]["iv_mkt"][train]
mkt = mkt[np.all(np.isfinite(mkt), (1, 2))]
save("res_05_quantile_smiles", eda.quantile_smiles(res, mkt))
save("res_06_risk_summary", eda.risk_summary(res))

stats["audit"] = d["audit"]
(ROOT / "results" / "report_stats.json").write_text(json.dumps(stats, indent=1, default=float))
print(json.dumps({k: v for k, v in stats.items() if k != "audit"}, indent=1, default=float))
