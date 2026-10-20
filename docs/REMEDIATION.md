# Remediation release — 20 October 2026

This release implements the five authorized corrections after the independent audit. It preserves historical failures and makes current outputs traceable. It does not claim that software fixes guarantee passing financial backtests or journal acceptance.

| Area | Implemented change | Evidence |
|---|---|---|
| Empirical integrity | Remove invented history rows and universal success badges. Generate risk tables, notebook and dashboard from actual forecasts. Correct SPY three-training MMD. Preserve failed artifacts. | `niftyvol/publication.py`, Notebook 07, README and REPORT |
| Provenance and evaluation | Separate explicit train/evaluate commands, new output directories and method IDs; restore exact VAE/encoder/flow/scalers/axes; checkpoint/data/source hashes; inventory only existing exports. | `niftyvol/checkpoints.py`, `risk_pipeline.py`, run manifests |
| Causal forecasting | Independent fitting-date calibration; representation frozen before validation; fit-only filling/scalers; purge crossing targets; pre-test validation noise selection; no test-based retuning. | `niftyvol/causal.py`, frozen `protocols/causal_risk_v1.json`, regression tests |
| Engineering | Working packaged CLI entry points, explicit encoder/decoder casts, restored test dtype, executable notebook, artifact-backed dashboard and correct price-space blend. | Unified pytest, notebook/AppTest and isolated wheel logs |
| Financial/paper accuracy | Correct GRU inputs/window, listed-maturity proof scope, literature attribution, baseline budgets, fixed-x book definitions and simplified pricing limits. Flag FZ0 domain failures; withdraw equivalence, universal filtering-bias and all-book claims. | Corrected TeX/PDF, generated tables, README/REPORT |

The full run uses the existing `viraj` environment: CUDA on the local RTX 3050 for calibration, flow training and backtesting, and CPU for VAE optimisation. Timing-only profiling found about 0.034 seconds per CPU VAE step; the many small GPU inversion kernels were substantially slower. The incomplete GPU VAE attempt was stopped before any validation/test output. The full 1,200-epoch budget, architecture, boundaries, noise grid and scenario counts were preserved and the execution amendment was recorded before the replacement run. It freezes a shared representation on 1,087 pre-validation dates and uses 1,027 fitting pairs, 257 validation pairs, 1,285 refit pairs and 554 historical test origins. See the exact generated result tables in README and REPORT. Noise selection is performed before test forecasting and the outcomes are reported for every book at both levels.

The existing test period was previously inspected and tuned against. Its repaired evaluation is explicitly `retrospective_reused_holdout`; no available dataset has been represented as a new untouched assessment. A new future holdout, matched conditional baseline experiments, broader training seeds and a stronger interpolation/pricing study remain research work if the paper is to make forecasting or deployment claims. FYP closure can instead report these limits and negative results honestly.

Verification commands, run from the repository root:

```powershell
python -m pip install -e ".[dev,dashboard]"
python -m pytest tests -q
python docs/independent_audit/verify_remediation.py wheel
python docs/independent_audit/verify_remediation.py interfaces
python docs/independent_audit/verify_remediation.py replay
python scripts/make_results_v2.py
python scripts/update_verified_docs.py
python scripts/check_tex.py
python docs/independent_audit/verify_remediation.py paper
```

The wheel check installs into an isolated temporary target and executes outside the checkout. The replay check restores both new bundles, verifies the first eight days bit-for-bit under identical sampling settings, recomputes all book/level statistics from full forecast arrays, and checks overwrite rejection. Notebook 07 decodes 100 actual samples and recomputes actual risk metrics. Formula-only Kupiec unit examples remain clearly identified as such.

Completed verification: **46 pytest tests passed**, **42 unittest cases passed**, **5 notebook code cells executed**, **5 dashboard tabs rendered with no exceptions**, and both console functions loaded from the isolated wheel. Both saved bundles reproduced the first eight test days bit-for-bit; all full-period statistics matched recomputation from their forecast arrays, and both evaluation pipelines rejected output overwrites. Both LaTeX passes completed; the corrected PDF has **10 pages**, no undefined references or overfull boxes, and its rendered pages were visually reviewed. The GPU/replay/PDF outputs are stored in `docs/independent_audit/evidence/remediation_*.txt`. The environment package versions and four baseline source revisions are recorded in `environment/verified-2026-10-20.json`.

The completed runs produced these results, without further test-based tuning:

| Frozen run | 99% exceptions: straddle / reversal / calendar / tail put (each out of 554) | 99% Kupiec non-rejections at 5% | 97.5% Kupiec non-rejections at 5% |
|---|---|---|---|
| Causal memoryless | 7 / 10 / 4 / 11 | 3 of 4 | 4 of 4 |
| Causal 21-day history | 252 / 187 / 271 / 244 | 0 of 4 | 0 of 4 |

The history configuration is a failed experiment. The memoryless tail-put p-value is 0.03985 at 99%; neither configuration supports an all-book 99% success claim. Non-rejection at 97.5% is not evidence of independent forecasting validation. The finite-precision whole-surface battery reports 99.9989% validity for the memoryless run and 100% for history; the analytic decoder proof must not be confused with numerical infallibility. Nonpositive loss-ES forecasts invalidate the positive-loss FZ0 score on the affected comparisons and are recorded rather than clipped. See the generated README/REPORT tables and saved JSON for the complete counts, p-values and domain failures.

The old risk dispatcher is archived for historical reproducibility. Existing `results/risk_v2/` artifacts are retained and not relabelled as causal forecasts. New bundles live under `results/verified/`. Raw private agent transcripts, temporary wheel installations and page renderings are excluded from the GitHub release; numeric evidence and the dated audit remain included.

At the user's request, the manuscript retains clearly marked author, supervisor and email placeholders. Complete them with the team's confirmed information and target-venue format before journal submission. No live Kaggle jobs were submitted during this remediation. Kaggle's completed training and subsequent evaluation failure remain accurately documented.
