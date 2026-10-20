# Streamlit demonstration audit — 21 October 2026

## Outcome

The previous `app.py` was a functional artifact viewer, but it was not a complete FYP defense interface. It showed two aggregate generation summaries rather than baseline tables; the surface explorer used stored NIFTY ×2 samples only; it lacked fresh checkpoint inference, panel-fit comparisons, capacity ablations, an exception-date drilldown, a presentation narrative and UI interaction regressions.

The revised app has seven numbered pages and a market selector. It is suitable for demonstrating the implemented prototype, including negative findings and the limits of the comparisons. It does not launch training, tune test outcomes, write benchmark files or claim production risk readiness.

## Coverage review

| Area | Previous interface | Current interface |
|---|---|---|
| Project story | Title and brief caveats | Problem, contribution, architecture pipeline, three phases, grid/data inventory and NIFTY input-audit numbers |
| Markets | NIFTY stored-surface explorer | NIFTY/SPY surface, generation and ablation pages; clearly NIFTY-only risk |
| Surface models | One stored Exact ×2 bank | Exact ×3/×2 and all six available SPY adapted baseline banks |
| Actual inference | Absent | Saved unconditional checkpoints, M=1/2/3, sample count, seed, Heun steps, CPU/CUDA; actual decoded batch and export |
| Price mixing | Correct common-weight price blend | Retained, explicit endpoint behavior and admissible-input condition; baseline blends are not portrayed as repairs |
| Calibration | Absent | Observed/fitted date and component controls; nodewise fit RMSE; panel tables including NIFTY MRS-J/NJZB |
| Visual diagnostics | Surface and smile | 3D/heatmap, IV/call-price modes, smile, ATM term structure, per-constraint flags and batch checks |
| Generation metrics | Exact aggregate fields only | 11 NIFTY / 9 SPY rows including controls, W1/SWD/MMD/tail/shape/band/validity metrics, available SDs, charts, sources and CSV |
| Capacity studies | Absent | Five M/z ablations per market; calibration/reconstruction/generation distinctions |
| Baseline fairness | Short caveat | Conditional/unconditional tasks, different training budgets, original-paper versus adapted-run distinction, persistence/projection controls |
| Risk | Artifact table and single VaR plot | All installed artifacts/books/levels, expected exceptions, native denominators, POF outcomes, FZ0 domain flags, VaR/ES curves, exception markers/rows and CSV |
| Selection provenance | Brief causal statement | Frozen-protocol explanation and actual pre-test validation CRPS/noise choices |
| Scientific explanation | Mixture/history equations | eSSVI, Durrleman/calendar, mixture, flow objective, GRU inputs, MRS-J and scoped novelty |
| Verification | PDF download | Artifact inventory, live hash checks, dated saved logs, reproducibility commands, paper/README/REPORT/guide/protocol downloads |
| Teaching narrative | Absent | Presenter tips and an in-app 10–15 minute guide with questions/answers |

## Numerical and comparison safeguards

`niftyvol/dashboard.py` separates numerical/data operations from Streamlit presentation. Benchmark means come from JSON; risk statistics are recomputed from saved forecast and realised-P&L arrays. Missing experiments are omitted with warnings. Tables are not manually transcribed.

- **MMD units:** NIFTY generation-v2 JSON already stores the displayed ×1,000 convention; Phase 1 NIFTY and SPY store raw MMD. The adapter normalizes them once. Regression tests compare both Exact ×3 rows against source aggregates.
- **Uncertainty:** Exact ×3 uses SD across three independent trainings; other benchmark SDs generally reflect repeated sampling of one training. The UI labels this distinction instead of treating error bars as a matched significance test.
- **No invented control validity:** the resampler JSON contains distances but no validity field. Its table validity is blank. The separately documented real SPY cube validity is approximately 16.6%.
- **Mixtures:** normalized OTM prices are mixed before IV inversion; common intrinsic value makes this equivalent to mixing calls. Weight 0/1 returns the corresponding IV input exactly. A mixture of invalid baseline inputs has no preservation guarantee.
- **Correct grids:** NIFTY uses `log(K/F)/sqrt(T)` coordinates; SPY uses the cube's `K/S` convention with zero carry for this battery. The checker dispatches to the appropriate existing battery and explicitly rejects nonfinite/nonpositive IV.
- **Fresh inference:** actual saved VAE, flow and latent-scaler weights are restored; local sampling seeds and a forked RNG prevent changing a caller's CPU/CUDA random state. No optimizer runs. Exports retain the actual batch settings; form changes require Generate again.
- **Risk signs/levels:** a VaR exception is `-realised_P&L > VaR`. The plot uses negative VaR/ES against realised P&L. Tests match plotted hit counts and available denominators against actual scored arrays for every artifact/book at 99% and 97.5%.
- **No filtered success:** batch checks use the first N samples. Plot zoom never changes the scored backtest period. Unsupported all-book success, hypothetical macro shifts and invented delta-book labels are absent.
- **FZ0:** undefined positive-loss-ES domains remain undefined and their counts remain visible. Different historical/repaired protocols and native/common dates prevent a naive ranking.
- **Read-only:** model/result files are not rewritten; new demo draws remain in session memory and optional user downloads.

## Strong results shown with the necessary scope

1. NIFTY Exact ×3 SWD ≈0.178±0.004 versus Phase 1 MRS-J+CFM ≈0.428: about **58% lower** recorded SWD.
2. SPY Exact ×3 SWD ≈0.159±0.024 versus the adapted public-code latent-FM run ≈0.924: about **83% lower** in this experiment. This is not a comparison to the original paper's different published data/test result.
3. SPY decoder calibration RMSE ≈1.22 → 0.38 vol points with one → three components: about **69% lower**. This is panel fit, not future forecasting error.
4. Recorded normal-regime Exact ×3 whole-surface validity is 100% in both market aggregates. Numerical stress failures and the repaired memoryless forecast run's 99.9989% numerical validity remain documented; no universal finite-precision guarantee is claimed.

Counterevidence is equally visible: local NIFTY latent FM has slightly lower SWD, SPY DDPM has lower pooled W1 and competitive SWD, and the repaired history risk configuration fails all four books. Historical test reuse, unequal budgets and descriptive benchmark limits are retained.

## Verification performed

The existing `viraj` environment and local RTX 3050 GPU were used. Initial automated review passed 11 dashboard tests; coverage was then expanded to 16 dashboard cases. The complete project suite passed **62 tests in 42.09 seconds**; the saved output is [dashboard_full_suite_2026-10-21.txt](verification/dashboard_full_suite_2026-10-21.txt). After the final UI edits, all **16 dashboard cases passed again in 28.94 seconds**; see [final interaction output](verification/dashboard_interactions_2026-10-21.txt).

Automated Streamlit interaction coverage includes:

| Controls | Checked behavior |
|---|---|
| Numbered navigation, market selector | Every page in NIFTY and SPY renders without Streamlit exceptions |
| Baseline selection | Every available stored SPY/NIFTY sample source loads; generation empty filters and Exact-only filters work |
| Benchmark metric | Every offered metric renders, including validity and shape distances |
| Mix weight | 0, 0.5 and 1 work; numerical tests verify exact endpoints and admissible normal mixtures |
| Heatmap, call-price mode, tenor | Alternative surface rendering and tenor changes render |
| Tolerance, batch-check button | All three tolerance values and batch diagnostics execute |
| Observed/fitted mode | M=1/2/3 and the final panel date render |
| Fresh-generation button | Actual saved-model inference executes from the form in both markets |
| Component checkpoints | M=1/2/3 for each market restore and sample; repeated seed is identical, changed seed changes draws; CPU fallback and export roundtrip also checked |
| Risk artifact/book/level | All artifact choices, all four books and both levels render; numerical counts match the score arrays |
| Risk plot range/empty comparison | Zoom and empty filters render without changing forecast scoring |
| Hash-check button | Every listed release file matches its recorded SHA-256 |

Direct GPU inference additionally generated eight NIFTY and eight SPY ×3 surfaces with seed 7 / 16 Heun steps; every one passed the normal grid battery. These are diagnostic batches, not new multi-seed benchmark estimates. The local Streamlit server health endpoint returned HTTP 200 / `ok`.

**Verification limit:** no browser or native UI surface was available to the session's computer-use tools. Therefore browser screenshots, 3D drag/zoom, final display-size layout and an actual browser download click were not visually verified. Streamlit AppTest exercises Python widget reruns and underlying chart creation; numerical export roundtrip is tested. Before the meeting, manually open the app, rotate one 3D surface, check table readability at the presentation resolution and download one CSV/PDF. This is the remaining screen-level rehearsal, not an unreported model or code failure.

## Files and reproducibility

- `app.py`: presentation and widgets.
- `niftyvol/dashboard.py`: artifact adapters, correct units/grid dispatch, price mixing, saved-model inference and risk-series preparation.
- `tests/test_dashboard.py`: numerical and multi-page interaction regressions.
- `docs/PROFESSOR_DEMO.md`: full talk track, control sequence, expected results and viva questions; displayed inside the app.
- `docs/independent_audit/verify_remediation.py`: its interface smoke check now navigates the seven-page app.

```powershell
python -m pytest tests/test_dashboard.py -q
python -m pytest tests -q
python -m streamlit run app.py
```

Model weights, frozen risk forecasts, research-paper results and the pre-existing timing-only modification in `results/challenger_m1_2_empirical_results.json` were not changed by this UI work.
