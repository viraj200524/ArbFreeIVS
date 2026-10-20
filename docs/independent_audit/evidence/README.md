# Evidence index

This directory separates dated audit evidence from remediation verification.

- `risk_all_c5a5ee1.npz` and `risk_all_441868e.npz`: historical forecast snapshots, with the associated original JSON reports.
- `memoryless_forecast.npz`, `history-refit_forecast.npz`, `saved-history_forecast.npz`: independent audit reruns of three different historical model contracts. The original score JSONs preserve the old clipped-FZ0 diagnostic; current scoring recomputes from arrays and flags invalid score domains.
- `sample_batteries.json`, `checkpoints.json`, `all_checkpoint_inventory.json`: saved-sample numerical checks and checkpoint architecture/hash inventories.
- `pricer_live.txt`, `*_standalone.txt`: prior audit pricing and standalone-test execution logs.
- `main.pdf`, `main.txt`, `latex_*.txt`, `tex_static_check.txt`: the pre-remediation manuscript snapshot and compilation diagnostics, retained as historical evidence.
- `remediation_pytest.txt`, `remediation_unittest.txt`: unified suite runs after the fixes.
- `remediation_interfaces.txt`, `remediation_wheel_import.txt`: executable Notebook 07, dashboard, and isolated package checks.
- `remediation_train_memoryless.txt`, `remediation_train_history.txt`: full fixed-budget replacement runs. Their causal bundles/forecasts and manifests are in `results/verified/`.
- `remediation_gpu_interrupted.txt`, `remediation_*profile.txt`: interrupted GPU VAE attempt and timing-only CPU profiles. That attempt produced no validation/test output. The execution change was recorded before replacement-run evaluation; no model hyperparameter was chosen from these timings.
- `remediation_replay.txt`: saved-model replay, artifact-score consistency and overwrite-rejection checks.
- `remediation_latex_pass*.txt`, `remediation_tex_check.txt`: corrected manuscript build and reference/asset checks.

Raw agent conversation exports, full third-party PDF text extractions, temporary wheel installations and page-render PNGs remain local and are excluded from Git. The dated arbitration report identifies the inspected source locations and the claims supported by them. The numerical evidence above does not make reused test dates an independent holdout.
