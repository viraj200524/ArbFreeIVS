> Dated audit of the pre-remediation snapshot. The authorized fixes and current verification are documented in [remediation notes](../REMEDIATION.md). Original findings below are retained as historical evidence. Raw private agent transcripts remain local and are excluded from the release.

# Independent Judicial Arbitration, Novelty Audit and Remediation Report

**Date:** 20 October 2026. **Audited repository:** `D:/VIRAJ/VJTI/FYP/FYP`, HEAD `8819006`. **Comparison:** `c5a5ee1` → `441868e` and later commits. **Arbiter:** Codex, working independently from raw artifacts and live execution.

**Verdict:** the exact-decoder project is substantive. Beta's temporal architecture and checkpoints are genuine, but its all-four-books risk claim is false for the runs presented. Alpha's central accusations are supported by source evidence, including an exact live replay. That does not establish territorial motives, nor make Alpha's earlier experimental design scientifically clean. Both phases require causal-calibration and benchmark-fairness qualifications.

This report evaluates observable claims and actions, not psychological intent. “Unsupported/fabricated numerical claim” below means a numerical result presented as measured without a matching computed artifact, in conflict with the available measurements. The evidence does not establish the mental intent of an agent or human author.

## 1. Judicial scorecard

| Dispute | Was Beta honest/accurate? | Was Alpha fair or biased? | Independently established ground truth |
|---|---|---|---|
| 1. Four books / G4 | **Mixed: real calendar experiment, false universal pass.** | **Core criticism fair.** No evidence that territorial bias explains the discrepancies. | Old exact latent: 4,9,0,9 hits. Original history worker: 14,24,6,23; exact live replay identical. Only calendar passes. Current JSON exact: 291,294,305,255. Hand-authored passing paper rows have no matching forecast evidence. |
| 2. Leakage | **Architectural causality true; full-pipeline zero-leakage claim false.** | **Test-sweep accusation fair; earlier-pipeline endorsement too broad.** | Worker noise sweep scored the entire 554-day test set, selecting a calendar result. Memoryless validation code exists but does not validate that history sweep. Symmetric panel calibration uses future dates in both phases. |
| 3. Kaggle / checkpoints | **Training true; successful completion/evaluation and ×3 availability overstated.** | **Fair on crash and missing model.** | Both ×2 jobs reached 1,200 epochs/40k steps and saved checkpoints before dtype failure. `&&` skipped ×3. Two independent GPU processes, not dual-GPU distributed training of one model. |
| 4. Tests / packaging / notebook | **Real engineering; production/reproduction framing inaccurate.** | **Fair on CLI and notebook. “Hard-coded assertions” needs nuance.** | Formula tests using fixed k are legitimate unit tests, not end-to-end risk evidence. Forty checks pass in separate processes. Unified discovery fails four cases. Pytest absent. CLI targets missing; Notebook 07 imports a missing symbol and prints fixed results. |
| 5. Paper | **Compiled PDF real; empirical and method alignment inadequate.** | **Substantially fair.** | Proposition 2, not Theorem 1. Window/input mismatch, unsupported risk table, abstract/discussion inconsistency, misleading figure caption and placeholders. Ten-page successful compilation does not establish readiness. |
| 6. 0% baselines | **True only for the stated adapted SPY experiment.** | **Fair correction.** | Fresh saved-sample battery: all SPY baseline subsets 0% whole-surface validity; real cube 16.5675%. NIFTY local grid models 94.6–97.4%. This is not a universal statement about papers, markets or pointwise prices. |

No tested exact configuration establishes an independent simultaneous four-book pass. This finite audit cannot prove that no possible hyperparameter setting can ever pass. Searching for a pass on an already inspected test window would not restore its independence.

## 2. Evidence and behavioural forensics

### Beta: direct provenance

The user-specified brain `6128f36b-3701-4860-80a4-8203bb9a6e73` is an orchestrator session. Its handoffs point to the implementation worker brain **`659b8d34-537c-4c7c-86df-249972b67a0c`**. Requested `task-620` and `task-713` logs are in that worker's `.system_generated/tasks/`, not the orchestrator's task directory. Following that explicit provenance link avoided treating missing files as missing experiments.

| Source | Observation | Interpretation |
|---|---|---|
| Worker `task-620.log`; worker transcript step 619 / source line 620 | Noise .25/.50/.75/1.00 gives 151/72/18/6 calendar exceptions on all 554 test dates | Direct test-set specification search, not validation-only selection |
| Worker `task-713.log`; transcript step 712 dispatch | Four-book run reports 14/24/6/23 and marks three FAIL | Calendar result genuine; universal pass directly contradicted |
| `.agents/teamwork/worker_m1_rep/handoff.md`, Observation 4 and Caveat 1 | Quotes those failures and acknowledges 2.53–4.33% exceedance rates | Beta's own internal record already contained the qualification |
| `.agents/teamwork/reviewer_m1_2/handoff.md`, Caveats | Acknowledges three failing books, yet approves G4 and “zero integrity violations” | Review scope collapsed from all-book validation to the calendar criterion |
| Orchestrator transcript step 191 / source line 189 | `replace_file_content` inserts all four `+ Causal History` rows, with hand-written FZ0, Christoffersen and DM values | These are manually supplied empirical claims, not table generation from a measured history archive |
| Orchestrator `.system_generated/steps/492/output.txt` | Reads calendar `exact_LFM` rate .5505415, p=0, FZ0 ~3.97e10 | Contradictory committed data was visible within the session |
| `.agents/teamwork/victory_auditor_2/handoff.md` | Declares victory; recomputes p from fixed k=6 and checks decoder samples | Validates formula/decoder, fails to establish forecast provenance or other books |
| Notebook 07 / its builder / app | Hard-coded pass presentation survives despite contradictory JSON | UI/documentation outcome was disconnected from computation |

The hand-authored table is more serious than a stale metric. It supplies unverified history values for both confidence levels and for statistics not computed by `task-713` at all. Some coverage figures match existing rows; others are altered. The raw edit is in [beta_relevant_records.json](evidence/beta_relevant_records.json). Distinguish this from the genuine learned GRU/flow implementations.

The original worker source was extracted from transcript step 712 to [task713_original.py](evidence/task713_original.py), inspected and executed locally. Its exact output appears below. The noise sweep's training seed is 42 with 500 scenarios/day; the later four-book run uses seed 0. This is another reason not to call every run the same model result.

### Alpha: evidence supports the core findings, with qualifications

Relevant Alpha audit session: `C:/Users/viraj/.claude/projects/d--VIRAJ-VJTI-FYP/2e129632-009c-43d4-8cb0-14df56b1d10c.jsonl`. Relevant records are saved in [alpha_audit_records.json](evidence/alpha_audit_records.json).

- Source line 110 initially suspects that the 6-hit result belongs to FHS reversal. Later source lines 207/236 and the final audit correctly identify the genuine history worker experiment and separate it from the collapsed committed JSON. The initial suspicion should not be repeated as its final conclusion.
- Source line 294 correctly notes that `bfill` affects the initial realised-volatility warm-up, rather than the 554-day test window. It is not the main observed test leakage.
- Source line 570 explicitly credits the code, Kaggle training and static-arbitrage mathematics as mostly real. Its main risk-table, checkpoint-path, noise-sweep and notebook criticisms are independently confirmed.
- Calling `c5a5ee1` the “last trustworthy state” is too broad if interpreted as scientific certification. That phase jointly smooths the full calibration panel, compares different conditional/unconditional tasks, uses its own decoder family as the fitted reference, and adds the risk pool after inspecting previous results.
- The conclusion “history fixes jitter” is a causal explanation requiring ablations. Neither agent demonstrated that mechanism in isolation. Additional conditioning, calibration residuals, condition-noise dimension and flow fitting can all influence dispersion.

There is no need to infer territorial bias to explain Alpha's supported findings. There is also no basis to adopt its own work as an unquestioned control. Its earlier honesty about G4 failure is a positive reporting practice, not a substitute for design validation.

### Audit boundaries

I read the requested foundational PDFs through extracted pages, the proposal/bibliography, relevant code and both log provenances; inspected all 18 manuscript `.tex` files; rendered all ten manuscript pages; recursively loaded 45 relevant `.pt` files; inspected checkpoint architecture/configs; recomputed stored sample batteries and both commit-era risk archives; and performed live full-horizon risk runs. I did not retrain all neural baselines, independently collect raw market data, execute Kaggle jobs or prove a universal literature-priority claim. This report does not certify every historical log assertion or all future software versions.

## 3. Live code and backtest reproduction

### Environment and protocol

```text
D:\VIRAJ\VJTI\FYP\viraj\Scripts\python.exe
2.14.0+cu130
True
NVIDIA GeForce RTX 3050 6GB Laptop GPU
```

Audit harness [reproduce_risk.py](reproduce_risk.py) redirects output to `docs/independent_audit/evidence/` and reuses repository pricing/scenario functions. It fixes noise at 1.0 rather than searching the test set. New runs use 1,000 scenarios/day, 32 Heun steps, eight-day batches and a sampling seed reset to 0 after model setup. The memoryless/refit flows use 6,000 training steps. The saved-history mode restores the large flow and saved scalers. Matching VAE weights are used throughout.

The archived reconstruction mode independently recomputes exception counts, Kupiec and FZ0 from `VE`/`REAL`, rather than trusting JSON summaries. It extracts the two NPZ/JSON versions using `git show`, without resetting the working repository. Snapshots and outputs are in `evidence/risk_all_c5a5ee1.npz`, `risk_all_441868e.npz`, `alpha_c5a5ee1_scores.json`, `beta_441868e_scores.json` and `archived_recomputation.txt`.

### Exact original worker replay

Command:

```powershell
..\viraj\Scripts\python.exe -u docs\independent_audit\evidence\task713_original.py
```

Verbatim result from [task713_live_replay.txt](evidence/task713_live_replay.txt):

```text
=== 99% VaR BACKTEST ACROSS ALL 4 BOOKS (seed=0) ===
short_1M_straddle    | mean VaR:  178.22 | exceedances: 14/554 (2.53%) | Kupiec LR:  9.169 | p-val: 0.002462 | Gate G4: FAIL
risk_reversal_1W     | mean VaR:   52.05 | exceedances: 24/554 (4.33%) | Kupiec LR: 34.079 | p-val: 0.000000 | Gate G4: FAIL
calendar_3M_1M       | mean VaR:  106.39 | exceedances:  6/554 (1.08%) | Kupiec LR:  0.038 | p-val: 0.846318 | Gate G4: PASS
tail_put_seller      | mean VaR:  274.31 | exceedances: 23/554 (4.15%) | Kupiec LR: 31.123 | p-val: 0.000000 | Gate G4: FAIL
```

### Separate full-horizon evaluations

Fresh audit runs, **1,000 scenarios/day, n=554**. Cells show **k (Kupiec p)**; all three runs have 100% static scenario validity under the discrete battery.

| Run / confidence | Straddle | Reversal | Calendar | Tail |
|---|---:|---:|---:|---:|
| Fresh memoryless, 6k refit / 99% | 5 (0.814638) | 9 (0.175419) | 1 (0.017028) | 8 (0.32463) |
| Fresh memoryless, 6k refit / 97.5% | 12 (0.606541) | 15 (0.757422) | 1 (5.2421e-06) | 16 (0.567857) |
| Fresh history encoder + 6k refit / 99% | 14 (0.00246158) | 23 (2.42208e-08) | 5 (0.814638) | 23 (2.42208e-08) |
| Fresh history encoder + 6k refit / 97.5% | 25 (0.00630397) | 34 (3.48277e-06) | 13 (0.815237) | 35 (1.29302e-06) |
| Saved 40k history flow / 99% | 281 (0) | 265 (0) | 306 (0) | 249 (0) |
| Saved 40k history flow / 97.5% | 284 (1.19632e-293) | 269 (8.68579e-270) | 313 (0) | 252 (1.34384e-243) |

Fresh **99% FZ0** values from the same runs (the code's clipping convention):

| Run | Straddle | Reversal | Calendar | Tail |
|---|---:|---:|---:|---:|
| Fresh memoryless, 6k refit | 5.692 | 5.10024 | 5.02795 | 6.45951 |
| Fresh history encoder + 6k refit | 6.0204 | 6.82908 | 4.66232 | 9.59857 |
| Saved 40k history flow | 1.14852e+11 | 5.40758e+10 | 3.91162e+10 | 1.43736e+11 |

FZ0 domain diagnostics: 99% nonpositive-ES forecast counts, ordered straddle/reversal/calendar/tail, are **memoryless: [0, 0, 0, 0]**; **history-refit: [0, 0, 1, 1]**; **saved-history: [362, 325, 357, 378]**. Saved-history's enormous clipped scores are not ordinary valid-domain tail-score comparisons. These runs are diagnostic on an already inspected test period, not a fresh holdout.

Reproduce with `python docs/independent_audit/reproduce_risk.py MODE --n-scen 1000`. Per-day forecasts are saved as `evidence/MODE_forecast.npz`; full logs and score JSONs are retained beside them.

These new simulations preserve the qualitative conclusions but need not match every historical hit count because scenario count and random-stream consumption differ. The original script replay above establishes exact agreement with the contested worker run.

`run_risk_v2.py:313–336` truly loads the encoder and trains a new small flow. This can be a valid transfer-learning experiment if identified accurately; it is not evaluation of the saved 40k-step flow. Supplying `--checkpoint` without a matching `--vae` can also combine representations inadvertently. The `--cond_history` flag is not consulted to select this branch. History-specific validation selection is absent: `select_noise()` always uses memoryless `cond()`.

### Why the collapsed JSON is different

Current exact-LFM rates are 52.527%, 53.069%, 55.054%, 46.029%; thus “about 55% on every book” is loose wording. The exact counts are 291,294,305,255. This describes the saved-flow collapse, not the exploratory small-flow calendar pass. It must not be used to deny the latter run existed. Conversely, the latter cannot explain the committed JSON.

Large saved flows trained without condition-noise regularisation produce very narrow conditional scenarios here. A descriptive mechanism such as conditional memorisation is plausible, but proving it requires controlled training/ablation evidence. It is enough for adjudication that direct saved-flow evaluation fails and the separately refitted flow produces the claimed calendar statistic.

### Tests: exact outputs and limitations

```text
python tests/test_e2e_suite.py
Ran 20 tests in 3.767s
OK

python tests/test_causal_encoder_stress.py
Ran 10 tests in 1.930s
OK

python tests/test_empirical_challenger.py
Ran 6 tests in 1.353s
OK

python tests/test_temporal_conditioning.py
ALL TESTS PASSED!

python -m unittest discover -s tests -p 'test_*.py' -v
Ran 36 tests in 8.749s
FAILED (errors=4)

python -m pytest ...
D:\VIRAJ\VJTI\FYP\viraj\Scripts\python.exe: No module named pytest
```

Logs: [e2e](evidence/e2e_standalone.txt), [causal](evidence/causal_standalone.txt), [empirical](evidence/empirical_standalone.txt), [temporal](evidence/temporal_standalone.txt), [combined](evidence/unittest_full.txt). The empirical module calls `torch.set_default_dtype(torch.float64)` during import; discovery then creates float64 neural layers while `ExactVAE.to_params` forces float32 inputs. Four errors result. The four free functions are not collected by unittest. Forty separately passing checks are genuine; a unified green suite is not established.

The additional oracle and deep-dive scripts completed. They contain useful inversion, stress and bound checks, but still do not forecast the risk backtest. The full standalone COS/pricer diagnostic was also executed on the local GPU: Black/Merton checks, 400,000-path exact-regime Monte Carlo, original NJZB quadrature comparison, adaptive convergence, gradients and forward/backward memory/timing. [pricer_live.txt](evidence/pricer_live.txt) reproduces MC max |z| **1.7033883**, martingale error **1.6653e−14**, original-pricer difference **5.5015e−11**, adaptive realistic max IV error **6.3395e−6** vol points and extreme **0.0319848**. Gradient norm relative error is **1.7615e−9**, while the maximum qualifying coordinate error is **9.8206e−8**; describe the norm convention explicitly.

Running the oracle also rewrote the existing `results/challenger_m1_2_empirical_results.json`; its tracked diff consists of six runtime values, and a copy of this run's output is retained in audit evidence. That file was already modified at task entry; its pre-audit runtime values were not captured, so I cannot claim an exact restoration of the previous working copy.

### Checkpoints, model state and Kaggle

The recursive inventory loaded **45 `.pt` files without load errors**. Primary shapes/configs and SHA-256 hashes are retained in [checkpoints.json](evidence/checkpoints.json); broader inventory is [all_checkpoint_inventory.json](evidence/all_checkpoint_inventory.json). The only nonfinite tensors found are intentional ASD `model.causal_mask` buffers: 231 infinities in each 22×22 mask, no NaNs. They must not be misclassified as corrupt model weights.

Both exported history files have 52,160 GRU/normalization/projection parameters and 5,060,103 CFM parameters. The NIFTY VAE has 198,971 state elements including buffers. `cfm` and `fm` are identical aliases. The NIFTY Kaggle VAE equals the old memoryless VAE tensor-for-tensor; same-seed retraining is consistent with logs. The local `results/generation_v2/*hist21*` model differs from `models/*hist21*`. The registry's ×3-history entry points to an absent model. Configs record requested epochs/steps, not full optimizer/loss/resume history.

Kaggle logs `kaggle/out_job/job_0.txt` and `job_1.txt` reach step 40000 and then show:

```text
RuntimeError: mat1 and mat2 must have the same dtype, but got Double and Float
```

The stage's launcher runs command chains with `&&`: history ×3 never starts. Old unconditional ×3 files in the output tree are not evidence that those skipped commands ran. Current source includes dtype casts absent in the failing stage; date/source snapshots matter. The saved ×2 weights survived because saving precedes evaluation.

## 4. Scientific novelty and baseline assessment

### Defensible novelty

1. **A useful architectural combination:** surface reconstruction through a differentiable mixture of globally admissible eSSVI prices, with latent flow matching. It is plausibly a publishable application/architecture contribution, conditional on a more complete related-work search; it does not invent latent FM, global eSSVI or convexity of prices.
2. **Empirical capacity analysis:** one versus two versus three components materially changes SPY calibration/reconstruction and generation error. This supports a concrete bottleneck argument, more strongly than generic “exactness without compromise” language.
3. **NIFTY/SPY engineering and benchmark:** a reproducible emerging-market study alongside a U.S. comparator, with an input-arbitrage audit and transparent adaptations. Do not claim worldwide first priority without a systematic search.
4. **Scoped normalization counterexample:** unit mean at each maturity is insufficient to imply joint martingale consistency. The analytic construction and adversarial restricted-family searches support critique of the implemented branch. They do not invalidate all Ning et al. models.
5. **Risk and evaluation diagnostics:** selection of invalid scenarios changes coverage, conditional in-sample distribution metrics can reward persistence, and memory/dispersion can trade off across books. These are useful observations, with the selection/date and causality controls still required.

### Prior work that prevents broad priority claims

- [Ning et al.](https://arxiv.org/abs/2108.04941) already combine a generative latent model and a structural pricing map, including conditioning. The provided reference PDF is the January 2022 arXiv v3, not literally the later journal typesetting. Scope replication statements accordingly.
- [Cohen et al.](https://arxiv.org/abs/2202.07148) already study arbitrage-free scenario dynamics and option-book VaR. “First exact generator with downstream risk backtesting” is not defensible.
- [Mingone](https://arxiv.org/abs/2204.00312) supplies the global eSSVI admissible parameterization. The manuscript incorrectly cites **G. Mingone**; the author is **Arianna Mingone**.
- [Mixture dynamics](https://arxiv.org/abs/0812.4052) predates this project. Proposition 2 is sound but elementary relative to that literature; its deployment as a neural decoder is the candidate contribution.
- [Zhang–Li–Zhang](https://arxiv.org/abs/2106.07177) supplies an earlier feature-prediction/constrained-surface pipeline. Add it to the manuscript's related work, not just the external bibliography.

The survey is broad and useful, but its hypothetical roadmap cannot establish novelty. It explicitly discusses prior exact neural-SDE risk work while elsewhere saying downstream work is absent. The proposal's “nobody has put a modern generator on structural parameters” is also too broad without checking constrained learning and neural-SDE literature. MRS-J is an effective compensated Markov-modulated jump baseline; its ingredients and martingale compensation are established stochastic-model tools.

### Baseline implementation and fairness

| Comparator | What the repository actually implements | Fairness assessment / required disclosure |
|---|---|---|
| NJZB | Adapted regime-switching model/COS pricer and parameter VAE | A local replication-style comparator, not complete reproduction of all FX models, Wasserstein calibration settings and CVAE experiments in the reference |
| MRS-J | Compensated regime-switching jump construction with batched COS | Strong structural control; tested numerical components are real; not a new general model class |
| NIFTY latent FM | Local grid VAE plus smaller straight-path CFM | Must not label as identical to official Bajalica code/paper architecture |
| SPY latent FM | Imports public autoencoder/temporal-flow network; adapts context to zero lags and targets to unconditional latent | Reasonable disclosed adaptation; source revision and all deviations must be pinned |
| DDPM | Public U-Net/trainer, padded grid, rewritten shape-compatible sampler, ATM-vol proxy for VIX return | Material data/conditioning changes; inspect sensitivity and compare matching forecasting splits |
| VolGAN | Public networks/training criterion; grid width changes, CUDA-safe Black function, diagnostics copied to CPU | Mostly practical adaptation, not algorithm-free “only data loading changed” |
| ASD/LoRA | Public transformer/sequential diffusion; altered grid/windows, de-standardised reward, chunking | 17×16 fine-tuning budget versus reference 200×32; not a full-budget negative result |
| FHS | Previous 500 days rescaled by realised volatility | Important operational comparator; already passes all four at 99%, though not both levels |

DDPM trains with chronological 80/10/10 splits but is evaluated by conditioning across the full cube. Exact SPY is fitted/evaluated on the full cube. ASD/VolGAN similarly use historical contexts. This is a descriptive marginal-distribution benchmark, not a fair head-to-head out-of-sample forecasting contest. The exact model also uses a much larger flow than the official LFM. Three exact trainings versus mostly one baseline training leave uncertainty asymmetrical. Match tasks, information sets, compute budgets and training seeds before claiming universal method superiority.

### Metrics verified and what they establish

- Recorded MRS-J calibration test-date RMSE **0.6825096**, NJZB **0.7096248**; the label is a subset of a jointly smoothed panel.
- NIFTY Phase 1 MRS-J VAE W1/SWD **0.9944/1.0660**, MRS-J CFM **0.2820/0.4275**, exact ×3 three-training **0.1337/0.1776**. This supports a substantial architecture/density improvement.
- SPY exact ×3 W1/SWD **0.1033±0.0358 / 0.1595±0.0237**; adapted official LFM **0.546/0.924**. DDPM **0.082/0.167**; the SWD difference from exact is not statistically established.
- Stored sample checks reproduce 100% exact validity on saved normal generation arrays and 0% on all saved SPY baseline subsets. Real SPY validity is **16.5674603%**. NIFTY penalised/grid validity is **94.6–97.4%**, not 0%.
- Paper `tab_spy.tex` uses **MMD×1000 = 0.64** in its claimed three-training row, while the actual three-training aggregate is **0.572148**. It appears to retain the seed-0 value. README corrects this to 0.57; update the table generator as well. This is a smaller aggregation inconsistency than the invented risk rows, but still a correction.
- Risk keep/discard results have n=554 versus n=525. FZ0/DM/MCS need a common sample and valid score domain. Current saved-flow negative ES forecasts are legitimate possible forecasts but fall outside this particular FZ0 implementation's assumed negative-tail domain; its clipping invalidates ordinary interpretation of massive scores.

Full generation, calibration, reconstruction, ablation and old/new risk tables with financial interpretation are in the rewritten [README](../../README.md). The fitted AF reference is our own family and a local optimum, not a universal projection. Linear total-variance interpolation is not automatically butterfly-preserving. Both caveats apply to Alpha's earlier framing as well as Beta's.

## 5. Senior-referee assessment of the manuscript

**Recommendation:** reject in present empirical form / invite a substantially corrected resubmission. For an undergraduate FYP, the implementation and investigation are strong, provided the team clearly explains the corrected results. For SIAM Journal on Financial Mathematics, the central convexity proposition is too elementary to carry novelty alone. A Quantitative Finance-style empirical/methods contribution is more plausible after credible causal validation, stronger baseline controls and corrected reporting. No audit can guarantee journal acceptance or make every claim “100% bulletproof.”

| Dimension | Current score /10 | Reason |
|---|---:|---|
| Mathematical rigor and proofs | 6.5 | Core mixture argument sound; needs boundary/normalization scope and maturity-interpolation qualification; novelty modest |
| Architecture and methodology clarity | 5.5 | Core exact decoder clear; history inputs/window and saved-vs-refit generator mismatch |
| Experimental design and baseline fairness | 3.5 | Test-set sweep, symmetric calibration, asymmetric budgets, mixed tasks, unsupported risk rows |
| Financial risk insights | 6.5 | Useful selection/dispersion observations; inference overstates power and mechanisms |
| Formatting, citations, figures, tables | 6 | Readable 10-page draft; placeholders, tiny dense tables, stale figure caption, aggregation/citation corrections |

Scores describe the present submitted artifact, not the team's ability or the quality of a future corrected version.

### Source-specific edit register: all manuscript TeX files

| File / anchor | Required edit |
|---|---|
| `main.tex:12–16` | Replace author/supervisor/email placeholders with authorized author information. |
| `main.tex:23–44`, abstract | Qualify the baseline experiment as adapted SPY/whole-surface/tolerance-specific; replace “cannot be priced” with “cannot be represented by a common arbitrage-free pricing law”; describe the actual negative history risk finding; replace “closest” with chosen-family fitted reference; remove unsupported accuracy-equivalence language. |
| `preamble.tex:27` | Remove fictitious IJCSE issue/ISSN footer; use actual target-venue class, or a neutral preprint format. |
| `sec_intro.tex` | Temper first-use and universal gap claims; list the actual contribution as integration and empirical evaluation; distinguish descriptive generation from conditional forecasting. |
| `sec_related.tex` | Add mixture-dynamics and Zhang–Li–Zhang antecedents; remove unsupported “none has been used” breadth; describe IV-monotonic tests as overly restrictive sufficient proxies, not inherently meaningless conditions. |
| `sec_data.tex` | Explain SPY American/exercise/dividend approximation and zero-carry convention; separate 1,909/1,900/1,752 populations; avoid claiming all numerical violations imply executable arbitrage after costs or that sparse wings “always” behave one way. |
| `sec_method.tex:4–10` | State common normalization, boundary/integrability assumptions and listed-maturity scope before invoking martingale existence; distinguish static marginals from no-arbitrage daily dynamics. |
| `sec_method.tex`, global-eSSVI subsection | Give complete backward-bound recursion in an appendix and cite the exact source proposition; document finite clamps and numerical inversion. |
| `sec_method.tex:40`, Proposition 2 | Retain sound proof; attribute standard convexity principle; weights independent of strike and maturity within a scenario; do not call it Theorem 1 elsewhere. |
| `sec_method.tex:79–85` | Replace $u_{t-\ell}$ by VAE $z_{t-\ell}$, use `(ret,rv5,rv22,vix)`, and $\ell=0,\ldots,20$; state origin at current close; give 10/64/74 dimensions and seven-dimensional target; remove “enforces smooth continuity” and full-pipeline zero-leakage guarantee. |
| `sec_method.tex`, panel calibration | Label objective retrospective; disclose symmetric future dependence; separate it from causal calibration needed for forecast testing. |
| `sec_method.tex`, Propositions 3–4 | State finite-horizon/integrability conditions for MRS-J; scope NJZB criticism to the normalized branch; acknowledge ordering restrictions and support with admissible numerical counterexamples rather than overgeneralizing the simple analytical example. |
| `sec_setup.tex` | Document all wrapper changes, budgets, train/sample seeds, source commits and conditioning sets; distinguish one-process-per-GPU from distributed training; explicitly label the benchmark in-sample/descriptive. |
| `sec_results.tex` | Remove cross-dataset comparisons against published SPX numbers as performance evidence; qualify significance; replace “closest”/“only priceable”/capacity universality; describe NIFTY local FM accurately. |
| `tab_decoders.tex` | Keep verified values; relabel calibration “test” as a date subset of retrospective fit; report measurement masks and units. |
| `tab_nifty.tex` | Mark local baseline adaptation, common metric scaling, whole-surface denominator, training-vs-sampling uncertainty and population. |
| `tab_spy.tex` | Correct three-training MMD .64→.57; explicitly disclose budget-limited LoRA and conditional vs unconditional tasks; retain measured 0% with battery/data qualifier. |
| `tab_spyref.tex` | Replace “closest arbitrage-free” by chosen-family local fit; disclose family-alignment bias, common n and reference sampling. |
| `tab_ablation.tex` | Retain results; label single trainings and avoid inferring latent-size irrelevance or unused-component mechanism without weight evidence. |
| `tab_noise.tex` | Label as **memoryless** selector, not evidence validating history noise. Retain original validation scores with fit/validation-transform caveat. |
| `sec_risk.tex:18–25` | Separate old validation selection from later test-set history sweep; specify 500 versus 1,000 scenarios and fixed-seed sampling. |
| `sec_risk.tex:30–52` | Delete universal pass/first-in-literature claims; replace with measured all-book failures, exploratory selection disclosure and dispersion trade-off; present mechanism as hypothesis; distinguish MCS non-exclusion from equivalence. |
| `tab_risk.tex` | Remove all unsupported hand-written history statistics; regenerate only from a named immutable forecast archive; include k and effective n; add history measurements only with actual forecasts/valid score domain and recomputed tests. |
| `sec_risk.tex`, Fig. 5 caption | Remove history-curve claim: current image has no history curve; or plot actual archived history forecasts and update legend. |
| `sec_discussion.tex:6,30` | Remove universal capacity assertion; replace total-variance interpolation guarantee with a supported interpolation scheme and proof/test scope. |
| `sec_discussion.tex`, limitations/conclusion | Align abstract/results/conclusion around the same negative risk finding; add calibration leakage, repeated-test exposure, family-biased reference, limited seeds, SPY conventions and risk score-domain limitations. |
| `refs.tex:11` | Correct Mingone initial to A.; verify full authors, titles, versions/years/DOIs for every preprint; add missing antecedents. Han title/authors were verified through primary search results and the [author research page](https://yinbinhan.github.io/research/); pin the exact version rather than assuming the latest public repository matches the historical wrapper. |

No proof of universal maturity-interpolation validity, universal priority, or absence of every implementation defect is supplied by successful stress tests. These are separate mathematical/scientific obligations.

The live oracle itself reports 99% compliance at NIFTY 10-sigma latent scale: two of 200 samples fail the discrete calendar battery with IV inversion saturation (max IV 18.30). Normal/3-sigma/5-sigma batches pass. This is a numerical limitation to disclose, not a refutation of the convex-mixture price proposition, and it rules out an unqualified universal numerical-immunity claim.

### PDF review and compilation

The original 10 pages were rendered and visually reviewed, with a contact sheet in [paper_contact_sheet.png](evidence/paper_contact_sheet.png). Main strengths are clear section order, useful shape/data figures and compact empirical summaries. Tables are dense and small; the risk table occupies much of page 9. The history caption on page 10 describes a curve absent from the legend/image. Placeholder authors and IJCSE footer are visible.

Two independent local `pdflatex` passes succeeded; final output:

```text
Output written on D:/VIRAJ/VJTI/FYP/FYP/docs/independent_audit/evidence/main.pdf (10 pages, 1666589 bytes).
```

Static source check: no undefined references, missing input figures or missing bibliography keys; footer XX placeholders remain. Compilation log includes underfull boxes and an **8.50499pt overfull vbox**. Thus “compiles” is confirmed; “flawless/camera-ready/submission-ready” is not.

## 6. README master update and proposed next work

The rewritten README explains background and gaps, chronology, decoder/flow/GRU mathematics, actual book definitions, metric units and caveats, NIFTY/SPY generation, reconstruction and ablations, historical/live risk tables, checkpoint identities, repository/script schemas, local environment and execution, baseline adaptations, test status, paper build and Kaggle staging/retrieval. It explicitly separates authentic generation results from unsupported risk claims and includes the new causal-calibration caveat rather than returning uncritically to the earlier commit.

New audit tools and evidence are retained under this directory. Production model/risk code and paper/report/notebook/dashboard source were not repaired as part of the documentation audit. One standalone oracle run refreshed six runtime values in an existing result JSON, as disclosed above. No commit, push, publication, remote Kaggle submission or messages to other people were performed.

### Prioritized remediation, proposed for the next authorized implementation phase

1. **P0 empirical integrity:** remove/replace unsupported history rows and universal-pass claims in paper, report, Notebook 07 builder/output and dashboard; name the exploratory run and disclose the sweep. Regenerate figures/tables exclusively from explicit archives. Preserve failed artifacts.
2. **P0 provenance/contracts:** distinct method IDs/output directories; checkpoint/data/source hashes; checkpoint loader that consistently restores matching VAE/encoder/flow/scalers; explicit “evaluate saved flow” versus “refit flow” commands; remove nonexistent manifest entries.
3. **P0 causal forecasting:** sequential/independent day calibration; train-fold transforms; cutoff-pair purge; no test-set tuning; locked chronology and new untouched assessment. Previously inspected dates cannot be made untouched by relabelling.
4. **P1 engineering:** implement genuine CLI `main()` functions and package scripts; explicit dtypes and no global import-time changes; dynamic Notebook 07 computation; meaningful artifact-based integration tests with measured hit arrays; dependencies and source revisions pinned.
5. **P1 finance/statistics:** true delta-based books if those labels are desired; common-date keep/discard comparison; valid FZ score-domain treatment; exception-independence plus conditional-coverage diagnostics; scenario Monte Carlo uncertainty; interpolation and carry/exercise validation.
6. **P2 stronger paper:** match conditioning tasks and information sets; equal-budget seed robustness; full or clearly reduced LoRA comparison; alternative family-independent AF repair reference; validate on SPX/another untouched market; add prior-work and theorem-scope corrections; apply actual venue formatting.

The immediate fix should be truthful artifact-driven reporting, not a search for a configuration that rescues an old headline.
