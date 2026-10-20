# Professor demonstration guide

Use the numbered pages in the sidebar for a 10–15 minute demonstration. The market selector affects surfaces, generation and ablations; the four-book risk study is NIFTY-only. Turn **Show presenter tips** on while rehearsing. A 20-minute defense can open the literature and verification details too.

## Before the meeting

From the repository root in PowerShell:

```powershell
..\viraj\Scripts\Activate.ps1
python -m pip install -e ".[dev,dashboard]"
python -m pytest tests/test_dashboard.py -q
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`. If occupied, add `--server.port 8502`. Run locally with the installed artifacts; no cloud connection or Kaggle job is needed. CUDA is used for fresh inference when available; CPU is also selectable. Do not train models during the presentation.

Open **Validation & artifacts**, press **Verify release artifact hashes**, and confirm every listed file matches. Rehearse fresh inference once in both markets; keep stored samples available if the GPU is busy. Have the downloadable manuscript and README ready. The downloaded IV grid is in **decimal volatility**, while charts display percent (0.20 means 20%).

## 1. Explain the problem — 1 minute

**Page 1 · Project overview.** Say:

> An implied-volatility surface describes how option volatility changes with strike and expiry. A realistic-looking neural output can still imply inconsistent option prices. We combine a learned generator with a structurally constrained pricing decoder, and test both realism and financial validity.

Show the pipeline and three development phases. Point out that NIFTY and SPY use different grids: 6×9 and 16×32. Explain the data audit: raw option quotes, complete grids and retained calibration dates are different populations. Asynchronous/noisy market quotes motivate cleaning and structural modelling; raw violations do not prove executable trading profits.

**Contribution in one sentence:** “We integrated global eSSVI price mixtures with a surface VAE and latent flow, and evaluated fidelity, static validity and derivative risk on documented protocols.”

## 2. Show actual surfaces — 3 minutes

**Page 2 · Interactive surface lab, NIFTY.**

1. Keep **Stored generated samples → Exact LFM ×3**. Rotate/zoom the 3D surface and change the **Stored surface index**. Explain strike/moneyness on one axis, expiry on another and volatility on the vertical axis.
2. Change **Smile tenor**. A cross-section shows how IV changes with strike; the **ATM term structure** shows how it changes with expiry. An upward IV term structure is not itself the calendar no-arbitrage condition: the condition concerns total variance at fixed log-moneyness.
3. Enable **Demonstrate a shared price-space mixture**. Change the weight from 0 to 0.5 to 1. Explain that the endpoints are the two input surfaces, and the intermediate surface is computed by mixing **option prices**, then inverting to IV. We never average IVs to claim convexity preservation. Both inputs must be admissible.
4. Select **Normalised call price**, then **Heatmap**, to connect the visual surface to prices. Restore IV and the 3D view if clearer.
5. Press **Run batch grid checks**. Show the denominator and all five constraint rows. The tolerance defaults to `1e-7`; its exploratory control affects only live diagnostics, never the recorded tables.
6. Switch market to **SPY**. Select **Adapted DDPM** or **VolGAN raw** and run batch checks. Explain that a plausible shape can fail a strict whole-surface battery. Restore Exact ×3 afterward. Do not claim every baseline node is invalid.
7. Select **Generate fresh samples**. Use M=3, 16 samples, seed 7, 32 Heun steps and CUDA if available. Press **Generate new surfaces**. Show elapsed time, source checkpoint, new surface index and downloadable batch. This is real inference through saved flow and decoder weights, not retrieval of a prerecorded surface.

The fresh batch is small and has one sampling seed; its pass rate and runtime are demonstration diagnostics, not a replacement benchmark or a timing comparison with the papers. If controls are changed after generation, the success message describes the **last generated batch**; press Generate again to apply the new form values.

## 3. Show fidelity and baseline comparisons — 3 minutes

**Page 3 · Generation benchmarks.** Start with NIFTY; then switch to SPY. Leave all models selected initially. Explain **lower SWD is better**, while **higher whole-surface validity is better**. Both objectives matter.

| Result to show | What it supports | What to say carefully |
|---|---|---|
| NIFTY Exact ×3 SWD 0.178±0.004 versus Phase 1 MRS-J+CFM 0.428 | About **58% lower recorded SWD** with the evolved model | An internal architecture improvement on this benchmark; not a universal theorem about MRS-J. |
| SPY Exact ×3 SWD 0.159±0.024 versus adapted public-code latent FM 0.924 | About **83% lower recorded SWD** in this adapted run | Same SPY cube, but not the original authors' published SPX result. Their published score is not a matched comparison. |
| SPY Exact ×3 versus VolGAN raw SWD ≈0.382 | Substantially better recorded fidelity in these runs | Conditional versus unconditional tasks and training adaptations limit causal conclusions. |
| Recorded Exact ×3 validity 100% on each market | Strong normal-regime static-validity result | Dataset, finite grid and arithmetic matter; numerical stress failures are documented. |
| Local NIFTY latent FM SWD ≈0.173, validity 97.38% | Fidelity/validity trade-off | This baseline has slightly better SWD than ours; do not hide it. |
| SPY DDPM SWD ≈0.167 and W1 ≈0.082 | DDPM is competitive on fidelity | Exact's small SWD edge is below its training variability; DDPM has lower pooled W1. |

Use **Comparison metric** to switch SWD → Valid (%) → W1_term or W1_skew. Expand the shape/band/provenance table; explain W1, MMD, tail-quantile errors and shape factors using the metric glossary. The CSV contains the entire table and source paths. A blank value means unreported, not zero.

For SPY, show the warning: the saved adapted baseline subsets have 0% validity under this strict `1e-7` whole-surface battery, and the real cube itself is only about 16.6% valid. NIFTY grid baselines instead have about 94.6–97.4% validity. Do not generalize the SPY result to all data or the original papers. ASD LoRA received only 17 updates against a reference 200; do not present that as a fully trained matched comparison.

The **empirical resampler** is a control, not a new generator; it shows that finite-sample distance is nonzero even when resampling real data. Its validity is not supplied by the noise-floor JSON and is left blank. **Reference sensitivity** on SPY is a separate equal-n experiment: the eSSVI projection favours our family, and persistence is competitive. These are descriptive historical-distribution comparisons, not independent forecasts.

## 4. Explain why the architecture helped — 2 minutes

**Page 4 · Architecture & ablations.** Explain the mixture equation in words: “Each component is admissible, weights are nonnegative and sum to one, and one set of weights spans the whole surface. Linear price inequalities survive this mixing.” The convexity principle and eSSVI foundations come from prior work; our contribution is the integration and empirical study.

Show **SPY decoder panel RMSE ≈1.22 → 0.38 vol points**, about **69% lower** from one to three components. Then show the VAE ablation: M=1,z=6 reconstruction ≈1.31 and SWD≈0.948; M=3,z=6 reconstruction≈0.30 and SWD≈0.153. These are different measures, and ablations use one training rather than the main three-training aggregate.

Explain the blocks: VAE compresses surfaces to a six-dimensional latent representation; flow learns its distribution; the parameter MLP and pricing map decode samples. In the temporal branch, a 21-day unidirectional GRU sees latent states and `(ret, rv5, rv22, vix)` through the observed close t, predicting t+1. Architectural causality alone does not fix future-dependent preprocessing or test-set tuning.

If asked about guarantees, state the exact scope: shared normalisation, admissible components, represented maturities and exact arithmetic. Floating-point inversion, extrapolation and arbitrary interpolation need separate checks. The prior 10-sigma stress had 2/200 numerical failures. Do not claim “100% for all finite inputs.”

## 5. Demonstrate downstream risk honestly — 2 minutes

**Page 5 · Four-book risk study.** First show the actual book definitions. The risk reversal uses fixed x strikes, not solved 25-delta; the tail-put seller spans all six tenors, not only a 1M 10-delta put.

At **99%**, the expected number of exceptions is 5.54 in 554 origins. Show the repaired configurations:

| Run | Straddle | Reversal | Calendar | Tail puts | POF non-rejections |
|---|---:|---:|---:|---:|---:|
| Causal memoryless | 7 | 10 | 4 | 11 | 3/4 |
| Causal 21-day history | 252 | 187 | 271 | 244 | 0/4 |

Select **Causal memoryless**, then **Tail puts**, and point to red exception markers on the realised P&L/negative-VaR plot. Inspect the actual exception rows. Select **Causal history** to show that a temporal architecture did not automatically improve forecasts. The visible-range slider changes the plot only; the scored period stays fixed.

Switch to **97.5%**: memoryless has four Kupiec non-rejections, history still has zero. This is a sensitivity result, not permission to declare full validation. Kupiec tests frequency, not independence, ES calibration, profitability or model correctness. Historical artifacts and repaired models use different preprocessing/checkpoints; they are not a matched independent ranking.

Explain ES as average loss in the forecast tail, and FZ0 as a joint VaR/ES loss. Undefined scores are explicitly flagged because some loss-ES forecasts are nonpositive; forecasts are not clipped to force a score. Keep/discard comparisons have different dates/denominators and should not be ranked naively. The reused test period cannot become an untouched holdout through code fixes.

**Takeaway:** “Static no-arbitrage and realistic marginal surfaces do not guarantee correct day-to-day portfolio risk. The failed history run identifies future work, rather than invalidating the static decoder contribution.”

## 6. Close with reproducibility — 1 minute

**Page 6 · Validation & artifacts.** Run the hash check, inspect saved test/replay logs and download the paper/README. Explain that the app is read-only, uses named artifacts, computes risk counts from forecast arrays, and supports fresh inference. Saved logs are dated evidence; they are not represented as a new test execution.

End with: “This is a reproducible research prototype with a defensible decoder integration, strong descriptive results, and clearly identified limits. Publication-level forecasting claims need an untouched future assessment and matched conditional baseline experiments.”

## Likely questions and direct answers

| Professor's question | Answer |
|---|---|
| What is new if eSSVI and flow matching already exist? | Their integration through an expressive shared price-mixture decoder and surface VAE, plus the documented two-market/risk study. We do not claim to have invented convexity, eSSVI or generative IVS. |
| Is the base paper beaten? | Our adapted latent-FM run has much worse SWD on the same SPY cube. That does not establish superiority over its original published experiment on different data/tests. |
| Does 100% validity mean perfect forecasts? | No. It is a static constraint result under a specified battery; forecasting dynamics are separately assessed and the history run fails. |
| Are there any baselines better than yours? | Yes: DDPM has lower SPY pooled W1, local NIFTY latent FM has slightly lower SWD, and empirical controls expose limits of descriptive evaluation. |
| Why is the real market grid sometimes invalid? | Noise, asynchronous quotes, interpolation and conventions can create violations; the SPY European/zero-carry approximation also requires care. A violation flag is not an executable profit claim. |
| Does the project have a new untouched test set? | No. The repaired study explicitly labels the 554-origin period as a reused retrospective holdout. |
| Did Kaggle train every claimed model? | The October 16 ×2 jobs saved weights, then dtype errors stopped evaluation and chained ×3 runs. Existing unconditional ×3 results come from distinct older runs. |
| Can I use it for live trading? | The project demonstrates research modelling, not a validated trading or production risk system. Pricing simplifications, omitted costs and independent validation remain open. |

## Five-minute version

Overview → rotate one Exact ×3 surface → fresh inference → show NIFTY/SPY SWD and validity tables → show SPY component-fit improvement → disclose the 99% risk outcome → hash check and paper download. Keep the failed experiment and test-reuse disclosure even in the short version.
