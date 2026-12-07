# Demonstration guide

A 10–15 minute walkthrough of the ArbFreeIVS web console. The sidebar lists eleven modules; the **Market** selector switches NIFTY / SPY for every module except the Live Pipeline and the Risk Engine, which are NIFTY-only. Each module can be opened directly with `?page=<module>&market=<NIFTY|SPY>` (for example `http://localhost:8501/?page=surface-generator&market=SPY`).

## Before the meeting

From the repository root in PowerShell:

```powershell
..\viraj\Scripts\python.exe -m pytest tests/test_dashboard.py -q
..\viraj\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501` (add `--server.port 8502` if busy). Everything runs locally; no Kaggle or training is needed. CUDA is used for live inference when available, CPU otherwise.

Rehearsal checklist: open **System & Artifacts** → **Verify artifact hashes** (all files must match); visit the **Live Pipeline** and the **Surface Generator** once per market so the models are loaded and the first batch is warm; keep the paper PDF and README open as backup. Downloaded IV grids are in decimal volatility (0.20 = 20%); charts show percent.

## 1. Overview — 1 minute

Say:

> An implied-volatility surface describes how option volatility changes with strike and expiry. A realistic-looking neural output can still imply inconsistent option prices. Our generator's decoder is an option-pricing map, so every sample is arbitrage-free by construction, and we test realism and validity separately.

Point to the KPI row (100% validity; SWD 0.178 NIFTY, 0.159 SPY), walk the seven-step pipeline, and show the fidelity-vs-validity scatter: Exact LFM ×3 sits upper-left.

**Contribution in one sentence:** "We integrated global eSSVI price mixtures with a surface VAE and latent flow, and evaluated fidelity, static validity and derivative risk on documented protocols."

## 1a. Research Story — 2 minutes

Tabs from left to right tell the story: **The problem** (four rules; move *Weight on A* in the live butterfly check to show that the mixture's butterfly is always the weighted average of two non-negative butterflies), **Prior work** (two schools and the literature timeline), **Our approach & novelty** (six contributions; open *What we do not claim* if asked), **Base paper vs ours** (side-by-side table).

## 1b. Live Pipeline — 3 minutes (the "from actual data" demo)

Pick a day (or press **COVID stress** / **Calm market**). Walk the strip of seven steps, then the tabs: the raw NSE bhavcopy rows → parity forwards (each strike pair implies a forward; the volume-weighted median is used) → implied vols → SVI fit per expiry → the 6×9 grid. Point at **Reproducibility: Identical**: the grid was rebuilt live from the raw file and matches the dataset the model was trained on node for node. **Encode → exact decode** shows the day as six numbers, the three eSSVI components with their weights, and the decoded smiles over the market grid (100% valid). **Generate new surfaces**: noise flows onto the cloud of real days; every new surface passes every rule, and each has a closest real day it does not copy.

## 2. Surface Generator — 3 minutes

The page opens on a freshly generated batch. Show the latency and 100% batch validity, then the five constraint cards for the displayed surface. Rotate the 3D surface; change **Smile maturity** to show the put skew and the ATM term structure. Change the seed (and market) and press **Generate new surfaces** to show it is live inference from saved weights, not a recording. Optional: switch **Quantity** to normalised call price.

## 3. Surface Explorer — 2 minutes

- **Market vs fitted:** pick a date; orange points are market quotes, the surface is the eSSVI ×3 fit, with the RMSE shown.
- **Price-space mixture:** move the weight 0 → 0.5 → 1. Explain that option **prices** are mixed with one weight everywhere, then inverted; the result stays arbitrage-free. We never average IVs.
- **Model samples (SPY):** choose *Adapted DDPM* or *VolGAN raw* — a plausible shape that fails the strict whole-surface battery.

## 4. Arbitrage Validator — 1 minute

The validator runs on open. Show the per-constraint pass rates and the whole-surface bar: Exact LFM 100%, observed market grids 93.4% (NIFTY) / 16.6% (SPY), SPY baselines 0% under this battery. Say: "0% means no sampled surface passed every inequality at every one of 512 nodes at tolerance 1e-7; it is not what the original papers reported on their own tests."

## 5. Benchmarks — 2 minutes

Leaderboard: highlighted row is ours; green marks the best value per column. Volunteer the weaknesses: on NIFTY the penalised latent FM has slightly lower SWD (0.173 vs 0.178, within the 0.114 noise floor) but is 97.4% valid; on SPY DDPM is statistically tied on SWD and has lower W1, and it is a conditional next-day model. Switch **Comparison metric** to show validity, then point at the shape-fidelity panel (best skew/term on SPY).

## 6. Model Architecture — 2 minutes

Walk the diagram and the three cards (eSSVI component → price mixture → latent flow). Show calibration error falling MRS-J 0.68 → eSSVI ×3 0.32 (NIFTY) or 1.22 → 0.38 (SPY), and the ablation: mixture size drives fidelity more than latent size. Present the mixture argument as the justification for the architecture, not a new theorem.

## 6a. Base-Paper Results — 2 minutes

Headline: with the same VIX input, Exact LFM's W1 to the held-out SPY test surfaces is 37.67 vs 65.49 for the base paper's best model (CTMC-CVAE), 95% CI of the gap entirely below zero; NIFTY 7.75 vs 8.00 is a statistical tie. Show the forest plot (left of zero = ours better) and the calibration tab (0.45 / 0.38 vs 0.57–2.62 vol points). Be clear that the base paper's numbers are the best of 16 settings chosen on the test set, and that unconditionally no model beats resampling the training set.

## 7. Risk Engine — 2 minutes

At 99%, 5.54 breaches are expected in 554 days. Show *Exact LFM · memoryless (causal)* on the short straddle (7 breaches, accepted), then the **coverage matrix**: memoryless causal passes three of four books (tail puts 11, just over); the 21-day history model fails all four; filtered historical simulation passes all four. Switch to 97.5% (memoryless: four of four).

**Takeaway:** "Static no-arbitrage and realistic surfaces do not guarantee correct day-to-day risk. The failed history run is documented future work; the evaluation window was also used during development, so these are retrospective results."

## 8. System & Artifacts — 1 minute

Press **Verify artifact hashes** and show the model registry. Say: "Every number in the console comes from these fingerprinted files." Offer the paper and report downloads.

## Five-minute version

Overview → Live Pipeline (one day, through to Generate) → Base-Paper Results headline → Validator bar chart → Risk coverage matrix → hash check. Keep the honest risk result and the reused-test disclosure even in the short version.

## Likely questions and direct answers

| Professor's question | Answer |
|---|---|
| What is new if eSSVI and flow matching already exist? | Their integration through an expressive shared price-mixture decoder and surface VAE, plus the documented two-market/risk study. We do not claim to have invented convexity, eSSVI or generative IVS. |
| Is the base paper beaten? | On its own held-out protocol, re-implemented in full: conditioned on VIX, yes on SPY (W1 37.67 vs 65.49, CI of the gap [−29.8, −23.0]) and a tie on NIFTY (7.75 vs 8.00); our decoder also fits real surfaces more closely than every base-paper family. Unconditionally, no model beats the empirical training set. Their original experiment used FX options, which we did not rerun. |
| Does 100% validity mean perfect forecasts? | No. It is a static constraint result under a specified battery; forecasting dynamics are separately assessed and the history run fails. |
| Are there any baselines better than yours? | Yes: DDPM has lower SPY pooled W1, local NIFTY latent FM has slightly lower SWD, and empirical controls expose limits of descriptive evaluation. |
| Why is the real market grid sometimes invalid? | Noise, asynchronous quotes, interpolation and conventions can create violations; the SPY European/zero-carry approximation also requires care. A violation flag is not an executable profit claim. |
| Does the project have a new untouched test set? | No. The repaired study explicitly labels the 554-origin period as a reused retrospective holdout. |
| Did Kaggle train every claimed model? | The October 16 ×2 jobs saved weights, then dtype errors stopped evaluation and chained ×3 runs. Existing unconditional ×3 results come from distinct older runs. |
| Can I use it for live trading? | The project demonstrates research modelling, not a validated trading or production risk system. Pricing simplifications, omitted costs and independent validation remain open. |

## Five-minute version

Overview → rotate one Exact ×3 surface → fresh inference → show NIFTY/SPY SWD and validity tables → show SPY component-fit improvement → disclose the 99% risk outcome → hash check and paper download. Keep the failed experiment and test-reuse disclosure even in the short version.
