# Deep-generative and learning-based implied volatility surface (IVS) literature, 2018 to Nov 2026: verified evidence table

Checked on 2026-11-01. Metadata comes from the arXiv API, arXiv abstract pages, Crossref, publisher or proceedings pages and RePEc. Paper content comes from arXiv HTML or PDF text unless a row says otherwise.

Status labels:

- **VERIFIED**: bibliographic data confirmed in a primary record, and the content used here was read in the paper.
- **META**: bibliographic data confirmed, but the full text was not read or was only partly read.
- **SECONDARY**: known only from another paper's reference list.
- **UNVERIFIED**: could not be confirmed.

## Q1. Are the Group A, B, C, D, F and G entries in REFERENCES.md correct?

### Takeaway
All arXiv ids and DOIs in these groups resolve to real papers, and I found no non-existent paper. Four attributions are wrong or misleading (items 11, 15, 30 and the Itkin entry). Several entries lack names or a later journal version. Item 31 is not a citable source, and item 16 has an internal contradiction about its data.

### Cited Findings

| # | REFERENCES.md says | Verified record | Verdict |
|---|---|---|---|
| 1 | Ning, B. (Xin), Jaimungal, Zhang, X., Bergeron (2023), SIFIN 14(4), 1004-1027 | Brian (Xin) Ning, Sebastian Jaimungal, Xiaorong Zhang, Maxime Bergeron. SIAM J. Financial Mathematics 14(4), 1004-1027, 2023. [DOI](https://doi.org/10.1137/21M1443546); [arXiv:2108.04941](https://arxiv.org/abs/2108.04941) | Correct |
| 2 | Bergeron, Fung, **Poulos, J.**, Hull, Veneris (2022), JFDS 4(2), 125-138 | Maxime Bergeron, Nicholas Fung, John Hull, **Zissis** Poulos, Andreas Veneris. JFDS 4(2), 125-138, 2022. [DOI](https://doi.org/10.3905/jfds.2022.1.093). The [arXiv:2102.03945](https://arxiv.org/abs/2102.03945) version lists only the first four authors | Fix the initial and author order; add the arXiv id |
| 3 | Ackerer, Tagasovska, Vatter (2020), NeurIPS 2020 | Advances in NeurIPS 33, 11552-11563. [Proceedings BibTeX](https://proceedings.neurips.cc/paper_files/paper/2020/file/858e47701162578e5e627cd93ab0938a-Bibtex.bib); [arXiv:1906.05065](https://arxiv.org/abs/1906.05065) | Correct; add volume and pages. REFERENCES says "not a hard guarantee", but the [abstract](https://arxiv.org/abs/1906.05065) says the soft-penalty method guarantees absence of arbitrage (see Q5) |
| 4 | Zhang, Li, Zhang (2022), arXiv:2106.07177 | Published: Quantitative Finance 23(1), 21-34. [DOI](https://doi.org/10.1080/14697688.2022.2135454) (online 3 Nov 2022) | **Preprint status changed**; cite the journal |
| 5 | Vuletić, Cont (2025), AMF 31(4) | AMF 31(4), 203-238. [DOI](https://doi.org/10.1080/1350486X.2025.2471317). [PMC copy](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/) says published online 6 Mar 2025; [RePEc](https://ideas.repec.org/a/taf/apmtfi/v31y2024i4p203-238.html) files the volume under 2024 | Correct; add pages. Year is 2024 or 2025 depending on convention |
| 6 | Jin, Agarwal, "Forecasting Implied Volatility **Surfaces** with Generative Diffusion Models", code repo | Exact title: "Forecasting implied volatility **surface** with generative diffusion models". Chen Jin, Ankush Agarwal. [arXiv:2511.07571](https://arxiv.org/abs/2511.07571) v3 dated 22 Oct 2026. SSRN preprints [5740265](https://doi.org/10.2139/ssrn.5740265) and [6798850](https://doi.org/10.2139/ssrn.6798850) | Fix the title. No journal version found. [Repo](https://github.com/Austinjinc/diffusion-paper-code) exists, and its README describes DDPM IV forecasting, but I found no repo link in the arXiv PDF text |
| 7 | Wang, Liu, Vuik, initials blank | **Jing Wang, Shuaiqiang Liu, Cornelis Vuik.** [arXiv:2509.01743](https://arxiv.org/abs/2509.01743), v1 only | Resolved; still a preprint |
| 8 | No authors | **Oscar Brooks, Dusica Bajalica, Yating Liu, Imen Ben Tahar.** "Latent Flow Matching for Arbitrage-Aware Implied Volatility Surface Generation". [arXiv:2608.00616](https://arxiv.org/abs/2608.00616) v3 dated 16 Oct 2026; comments state acceptance at ICAIF '26, Milan, 14-17 Nov 2026 | Resolved; proceedings DOI not yet found |
| 9 | No authors | **Lifeng Hao, Shaolin Ji.** "Decoupled Probabilistic Forecasting and Arbitrage-Aware Refinement of Implied Volatility Surfaces". [arXiv:2607.29220](https://arxiv.org/abs/2607.29220) | Resolved; expand the title |
| 10 | No authors | **Sadanand Singh, Allam Reddy, Manan Chopra.** [arXiv:2606.16961](https://arxiv.org/abs/2606.16961) | Resolved. The arXiv HTML lists a corresponding address on the reserved `.example` domain ([full text](https://arxiv.org/html/2606.16961)) |
| 11 | **"Ferreira Filipe, et al. / GAN-based approach"** | **Andrew Na, Meixin Zhang, Justin Wan.** [arXiv:2304.13128](https://arxiv.org/abs/2304.13128). No journal reference on arXiv | **Wrong authors.** "Ferreira Filipe" appears on no record I checked |
| 12 | Cohen, Reisinger, Wang (2023), AMF | AMF 30(1), 1-46. [DOI](https://doi.org/10.1080/1350486X.2023.2257217); [arXiv:2105.11053](https://arxiv.org/abs/2105.11053) | Correct; add volume and pages |
| 13 | Cohen et al. (2022), arXiv only | **Published** as "Estimating risks of European option books using neural stochastic differential equation market models", J. Computational Finance. [DOI](https://doi.org/10.21314/JCF.2022.028); [Vol 26 No 3, Dec 2022](https://www.risk.net/journal-of-computational-finance/volume-26-number-3-december-2022) | **Preprint status and title changed.** Page numbers not confirmed |
| 14 | Cuchiero, Khosrawi, Teichmann (2020), Risks / arXiv | Risks 8(4), 101. [DOI](https://doi.org/10.3390/risks8040101); [arXiv:2005.02505](https://arxiv.org/abs/2005.02505) | Correct; add details |
| 15 | **"Jaimungal, S., et al."**, QF 24(8) | **Vedant Choudhary**, Sebastian Jaimungal, Maxime Bergeron. Quantitative Finance 24(8), 1077-1103, 2024. [DOI](https://doi.org/10.1080/14697688.2024.2396977); [arXiv:2303.00859](https://arxiv.org/abs/2303.00859) | **Wrong first author.** Bergeron is also shared with item 1 |
| 16 | No authors; "hard guarantee" framing | **Jian'an Zhang** (sole author). [arXiv:2511.06451](https://arxiv.org/abs/2511.06451) | Resolved. The abstract says historical data but the [body](https://arxiv.org/html/2511.06451) says synthetic (see Q2 and Q5) |
| 17 | Kratsios, Hyndman (2020), "...via Arbitrage Regularization", Risks 8, 40 | Title hyphenates "Arbitrage-Regularization". Risks 8(2), 40. [DOI](https://doi.org/10.3390/risks8020040) | Correct apart from the hyphen. Full text not readable here (HTTP 403) |
| 30 | **Kelly, Malamud, Zhou** | **Bryan T. Kelly, Boris Kuznetsov, Semyon Malamud, Teng Andrea Xu.** [SSRN DOI](https://doi.org/10.2139/ssrn.4531181); Swiss Finance Institute RP [23-60](https://www.sfi.ch/en/publications/n-23-60-deep-learning-from-implied-volatility-surfaces) | **Wrong authors.** No "Zhou" on the record |
| 31 | "IVS survey/overview (living reference)" | [Emergent Mind](https://www.emergentmind.com/topics/implied-volatility-surface-ivs): no byline, no stated method, and some acronym links go to unrelated topics (SVI links to "Sound Value Iteration") | **Not citable.** Remove; use only as a pointer |
| G | Bayer, Friz, Gatheral (2016), QF | QF 16(6), 887-904. [DOI](https://doi.org/10.1080/14697688.2015.1099717) | Correct |
| G | El Euch, Rosenbaum (2019), Math. Finance | Math. Finance 29(1), 3-38. [DOI](https://doi.org/10.1111/mafi.12173) | Correct |
| G | **Itkin (2024), "A Sigmoid-Based Functional Description of the Volatility Smile"** | "**To** sigmoid-based functional description of the volatility smile". N. Am. J. Economics and Finance 31, 264-291, **2015**. [DOI](https://doi.org/10.1016/j.najef.2014.12.005); [arXiv:1407.0256](https://arxiv.org/abs/1407.0256) | **Wrong title and year** |
| G | Sepp, lognormal SV with quadratic drift | Artur Sepp, Parviz Rakhmonov. IJTAF 26(8), 2450003, 2023. [DOI](https://doi.org/10.1142/S0219024924500031) | Resolved; add the co-author |
| G | "Discovering Parametrizations..." arXiv:2603.21892 | Martin Keller-Ressel, Hannes Nikulski. [arXiv:2603.21892](https://arxiv.org/abs/2603.21892) | Resolved |

### Inferences
- The errors at items 11, 15 and 30 are the kind that follow from building a bibliography out of search snippets. Re-check Group E the same way, although it was outside this task.
- The note at the end of REFERENCES.md says only items 7 and 8 need author resolution. That understates the problem.

### Gaps
- Exact pages for the Journal of Computational Finance papers were not confirmed. Crossref omits volume and pages, and Risk.net gives only volume and issue.
- Full texts of items 14 and 17 (HTTP 403 on MDPI) and item 30 (HTTP 403 on SSRN) were not read.

## Q2. What does each paper actually report (task, data, representation, constraint, tests, metrics, code)?

### Takeaway
Reported "arbitrage" numbers are not comparable across papers. They mix the share of whole surfaces passing, the share of grid points or pairs violating, mean penalty values and residual averages, on different grids and data. Only structural methods claim zero violations by construction, and even then only under stated conditions.

### Cited Findings

**A. Project bibliography (Groups A to D)**

| Paper | Task | Market and period | Representation | Constraint mechanism | Reported arbitrage result and headline metrics (as reported) | Code |
|---|---|---|---|---|---|---|
| [Ning et al. 2023](https://arxiv.org/abs/2108.04941) **VERIFIED** | Scenario generation; conditional VAE | FX: AUD-USD, EUR-USD, CAD-USD, Exchange Data International, 1,900 days, 18 Sep 2012 to 30 Dec 2019. Train to 9 May 2016, test from 10 May 2016. Five strikes at eight maturities | SDE parameters: CTMC regime-switching and Lévy additive models | **Structural**: surfaces decoded through SDE models | Arbitrage-free by construction of the SDE family; I saw no violation-rate table. Median calibration RMSE (x10^-5) for CTMC: 8.1, 5.0, 6.0 across the pairs. Generative quality reported as Wasserstein metrics; the authors state the CVAE beats the others out of sample | [Repo](https://github.com/BrianNingUT/ArbFreeIV-VAE): demos and one day's sample data; states the full data are non-public |
| [Bergeron et al. 2022](https://arxiv.org/abs/2102.03945) **VERIFIED** (arXiv v1) | Completion; synthetic surfaces | OTC FX, 2012-2020, several pairs, Exchange Data International. 40-point grid: eight maturities, five deltas | IV grid; grid and pointwise VAE | **None in final model**: authors tried penalties and report no significant improvement, since most surfaces had no arbitrage | Mean absolute errors in bps versus Heston (Exhibits 4 and 5); row-to-value mapping was garbled in my extraction, so not quoted | None seen |
| [Ackerer et al. 2020](https://arxiv.org/abs/1906.05065) **VERIFIED** | Fitting and prediction | Synthetic data and S&P 500 quotes; backtests Jan-Apr 2018 and Sep-Dec 2008 | Total variance = NN x prior (Black-Scholes or SSVI) | **Soft penalties** on a synthetic grid for calendar (C4), butterfly (C5), asymptotics (C6) | Table 1, SSVI prior, interpolation train q50: with penalty weight 0, C5 = 72.1 / 99+; with weight 1, C5 = 0.0 / 0.0 (quantiles in %, 2018 / 2008) | Synthetic experiment in the supplement; real data private |
| [Zhang et al. 2023](https://arxiv.org/abs/2106.07177) **VERIFIED** | Forecasting then surface construction | S&P 500, OptionMetrics, 1 Jan 2009 to 31 Dec 2020, 3,021 days. Train to 27 Jun 2018; test includes COVID. 374 points per day | Features (PCA, VAE, sampled grid) with LSTM, then DNN | **Soft penalties** on synthetic grids | Authors say to be strict the IVS is "almost" free of static arbitrage. Test RMSE / MAPE: SAM-DNN 0.0245 / 9.90%; VAE-DNN 0.0248 / 9.46%; DFW 0.0366 / 15.83% | None seen |
| [Vuletić, Cont 2024/25](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/) **VERIFIED** (via a summarising fetch of PMC; confirm numbers in the PDF) | Scenario generation and one-day forecasting; hedging | SPX, OptionMetrics, 3 Jan 2000 to 28 Feb 2023; train to 16 Jun 2018. The PMC text gives the test start as 17 Jun 2019, probably a typo. Moneyness 0.6 to 1.4; maturities up to one year | Conditional GAN on log-IV increments and return | **Smoothness penalty in loss; arbitrage penalty not in loss; post-sampling reweighting** w proportional to exp(-beta Phi) | Mean Phi: market 0.0096; raw VolGAN 0.0199; reweighted 0.0127; BCE GAN 2.4635 | [Repo](https://github.com/milenavuletic/VolGAN) |
| [Jin, Agarwal 2025](https://arxiv.org/abs/2511.07571) **VERIFIED** | One-day-ahead forecasting | SPX, OptionMetrics, 4 Jan 1996 to 31 Aug 2023; chronological 80/10/10; 696 test days | Conditional DDPM on standardised log-IV grid | **Soft penalty**, SNR-weighted: calendar on total variance; butterfly via convexity of IV (a stated proxy) | MAPE 3.00% vs VAR(1) 3.32, VolGAN 3.84, PCA-AR(1) 3.90. RMSE 1.0814 vs VolGAN 1.2983. Mean Phi of daily mean surfaces: 0.003524 with penalty, 0.012378 without, VolGAN 0.004699. Of 4,384,800 interior grid points: Durrleman violated 0.09% where convexity also fails, <0.001% where convexity holds. 90% interval breach at 1M ATM 11.1% vs VolGAN 26.7% | Repo above |
| [Wang, Liu, Vuik 2025](https://arxiv.org/abs/2509.01743) **VERIFIED** | Controllable generation | **Synthetic only**: 60,000 Heston and Heston-SABR surfaces. No market data in the results | IV grid 28 x 28, m in [-0.27, 0.27], tau in [0.1, 0.6] | **Post-generation latent repair** (optional) | In-distribution: all 60,000 pass calendar and butterfly. Extended sampling: about 9% violate (5,412 of 60,000); repair fixes 2,462 (45.5%) | None seen |
| [Brooks et al. 2026](https://arxiv.org/abs/2608.00616) **VERIFIED** | Unconditional generation | SPX, OptionsDX, Jan 2020 to Dec 2023; 1,000 surfaces | IV grid 32 x 16 after SVI fitting; VAE plus latent flow matching | **Soft penalties** in VAE; call-spread weight set to 0 | See Q3 | [Repo](https://github.com/DusBaja/ivs-generative-benchmark) |
| [Hao, Ji 2026](https://arxiv.org/abs/2607.29220) **VERIFIED** | Probabilistic forecasting and refinement | CSI 300, RiceQuant, 10 Jun 2020 to 30 Sep 2024; daily and minute | 15 x 17 grid; conditional diffusion, then attention refiner (SAAM) | **Residual penalties plus output architecture** (positivity by Softplus; calendar and butterfly penalised) | Stage I RMSE vs LSTM-Direct: daily 0.0263 vs 0.0288; minute 0.0114 vs 0.0178. Stage II Fusion SAAM: daily RMSE 0.0190, violations 0.000; minute RMSE 0.0215, butterfly residual 0.0002. Raw minute data violation rates: butterfly mean 0.1099, calendar 0.0006 | On request from corresponding author ([full text](https://arxiv.org/html/2607.29220)) |
| [Singh et al. 2026](https://arxiv.org/abs/2606.16961) **VERIFIED** | Completion | BTC and ETH, Binance Options, hourly, 6,034 surfaces, May-Oct 2023 | 6 x 7 tenor-delta IV grid; ConvVAE plus quadratic smile refit | **Repair for calendar** (L2 post-projection); butterfly holds empirically without enforcement; checked at listed strikes | Hidden-cell RMSE 0.94-1.56 vol points at 10-50% masking; hybrid 0.83 vs smile refit 7.00 at 50%. Refit butterfly violations 38.9% BTC, 33.1% ETH at 50% masking | [Repo](https://github.com/jasper-research/beyond-the-smile-paper); [Zenodo DOI](https://doi.org/10.5281/zenodo.20693546) resolves |
| [Na et al. 2023](https://arxiv.org/abs/2304.13128) **VERIFIED** (partial) | Surrogate computation of implied and local vol, not scenario simulation | Synthetic Heston prices; plus 821 S&P 500 call points at T = 0.25 to 1 | Pointwise IV and local vol from a GAN generator | **Soft penalties** in generator loss | Abstract: beats ANN approaches on accuracy and time. Numeric tables not extracted | None seen |
| [Cohen et al. 2023](https://arxiv.org/abs/2105.11053) **VERIFIED** (partial) | Market model | Synthetic Heston-SLV in the paper | Option prices mapped to factors; neural SDE | **Hard constraint**: drift correction keeps a convex polytope state | Designed to satisfy linear no-arbitrage inequalities | [Repo named in paper](https://github.com/vicaws/neuralSDE-marketmodel) (not opened) |
| [Cohen et al. 2022 (VaR)](https://arxiv.org/abs/2202.07148) **VERIFIED** | Risk simulation | EURO STOXX 50 and DAX, IvyDB Europe, 2 Jan 2002 to 30 Dec 2019 | As above | As above | See Q4 | Not checked |
| [Cuchiero et al. 2020](https://arxiv.org/abs/2005.02505) **META** | LSV calibration | Abstract only read | Neural leverage function | **Structural**: LSV model; calibrated to option prices | Not extracted | Not checked |
| [Choudhary et al. 2024](https://arxiv.org/abs/2303.00859) **VERIFIED** | Multi-asset simulation | AMZN, INTC, IBM, TSLA American calls, OptionMetrics, 8 Jul 2010 to 31 Dec 2021, 2,893 days. 17 deltas, 11 maturities | Functional PCA coefficients; neural SDE | **None hard**: abstract says "essentially free" of static arbitrage; a PIT penalty targets misspecification | Butterfly and calendar metric quantiles (Tables 1 to 4), not transcribed here | [Repo](https://github.com/vedantch/FuNVol) |
| [Zhang 2025 (ARBITER)](https://arxiv.org/abs/2511.06451) **VERIFIED** | SPX-VIX term structures | **Synthetic generators**, per [body and limitations section](https://arxiv.org/html/2511.06451) | Neural operator with constrained decoders | **Architecture and projection**, per abstract | NAS about 0.9866, CNAS about 0.9902, NI about 0.6776, Stability 1.0, DualGap about 0.060 | None seen |
| [Kratsios, Hyndman 2020](https://doi.org/10.3390/risks8020040) **META** | Term-structure model (per title: generalised HJM) | Not read | Not read | Arbitrage regularisation, per title | Not read | Not read |

**B. Important work missing from REFERENCES.md (2025-2026 generators and reconstruction)**

| Paper | Task | Market and period | Constraint | Reported result | Code |
|---|---|---|---|---|---|
| [Buchegger, Gonon 2026](https://arxiv.org/html/2608.22478v2) **VERIFIED** | 30-step joint IVS-return forecasting (latent diffusion) | SPX, IvyDB US, Jan 2000 to Aug 2025; surfaces built by operator deep smoothing | **Soft penalties** in autoencoder | DDPM samples: 88.5% arbitrage-free surfaces, calendar 0.00%, butterfly 0.13% of checks; mean repair 15% and max 240% of median half spread. Ensemble mean 98.8%. Without penalties about 25% | [Repo](https://github.com/DomBBB/implied-volatility-trajectories) |
| [Han et al. 2026](https://arxiv.org/abs/2609.13402) **VERIFIED** | Dynamic generation and hedging | SPX, OptionMetrics, 3 Jan 2000 to 28 Feb 2023; test from 1 Jul 2018 | Base model none; **post-training penalty fine-tune** (FT) | Fewer violations than training data and VolGAN; FT "nearly zero" (shown in figures). See Q4 | Named in abstract: `github.com/yinbinhan/volatility-surface-simulation` (not opened) |
| [Yang et al. 2026](https://arxiv.org/abs/2609.22893) **VERIFIED** | Next-day multi-stock generation | 100 US stocks (50 held out), train 2010-2022, test 2023-2024; 11 x 9 grid; single seed | MSE, smoothness, arbitrage variants; **scenario reweighting** | In-sample mean Phi x10^-3 at beta > 0: VolGAN 1.80; DDPM-MSE 0.33; DDPM-arbitrage 0.49; data 1.38. MSE-only variant had the lowest penalties | Stated on arXiv |
| [Wang, Liu, Vuik 2026](https://arxiv.org/abs/2609.00332) **VERIFIED** | Theory of admissible latent sets | Synthetic Heston | Analysis of generator margin | Heston VAE: admissible about 39% of latent box, about 97% under the Gaussian prior | Not checked |
| [Luo et al. 2026 (AddMart)](https://arxiv.org/abs/2610.25671) **VERIFIED** | Few-shot reconstruction | Seven daily and three minute real books | **Architectural**: exponential additive martingale | On an 801 x 30 grid, no violations beyond numerical precision; HyperIV 0.60-2.62% calendar and 1.63-8.17% butterfly pairs; GNO up to 22.28% calendar | None seen |
| [Rodriguez Manzi 2026](https://arxiv.org/abs/2605.24031) **VERIFIED** (thesis) | Reconstruction benchmark | SPY, 3,900 surfaces, 2008-2025, 487 test | Soft penalties compared across MLP, CNN, U-Net, VAE, Transformer | On real data, constraints raise RMSE but substantially lower butterfly violations | [Repo](https://github.com/pablisho/vol-surface-reconstruction) |
| [Wiedemann et al. 2025](https://arxiv.org/abs/2406.11520) **META** | Smoothing (nowcasting); neural operator | S&P 500 data 2012-2021 shown; ICLR 2025 | Penalties on shape constraints | Numbers not extracted; AddMart's audit above reports GNO violations | [Repo](https://github.com/rwicl/operator-deep-smoothing-for-implied-volatility) |

### Inferences
- Item 11 (Na et al.) is a surrogate that computes volatility from inputs. It is not a like-for-like generator benchmark, so it is a weak "fourth grid-based comparator".
- Item 7 cannot serve as a market-data benchmark, because its results come only from synthetic surfaces.
- Item 16 should not support a "hard guarantee" claim. Its reported No-Arbitrage Score is below 1, and its results are synthetic.

### Gaps
- FuNVol table values, Na et al. tables and Wiedemann et al. numbers were not transcribed.
- Whether the Bergeron JFDS text matches arXiv v1 was not checked.

## Q3. Is the 90.8% static-arbitrage figure of the latent flow matching paper right, and what does it mean?

### Takeaway
The figure is real, and it is unchanged across v1, v2 and v3. It is the share of generated surfaces passing three discrete checks on a fixed 32 x 16 grid, 90.8% ± 1.5%. The paper text states no tolerance, while the public notebook counts a surface as free if its summed penalty is below 1e-4. It is not a guarantee, and it is not comparable to other papers' numbers.

### Cited Findings
- Definition: percentage of generated surfaces satisfying the calendar-spread, call-spread and butterfly inequalities over the entire grid — [v3 full text](https://arxiv.org/html/2608.00616).
- Table 5 reports L-FM 90.8% ± 1.5%, Diffusion 46.7% ± 4.3%, VolGAN (reweighted) 69.7% ± 8.8%, VolGAN Raw 32.1% ± 3.0% — [v3](https://arxiv.org/html/2608.00616).
- **Inconsistency in the current version.** v3 Table 5 gives the empirical data row as 76.6%, but v3 prose still says only 51.2% of empirical surfaces pass — [v3](https://arxiv.org/html/2608.00616). v1 and v2 show 51.2% in both places — [v1](https://arxiv.org/html/2608.00616v1), [v2](https://arxiv.org/html/2608.00616v2).
- Domain: maturities 7 to 365 calendar days, moneyness [0.8, 1.2], 16 maturities and 32 moneyness levels, with SVI used to build the common grid — [v3](https://arxiv.org/html/2608.00616).
- Training penalties: the calendar and call-spread penalties act on IV monotonicity, which the authors call stronger than necessary; the butterfly penalty uses the Gatheral-Jacquier function g. Call weight is 0 in the full model because no call-spread arbitrage was seen in training data — [v3](https://arxiv.org/html/2608.00616).
- Comparators are "unconditional adaptations" of the diffusion model and VolGAN, not the published conditional models — [v3](https://arxiv.org/html/2608.00616).
- Ablation: removing the calendar penalty gives 78.6% ± 3.6%; removing the butterfly penalty gives 84.3% ± 6.4% — [v3](https://arxiv.org/html/2608.00616).
- Trade-off: the variant reaching 99.9% has Global W1 0.03058 and SWD 0.04753, against 0.0028 and 0.0069 for the full model — [v3](https://arxiv.org/html/2608.00616).
- Code (not the paper text): `arb_free_pct` is `100 * mean(|phi| < ARB_TOL)` with `ARB_TOL = 1e-4`. `phi` sums positive parts of finite-difference violations of Black-Scholes call prices on the grid, with zero rate in that formula and five sampling seeds — [`Full_models_comparaison.ipynb`](https://github.com/DusBaja/ivs-generative-benchmark/blob/HEAD/Full_models_comparaison.ipynb).
- Code: the butterfly term in that function is an undivided second difference of calls along the moneyness grid, not the g function used in the training penalty — [same notebook](https://github.com/DusBaja/ivs-generative-benchmark/blob/HEAD/Full_models_comparaison.ipynb).
- Code: the surface builder has `enforce_calendar_no_arb_iv`, a cumulative maximum on total variance — [`constructor_surface_cube.py`](https://github.com/DusBaja/ivs-generative-benchmark/blob/HEAD/src/constructor_surface_cube.py).
- Independent reading: Wang, Liu and Vuik treat the 90.8% as an estimate of admissible probability for that learned flow, not the geometric size of the admissible set — [arXiv:2609.00332](https://arxiv.org/html/2609.00332).

### Inferences
- REFERENCES.md's "90.8% static-arbitrage pass rate" is accurate only with qualifiers. Suggested wording: "90.8% ± 1.5% of generated surfaces passed discrete calendar, call-spread and butterfly checks on a 32 x 16 SPX grid (paper v3, Table 5)".
- The notebook most likely produced Table 5, since it holds the same metric names and five seeds, but I cannot confirm that it is the exact code version behind v3.
- The tolerance matters. A threshold of 1e-4 on a sum over the grid is not the same as "no violation" at zero tolerance, so the pass rate should be read as tolerance-dependent. I did not recompute it.
- Assuming the moneyness variable in `phi_vectorised` is log-moneyness (the formula uses `-M` and `exp(M)`), convexity in log-strike is a sufficient but not necessary butterfly condition: C_KK >= 0 is equivalent to C_kk - C_k >= 0, and C_k <= 0.
- Since the data row and the prose disagree, do not quote any empirical pass rate from this paper without asking the authors.

### Gaps
- I could not determine why the data row changed between v2 and v3.
- The paper reports no out-of-sample split for this metric, so generalisation to unseen market regimes is untested in it. The authors describe the model as unconditional and limited by available data.

## Q4. What downstream evaluation (hedging, VaR/ES, P&L) was actually performed?

### Takeaway
Most generators stop at distributional and arbitrage metrics. In this set, real downstream tests appear in VolGAN, Cont and Vuletić's hedging paper, Cohen et al. (VaR and hedging), Han et al. (hedging) and FuNVol (delta hedging), with AddMart adding an implied CVaR check. No paper here uses Expected Shortfall backtesting as a main result, as far as I read.

### Cited Findings
- **VolGAN**: one-month straddle, K = 1.2 S0, non-overlapping test positions. Tracking error std / 5% VaR / 1% VaR in USD: VolGAN + LASSO 5.766 / 5.815 / 13.172; BS delta 6.755 / 8.310 / 34.023; BS delta-vega 28.307 / 7.258 / 14.181 — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/). The authors also report that raw outputs hedge better than reweighted outputs, without a table — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/).
- **Han et al.**: long straddles across six moneyness levels, COVID included. Std / 5% / 2.5% / 1% VaR in USD: AD-Seq-Vol 10.55 / 11.16 / 16.48 / 21.33; AD-Seq-Vol-FT 12.01 / 11.74 / 16.93 / 21.11; VolGAN (published figures) 32.98 / 12.79 / 23.42 / 50.79; delta 41.09 / 30.53 / 40.63 / 51.46; delta-vega 15.53 / 15.37 / 21.77 / 29.66 — [arXiv PDF](https://arxiv.org/pdf/2609.13402).
- **Cont and Vuletić**: "Data-driven hedging with generative models", Annals of Operations Research, online 16 Oct 2025 — [DOI](https://doi.org/10.1007/s10479-025-06867-3). I could not open the full text; Han et al. use its set-up and figures.
- **Cohen et al. (VaR)**: 1-day VaR on EURO STOXX 50 portfolios. Mean coverage at 0.99: nSDE 0.9887 vs FHS 0.9742. Kupiec failure at 0.99: 6.92% vs 25.23%. Christoffersen failure at 0.99: 0.70% vs 11.03% — [arXiv PDF](https://arxiv.org/pdf/2202.07148).
- **Cohen et al. (hedging)**: lower hedging errors than Black-Scholes delta and delta-vega, similar to Heston, more robust in stress — [arXiv:2205.15991](https://arxiv.org/abs/2205.15991); published in AMF 29(5), 366-401 — [DOI](https://doi.org/10.1080/1350486X.2023.2221448).
- **FuNVol**: delta hedging of at-the-money calls on four equities with 10,000 simulated paths; P&L distributions described as consistent with realised P&L — [arXiv:2303.00859](https://arxiv.org/abs/2303.00859).
- **AddMart**: option-implied downside CVaR compared; lowest error in five of six asset-horizon settings — [arXiv HTML](https://arxiv.org/html/2610.25671).
- **Deep hedging link**: François et al. run deep hedging on a simulator of S&P 500 returns and the full surface, with transaction costs — [arXiv:2504.06208](https://arxiv.org/abs/2504.06208).
- **No downstream test found**: in Ning et al. the terms hedging, VaR and P&L do not appear in the [arXiv text](https://arxiv.org/pdf/2108.04941). In Zhang et al., Ackerer et al., Na et al., Wang et al. 2025 and Jin and Agarwal, hedging appears only as motivation or citation (term search of the arXiv PDFs; the VaR hits in Jin and Agarwal are the VAR(1) benchmark).
- **Brooks et al.** name stress testing and risk analysis as potential uses, with no such test reported — [v3](https://arxiv.org/html/2608.00616).

### Inferences
- Cohen et al. (VaR) remains the clearest template for VaR backtesting, as REFERENCES.md says. Han et al. and VolGAN are the templates for straddle hedging.
- Han et al.'s comparison to VolGAN uses previously published figures and different scenario counts (N = 100 vs 1000), so its margin is not a fully controlled comparison.
- VolGAN's finding that raw outputs hedge better than reweighted ones suggests fewer arbitrage violations do not automatically mean better downstream value. This is one result on one structure.

### Gaps
- Full numerical tables of the Cont and Vuletić hedging paper were not read.
- Expected Shortfall evaluation in IVS generators: I did not find a dedicated result in the set read here, though I did not read every omitted paper in full.

## Q5. Which reported limitations matter for this project?

### Takeaway
The recurring limits are finite-grid checking, soft penalties without guarantees, an accuracy-versus-validity trade-off, noisy input surfaces and narrow data windows. Several headline claims need qualifying before they are cited.

### Cited Findings
- Brooks et al.: penalties do not guarantee validity for each surface; behaviour off the fixed grid is unexamined; the model is unconditional — [v3](https://arxiv.org/html/2608.00616).
- Hao and Ji: small residuals are numerical evidence on the inspected finite domain, not a formal proof of global arbitrage absence — [full text](https://arxiv.org/html/2607.29220). Zero residuals with large RMSE for MLP refiners show that passing a grid check alone is not enough — [full text](https://arxiv.org/html/2607.29220).
- Wang, Liu and Vuik 2026: a positive margin on a discrete grid does not guarantee no-arbitrage on the continuous domain without an approximation bound — [arXiv:2609.00332](https://arxiv.org/html/2609.00332).
- Jin and Agarwal: the convexity penalty is too restrictive, with convexity failing at 16.93% of grid points where Durrleman holds. It misses under 0.001% of points. OTM intervals are too wide, with a 0.5747% breach rate at 1-month OTM — [full text](https://arxiv.org/html/2511.07571).
- Zhang et al.: the error spikes in the COVID period, which they link to a regime shift not visible in the features — [arXiv PDF](https://arxiv.org/pdf/2106.07177).
- VolGAN: input surfaces can contain static arbitrage, so outputs are not guaranteed free of it; extreme IV returns are understated — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/).
- Wang, Liu and Vuik 2025: 2,950 of 5,412 violating surfaces could not be repaired, often due to severe tail distortion — [arXiv:2509.01743](https://arxiv.org/abs/2509.01743).
- Singh et al.: a 147-day window with no FTX collapse or ETF launch; targets come from a parametric gridding step — [full text](https://arxiv.org/html/2606.16961).
- ARBITER: uses synthetic generators and defers real-market ingestion to a companion artifact — [full text](https://arxiv.org/html/2511.06451). Its abstract says gains are shown on historical SPX and VIX data — [abstract](https://arxiv.org/abs/2511.06451).
- Yang et al.: only one-day-ahead on a fixed grid, static rather than dynamic no-arbitrage, one nominal coverage level — [arXiv](https://arxiv.org/abs/2609.22893).
- Buchegger and Gonon: underdispersion and weak one-day-ahead point accuracy — [v2](https://arxiv.org/html/2608.22478v2). Most detected arbitrage is small relative to half spreads — [v2](https://arxiv.org/html/2608.22478v2).
- AddMart: skew flattening at long horizons and weaker results on VIX-like underlyings — [arXiv HTML](https://arxiv.org/html/2610.25671).
- Ackerer et al. describe soft penalties as guaranteeing absence of arbitrage in the [abstract](https://arxiv.org/abs/1906.05065), whereas Zhang et al. describe their own penalised network as "almost" free — [arXiv PDF](https://arxiv.org/pdf/2106.07177).
- Sources disagree on Zheng et al.: FuNVol says it imposes hard constraints — [FuNVol](https://arxiv.org/abs/2303.00859); Zheng's abstract says the conditions are embedded in the loss — [Zheng](https://arxiv.org/abs/1904.12834).

### Inferences
- Any claim of "arbitrage-free" should name the method class, the checked conditions, the grid and the tolerance. A common test battery run on all benchmarks would fix most of the comparability problem, and this is where the project can add value.
- Empirical pass rates can exceed those of the data because inputs are noisy or smoothed. Input construction (SVI, kernel smoothing, operator smoothing) should be reported with every rate.

### Gaps
- No source reviewed gives a common cross-model arbitrage benchmark on identical grids and tolerances, except within-paper comparisons such as Brooks et al. and AddMart.

## Q6. What important work is omitted, and which suggested names could not be resolved?

### Takeaway
Most suggested omitted works exist, with some corrected details. The 2026 wave (Buchegger and Gonon, Han et al., Yang et al., Wang et al., AddMart, SANOS) is the most important addition. "Maronas" and "Sandmann" could not be resolved, and "Tang et al." has no IVS paper I could confirm.

### Cited Findings

**Corrections to the task's list**
- "Deep hedging: learning to simulate equity option markets" has **four** authors: Wiese, Bai, Wood, Buehler. "Morgan" is not an author; J.P. Morgan is the affiliation printed on the paper — [arXiv:1911.01700](https://arxiv.org/abs/1911.01700).
- "Multi-asset spot and option market simulation" is **2021**, not 2019 — [arXiv:2112.06823](https://arxiv.org/abs/2112.06823).
- Sirignano and Cont (2019) concerns price formation in financial markets, per its title, and is not an IV surface paper — [DOI](https://doi.org/10.1080/14697688.2019.1622295).
- Cousin, Maatouk and Rullière (2016) is about financial term structures, per its title, not IV surfaces — [DOI](https://doi.org/10.1016/j.ejor.2016.05.057).
- Tegnér and Roberts appear as a 2019 preprint and a 2021 JCF paper with different titles — [arXiv:1901.06021](https://arxiv.org/abs/1901.06021), [DOI](https://doi.org/10.21314/JCF.2021.012).

**Verified omitted work: generative and market simulation** (status: META unless marked)
- Wiese et al. 2019: GANs on EURO STOXX 50 discrete local volatilities, where absence of arbitrage reduces to positivity (**VERIFIED**) — [arXiv:1911.01700](https://arxiv.org/abs/1911.01700).
- Wiese et al. 2021: normalising flows with a DLV autoencoder guaranteeing no static arbitrage in reconstruction; Euro Stoxx 50, Jan 2011 to Nov 2021 (**VERIFIED**) — [arXiv:2112.06823](https://arxiv.org/abs/2112.06823).
- Cont and Vuletić 2023: simulation of arbitrage-free surfaces on SPX data, AMF 30(2), 94-121 — [DOI](https://doi.org/10.1080/1350486X.2023.2277960), [abstract](https://ideas.repec.org/a/taf/apmtfi/v30y2023i2p94-121.html).
- Chen et al. 2025: conditional VAE for future surfaces, JFDS 7(3), 86-114 — [DOI](https://doi.org/10.3905/jfds.2025.1.196).
- Gong et al. 2022: PCA-VAE encoding with three latent dimensions — [arXiv:2211.12892](https://arxiv.org/abs/2211.12892).
- Sidogi et al. 2022: GAN with static arbitrage loss, IEEE SSCI, 1423-1429 — [DOI](https://doi.org/10.1109/SSCI51031.2022.10022219).
- Gierjatowicz et al.: robust pricing and hedging via neural SDEs, JCF 26(3) — [DOI](https://doi.org/10.21314/JCF.2022.025), [issue](https://www.risk.net/journal-of-computational-finance/volume-26-number-3-december-2022), [arXiv:2007.04154](https://arxiv.org/abs/2007.04154).
- Cuchiero, Flonner, Kurt: Bayesian neural SDE calibration — [arXiv:2409.06551](https://arxiv.org/abs/2409.06551), [DOI](https://doi.org/10.21314/JCF.2025.009).
- Piatti et al. 2026: structured neural SDEs for functional calibration — [arXiv:2609.34831](https://arxiv.org/abs/2609.34831).

**Verified omitted work: calibration surrogates**
- Hernandez: Model calibration with neural networks — [SSRN DOI](https://doi.org/10.2139/ssrn.2812140).
- Horvath, Muguruza, Tomas: QF 21(1), 11-27 — [DOI](https://doi.org/10.1080/14697688.2020.1817974).
- Bayer et al.: On deep calibration, now J. FinTech 5(1), 2550005 (2025) — [DOI](https://doi.org/10.1142/S2705109925500051), [arXiv:1908.08806](https://arxiv.org/abs/1908.08806).
- Itkin: pitfalls and solutions; arXiv record only found — [arXiv:1906.03507](https://arxiv.org/abs/1906.03507).
- Liu, Oosterlee, Bohte: Risks 7(1), 16 — [DOI](https://doi.org/10.3390/risks7010016).
- Liu, Borovykh, Grzelak, Oosterlee: J. Math. in Industry 9(1), 9 — [DOI](https://doi.org/10.1186/s13362-019-0066-7).
- Stone: rough volatility calibration with CNNs — [arXiv:1812.05315](https://arxiv.org/abs/1812.05315).
- Jacquier, Zuric: random neural networks for rough volatility — [arXiv:2305.01035](https://arxiv.org/abs/2305.01035).
- Wang et al. 2026: neural operator for the LSV calibration triple — [arXiv:2608.01217](https://arxiv.org/abs/2608.01217).

**Verified omitted work: smoothing, shape constraints and sparse data**
- Zheng, Yang, Chen: KDD 2021, 3968-3975 — [DOI](https://doi.org/10.1145/3447548.3467115).
- Yang, Zheng, Hospedales: AAAI 2017 — [DOI](https://doi.org/10.1609/aaai.v31i1.10505).
- Chataigner, Crépey, Dixon: Risks 8(3), 82 — [DOI](https://doi.org/10.3390/risks8030082).
- Chataigner, Cousin, Crépey, Dixon, Gueye: SIFIN 12(3), SC58-SC69 — [DOI](https://doi.org/10.1137/20M1381538).
- Yang, Chen, Shu, Hospedales: HyperIV — [SSRN DOI](https://doi.org/10.2139/ssrn.5078198).
- Buehler et al. 2026: SANOS, strictly arbitrage-free option surfaces — [arXiv:2601.11209](https://arxiv.org/abs/2601.11209).
- Wiedemann, Jacquier, Gonon 2026: neural slack variables for shape constraints — [arXiv:2606.13803](https://arxiv.org/abs/2606.13803).
- Zhuang, Wu: SABR-informed multitask Gaussian process, **Journal of Computational Science** 95 (2026) — [arXiv:2506.22888](https://arxiv.org/abs/2506.22888), [DOI](https://doi.org/10.1016/j.jocs.2026.102818).
- Zhuang, Wu: Neural Process with SABR priors — [arXiv:2509.11928](https://arxiv.org/abs/2509.11928).
- Hoshisashi et al.: physics-informed online IVS — [arXiv:2411.02375](https://arxiv.org/abs/2411.02375).
- Kim et al.: physics-informed convolutional transformer — [arXiv:2209.10771](https://arxiv.org/abs/2209.10771).

**Verified omitted work: forecasting, empirical and background**
- Dumas, Fleming, Whaley: JF 53(6), 2059-2106 — [DOI](https://doi.org/10.1111/0022-1082.00083).
- Gonçalves, Guidolin: J. Business 79(3), 1591-1635 — [DOI](https://doi.org/10.1086/500686).
- Bernales, Guidolin: JBF 46, 326-342 — [DOI](https://doi.org/10.1016/j.jbankfin.2014.06.002).
- Medvedev, Wang: JFM 42(4), 645-667 — [DOI](https://doi.org/10.1002/fut.22302).
- Shang, Kearney: IJF 38(3), 1025-1049, on FX surfaces — [DOI](https://doi.org/10.1016/j.ijforecast.2021.07.011).
- Cao, Chen, Hull: QF 20(9), 1405-1413 — [DOI](https://doi.org/10.1080/14697688.2020.1750679).
- Ruf, Wang: literature review, JCF — [DOI](https://doi.org/10.21314/JCF.2020.390).
- Buehler, Gonon, Teichmann, Wood: Deep hedging, QF 19(8), 1271-1291 — [DOI](https://doi.org/10.1080/14697688.2019.1571683).
- Cuchiero, Gazzani, Svaluto-Ferro: signature models, SIFIN 14(3), 910-957 — [DOI](https://doi.org/10.1137/22M1512338).
- Cuchiero, Gazzani, Möller, Svaluto-Ferro: SPX-VIX, Math. Finance 35(1), 161-213 — [DOI](https://doi.org/10.1111/mafi.12442).
- Gauthier, Godin, Legros: Deep IV factor models — [SSRN DOI](https://doi.org/10.2139/ssrn.5283770).
- Gauthier, Rivaille: SABR and Heston smart parameters — [SSRN DOI](https://doi.org/10.2139/ssrn.1496982).
- François et al.: IVS feedback in deep hedging — [arXiv:2407.21138](https://arxiv.org/abs/2407.21138).

**SECONDARY or partly verified**
- Belmonte and Cole 2025, GAN smoothing, ICAIF '25, 518-524: known only from the reference list of [arXiv:2609.00332](https://arxiv.org/html/2609.00332).
- Cao, Chen, Han, Xu, arXiv:2606.06007, the AD-Seq method: known from the reference list of [Han et al.](https://arxiv.org/pdf/2609.13402).
- Kratsios, Buehler, Horvath, Limmer, Saqur, "AFNO: Universal Certifiably-Arbitrage-Free Operator Learning..." 2026: seen as a [Crossref SSRN record](https://doi.org/10.2139/ssrn.7665478); content unread, and a web search did not surface it.
- Bagantsova 2026, conditional diffusion under sparse data: [Crossref SSRN record](https://doi.org/10.2139/ssrn.7452102), unread.
- Nteumagne et al.: [VAE completion 2025](https://doi.org/10.20944/preprints202502.1482.v1) and [crisis-aware VAE 2026](https://doi.org/10.21203/rs.3.rs-10308753/v1): non-peer-reviewed preprint records, unread.

**UNVERIFIED names from the task**
- **Maronas**: no matching IVS paper in one web search or in Crossref and arXiv queries. The name may be misspelled, so this is absence of evidence, not proof that no such paper exists.
- **Sandmann**: no matching learning-based IVS paper found in the same searches.
- **Tang et al.**: the only hit is "R. Tang, L. Lin, Y. Yang (2024)", cited by [Jin and Agarwal](https://arxiv.org/html/2511.07571) in a conditional diffusion context. I did not confirm that it concerns volatility surfaces, and it appears to be general diffusion work.
- **Gonon**: no single paper was specified. Relevant co-authored works are Buehler et al. 2019, Wiedemann et al. 2025 and Buchegger and Gonon 2026.

### Inferences
- Priority additions for a benchmark section: Han et al., Buchegger and Gonon, Yang et al., Cont and Vuletić 2023 and 2025, Wiese et al. 2021, AddMart.
- Zhuang and Wu may be useful if the project's survey targets the Journal of Computational Science, since it is an IVS paper in that journal.

### Gaps
- Citation searches went one to two levels through reference lists and arXiv queries, not a full forward-citation index such as Google Scholar. Coverage of SSRN-only 2026 papers is therefore incomplete.
- Papers in the META group were confirmed bibliographically but not read in full, so no metric claims are made for them.

### BibTeX (verified sources only)

Excludes SECONDARY and UNVERIFIED items. Author and page data come from Crossref, arXiv or the proceedings record.

```bibtex
@article{ning2023arbitrage, author={Ning, Brian (Xin) and Jaimungal, Sebastian and Zhang, Xiaorong and Bergeron, Maxime}, title={Arbitrage-Free Implied Volatility Surface Generation with Variational Autoencoders}, journal={SIAM Journal on Financial Mathematics}, volume={14}, number={4}, pages={1004--1027}, year={2023}, doi={10.1137/21M1443546}, eprint={2108.04941}, archivePrefix={arXiv}}
@article{bergeron2022variational, author={Bergeron, Maxime and Fung, Nicholas and Hull, John and Poulos, Zissis and Veneris, Andreas}, title={Variational Autoencoders: A Hands-Off Approach to Volatility}, journal={The Journal of Financial Data Science}, volume={4}, number={2}, pages={125--138}, year={2022}, doi={10.3905/jfds.2022.1.093}, eprint={2102.03945}, archivePrefix={arXiv}}
@inproceedings{ackerer2020deep, author={Ackerer, Damien and Tagasovska, Natasa and Vatter, Thibault}, title={Deep Smoothing of the Implied Volatility Surface}, booktitle={Advances in Neural Information Processing Systems}, volume={33}, pages={11552--11563}, year={2020}, eprint={1906.05065}, archivePrefix={arXiv}}
@article{zhang2023two, author={Zhang, Wenyong and Li, Lingfei and Zhang, Gongqiu}, title={A two-step framework for arbitrage-free prediction of the implied volatility surface}, journal={Quantitative Finance}, volume={23}, number={1}, pages={21--34}, year={2023}, doi={10.1080/14697688.2022.2135454}, eprint={2106.07177}, archivePrefix={arXiv}}
@article{vuletic2024volgan, author={Vuleti{\'c}, Milena and Cont, Rama}, title={{VolGAN}: A Generative Model for Arbitrage-Free Implied Volatility Surfaces}, journal={Applied Mathematical Finance}, volume={31}, number={4}, pages={203--238}, year={2024}, note={Published online 2025}, doi={10.1080/1350486X.2025.2471317}}
@misc{jin2025forecasting, author={Jin, Chen and Agarwal, Ankush}, title={Forecasting implied volatility surface with generative diffusion models}, year={2025}, eprint={2511.07571}, archivePrefix={arXiv}}
@misc{wang2025controllable, author={Wang, Jing and Liu, Shuaiqiang and Vuik, Cornelis}, title={Controllable Generation of Implied Volatility Surfaces with Variational Autoencoders}, year={2025}, eprint={2509.01743}, archivePrefix={arXiv}}
@misc{brooks2026latent, author={Brooks, Oscar and Bajalica, Dusica and Liu, Yating and Ben Tahar, Imen}, title={Latent Flow Matching for Arbitrage-Aware Implied Volatility Surface Generation}, year={2026}, note={Accepted at ICAIF '26}, eprint={2608.00616}, archivePrefix={arXiv}}
@misc{hao2026decoupled, author={Hao, Lifeng and Ji, Shaolin}, title={Decoupled Probabilistic Forecasting and Arbitrage-Aware Refinement of Implied Volatility Surfaces}, year={2026}, eprint={2607.29220}, archivePrefix={arXiv}}
@misc{singh2026beyond, author={Singh, Sadanand and Reddy, Allam and Chopra, Manan}, title={Beyond the Smile: A Hybrid Convolutional {VAE} for Crypto Volatility Surfaces}, year={2026}, eprint={2606.16961}, archivePrefix={arXiv}}
@misc{na2023computing, author={Na, Andrew and Zhang, Meixin and Wan, Justin}, title={Computing Volatility Surfaces using Generative Adversarial Networks with Minimal Arbitrage Violations}, year={2023}, eprint={2304.13128}, archivePrefix={arXiv}}
@article{cohen2023arbitrage, author={Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng}, title={Arbitrage-Free Neural-{SDE} Market Models}, journal={Applied Mathematical Finance}, volume={30}, number={1}, pages={1--46}, year={2023}, doi={10.1080/1350486X.2023.2257217}, eprint={2105.11053}, archivePrefix={arXiv}}
@article{cohen2022estimating, author={Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng}, title={Estimating risks of European option books using neural stochastic differential equation market models}, journal={Journal of Computational Finance}, volume={26}, number={3}, year={2022}, doi={10.21314/JCF.2022.028}, eprint={2202.07148}, archivePrefix={arXiv}}
@article{cohen2022hedging, author={Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng}, title={Hedging Option Books Using Neural-{SDE} Market Models}, journal={Applied Mathematical Finance}, volume={29}, number={5}, pages={366--401}, year={2022}, doi={10.1080/1350486X.2023.2221448}, eprint={2205.15991}, archivePrefix={arXiv}}
@article{cuchiero2020generative, author={Cuchiero, Christa and Khosrawi, Wahid and Teichmann, Josef}, title={A Generative Adversarial Network Approach to Calibration of Local Stochastic Volatility Models}, journal={Risks}, volume={8}, number={4}, pages={101}, year={2020}, doi={10.3390/risks8040101}, eprint={2005.02505}, archivePrefix={arXiv}}
@article{choudhary2024funvol, author={Choudhary, Vedant and Jaimungal, Sebastian and Bergeron, Maxime}, title={{FuNVol}: multi-asset implied volatility market simulator using functional principal components and neural {SDE}s}, journal={Quantitative Finance}, volume={24}, number={8}, pages={1077--1103}, year={2024}, doi={10.1080/14697688.2024.2396977}, eprint={2303.00859}, archivePrefix={arXiv}}
@misc{zhang2025risk, author={Zhang, Jian'an}, title={A Risk-Neutral Neural Operator for Arbitrage-Free {SPX-VIX} Term Structures}, year={2025}, eprint={2511.06451}, archivePrefix={arXiv}}
@article{kratsios2020deep, author={Kratsios, Anastasis and Hyndman, Cody}, title={Deep Arbitrage-Free Learning in a Generalized {HJM} Framework via Arbitrage-Regularization}, journal={Risks}, volume={8}, number={2}, pages={40}, year={2020}, doi={10.3390/risks8020040}}
@misc{kelly2023deep, author={Kelly, Bryan T. and Kuznetsov, Boris and Malamud, Semyon and Xu, Teng Andrea}, title={Deep Learning from Implied Volatility Surfaces}, year={2023}, note={Swiss Finance Institute Research Paper 23-60}, doi={10.2139/ssrn.4531181}}
@article{bayer2016pricing, author={Bayer, Christian and Friz, Peter and Gatheral, Jim}, title={Pricing under rough volatility}, journal={Quantitative Finance}, volume={16}, number={6}, pages={887--904}, year={2016}, doi={10.1080/14697688.2015.1099717}}
@article{eleuch2019characteristic, author={El Euch, Omar and Rosenbaum, Mathieu}, title={The characteristic function of rough Heston models}, journal={Mathematical Finance}, volume={29}, number={1}, pages={3--38}, year={2019}, doi={10.1111/mafi.12173}}
@article{itkin2015to, author={Itkin, Andrey}, title={To sigmoid-based functional description of the volatility smile}, journal={The North American Journal of Economics and Finance}, volume={31}, pages={264--291}, year={2015}, doi={10.1016/j.najef.2014.12.005}, eprint={1407.0256}, archivePrefix={arXiv}}
@article{sepp2023log, author={Sepp, Artur and Rakhmonov, Parviz}, title={Log-normal Stochastic Volatility Model with Quadratic Drift}, journal={International Journal of Theoretical and Applied Finance}, volume={26}, number={8}, pages={2450003}, year={2023}, doi={10.1142/S0219024924500031}}
@misc{kellerressel2026discovering, author={Keller-Ressel, Martin and Nikulski, Hannes}, title={Discovering parametrizations of implied volatility with symbolic regression}, year={2026}, eprint={2603.21892}, archivePrefix={arXiv}}
@misc{buchegger2026arbitrage, author={Buchegger, Dominik Manuel and Gonon, Lukas}, title={Arbitrage-Aware Probabilistic Multi-Step Forecasting of Implied Volatility Surfaces: Joint Generation of Surface-Return Trajectories Using Latent Diffusion}, year={2026}, eprint={2608.22478}, archivePrefix={arXiv}}
@misc{han2026diffusion, author={Han, Yinbin and Zhang, Jack Yuxiang and Torres, Manuel and Acero, Fernando and Xu, Renyuan}, title={Diffusion models for dynamic volatility surface generation and data-driven hedging}, year={2026}, eprint={2609.13402}, archivePrefix={arXiv}}
@misc{yang2026universal, author={Yang, Mingzhi and Wang, Sheng and Zhang, Chao and Li, Ruikun}, title={Universal Diffusion Models for Implied Volatility Surfaces: Learning Shared Dynamics Across Stocks}, year={2026}, eprint={2609.22893}, archivePrefix={arXiv}}
@misc{wang2026latent, author={Wang, Jing and Liu, Shuaiqiang and Vuik, Cornelis}, title={Latent-Space No-Arbitrage Geometry of Generative Models for Implied Volatility Surfaces}, year={2026}, eprint={2609.00332}, archivePrefix={arXiv}}
@misc{luo2026arbitrage, author={Luo, Haochen and Lin, Sifan and Luo, Xiaolong and {An Binh Minh} and Zhang, Yuan and Liu, Chen}, title={Arbitrage-Free Implied Volatility Surface Reconstruction via Additive Martingales}, year={2026}, eprint={2610.25671}, archivePrefix={arXiv}}
@misc{rodriguezmanzi2026volatility, author={Rodriguez Manzi, Pablo}, title={Volatility Surface Reconstruction using Deep Learning under No-Arbitrage Constraints}, year={2026}, eprint={2605.24031}, archivePrefix={arXiv}}
@inproceedings{wiedemann2025operator, author={Wiedemann, Ruben and Jacquier, Antoine and Gonon, Lukas}, title={Operator Deep Smoothing for Implied Volatility}, booktitle={International Conference on Learning Representations}, year={2025}, eprint={2406.11520}, archivePrefix={arXiv}}
@misc{wiedemann2026neural, author={Wiedemann, Ruben and Jacquier, Antoine and Gonon, Lukas}, title={Neural Slack Variables for Shape Constraints}, year={2026}, eprint={2606.13803}, archivePrefix={arXiv}}
@misc{buehler2026sanos, author={Buehler, Hans and Horvath, Blanka and Kratsios, Anastasis and Limmer, Yannick and Saqur, Raeid}, title={{SANOS}: Smooth strictly Arbitrage-free Non-parametric Option Surfaces}, year={2026}, eprint={2601.11209}, archivePrefix={arXiv}}
@article{zhuang2026sabr, author={Zhuang, Jirong and Wu, Xuan}, title={{SABR}-Informed Multitask {G}aussian Process: A Synthetic-to-Real Framework for Implied Volatility Surface Construction}, journal={Journal of Computational Science}, volume={95}, year={2026}, doi={10.1016/j.jocs.2026.102818}, eprint={2506.22888}, archivePrefix={arXiv}}
@misc{zhuang2025meta, author={Zhuang, Jirong and Wu, Xuan}, title={Meta-Learning Neural Process for Implied Volatility Surfaces with {SABR}-induced Priors}, year={2025}, eprint={2509.11928}, archivePrefix={arXiv}}
@misc{hoshisashi2024whack, author={Hoshisashi, Kentaro and Phelan, Carolyn E. and Barucca, Paolo}, title={Whack-a-mole Online Learning: Physics-Informed Neural Network for Intraday Implied Volatility Surface}, year={2024}, eprint={2411.02375}, archivePrefix={arXiv}}
@misc{kim2022physics, author={Kim, Soohan and Yun, Seok-Bae and Bae, Hyeong-Ohk and Lee, Muhyun and Hong, Youngjoon}, title={Physics-Informed Convolutional Transformer for Predicting Volatility Surface}, year={2022}, eprint={2209.10771}, archivePrefix={arXiv}}
@misc{gong2022new, author={Gong, Zheng and Frys, Wojciech and Tiranti, Renzo and Ventre, Carmine and O'Hara, John and Bai, Yingbo}, title={A new encoding of implied volatility surfaces for their synthetic generation}, year={2022}, eprint={2211.12892}, archivePrefix={arXiv}}
@inproceedings{sidogi2022creating, author={Sidogi, Thendo and Mongwe, Wilson Tsakane and Mbuvha, Rendani and Marwala, Tshilidzi}, title={Creating Synthetic Volatility Surfaces using Generative Adversarial Networks with Static Arbitrage Loss Conditions}, booktitle={2022 IEEE Symposium Series on Computational Intelligence}, pages={1423--1429}, year={2022}, doi={10.1109/SSCI51031.2022.10022219}}
@inproceedings{zheng2021incorporating, author={Zheng, Yu and Yang, Yongxin and Chen, Bowei}, title={Incorporating Prior Financial Domain Knowledge into Neural Networks for Implied Volatility Surface Prediction}, booktitle={Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery and Data Mining}, pages={3968--3975}, year={2021}, doi={10.1145/3447548.3467115}, eprint={1904.12834}, archivePrefix={arXiv}}
@inproceedings{yang2017gated, author={Yang, Yongxin and Zheng, Yu and Hospedales, Timothy}, title={Gated Neural Networks for Option Pricing: Rationality by Design}, booktitle={Proceedings of the AAAI Conference on Artificial Intelligence}, volume={31}, number={1}, year={2017}, doi={10.1609/aaai.v31i1.10505}}
@misc{yang2025hyperiv, author={Yang, Yongxin and Chen, Wenqi and Shu, Chao and Hospedales, Timothy M.}, title={{HyperIV}: Real-time Implied Volatility Smoothing}, year={2025}, doi={10.2139/ssrn.5078198}}
@inproceedings{wiese2019deep, author={Wiese, Magnus and Bai, Lianjun and Wood, Ben and Buehler, Hans}, title={Deep Hedging: Learning to Simulate Equity Option Markets}, booktitle={NeurIPS 2019 Workshop on Robust AI in Financial Services}, year={2019}, eprint={1911.01700}, archivePrefix={arXiv}}
@misc{wiese2021multi, author={Wiese, Magnus and Wood, Ben and Pachoud, Alexandre and Korn, Ralf and Buehler, Hans and Murray, Phillip and Bai, Lianjun}, title={Multi-Asset Spot and Option Market Simulation}, year={2021}, eprint={2112.06823}, archivePrefix={arXiv}}
@article{buehler2019deep, author={Buehler, Hans and Gonon, Lukas and Teichmann, Josef and Wood, Ben}, title={Deep hedging}, journal={Quantitative Finance}, volume={19}, number={8}, pages={1271--1291}, year={2019}, doi={10.1080/14697688.2019.1571683}}
@article{cont2023simulation, author={Cont, Rama and Vuleti{\'c}, Milena}, title={Simulation of Arbitrage-Free Implied Volatility Surfaces}, journal={Applied Mathematical Finance}, volume={30}, number={2}, pages={94--121}, year={2023}, doi={10.1080/1350486X.2023.2277960}}
@article{cont2025data, author={Cont, Rama and Vuleti{\'c}, Milena}, title={Data-driven hedging with generative models}, journal={Annals of Operations Research}, year={2025}, doi={10.1007/s10479-025-06867-3}}
@article{chen2025variational, author={Chen, Jacky and Hull, John and Poulos, Zissis and Rasul, Haris and Veneris, Andreas and Wu, Yuntao}, title={A Variational Autoencoder Approach to Conditional Generation of Possible Future Volatility Surfaces}, journal={The Journal of Financial Data Science}, volume={7}, number={3}, pages={86--114}, year={2025}, doi={10.3905/jfds.2025.1.196}}
@article{gierjatowicz2022robust, author={Gierjatowicz, Patryk and Sabate-Vidales, Marc and {\v{S}}i{\v{s}}ka, David and Szpruch, {\L}ukasz and {\v{Z}}uri{\v{c}}, {\v{Z}}an}, title={Robust pricing and hedging via neural stochastic differential equations}, journal={Journal of Computational Finance}, volume={26}, number={3}, year={2022}, doi={10.21314/JCF.2022.025}, eprint={2007.04154}, archivePrefix={arXiv}}
@article{cuchiero2025robust, author={Cuchiero, Christa and Flonner, Eva and Kurt, Kevin}, title={Robust financial calibration: a Bayesian approach for neural {SDE}s}, journal={Journal of Computational Finance}, year={2025}, doi={10.21314/JCF.2025.009}, eprint={2409.06551}, archivePrefix={arXiv}}
@misc{piatti2026structured, author={Piatti, Francesco and Iannucci, Andrea and Cass, Thomas}, title={Structured Neural {SDE}s for Functional Calibration}, year={2026}, eprint={2609.34831}, archivePrefix={arXiv}}
@misc{hernandez2016model, author={Hernandez, Andres}, title={Model Calibration with Neural Networks}, year={2016}, doi={10.2139/ssrn.2812140}}
@article{horvath2021deep, author={Horvath, Blanka and Muguruza, Aitor and Tomas, Mehdi}, title={Deep learning volatility: a deep neural network perspective on pricing and calibration in (rough) volatility models}, journal={Quantitative Finance}, volume={21}, number={1}, pages={11--27}, year={2021}, doi={10.1080/14697688.2020.1817974}, eprint={1901.09647}, archivePrefix={arXiv}}
@article{bayer2025on, author={Bayer, Christian and Horvath, Blanka and Muguruza, Aitor and Stemper, Benjamin and Tomas, Mehdi}, title={On Deep Calibration of (rough) Stochastic Volatility Models}, journal={The Journal of FinTech}, volume={5}, number={1}, pages={2550005}, year={2025}, doi={10.1142/S2705109925500051}, eprint={1908.08806}, archivePrefix={arXiv}}
@misc{itkin2019deep, author={Itkin, A.}, title={Deep learning calibration of option pricing models: some pitfalls and solutions}, year={2019}, eprint={1906.03507}, archivePrefix={arXiv}}
@article{liu2019pricing, author={Liu, Shuaiqiang and Oosterlee, Cornelis W. and Bohte, Sander M.}, title={Pricing Options and Computing Implied Volatilities using Neural Networks}, journal={Risks}, volume={7}, number={1}, pages={16}, year={2019}, doi={10.3390/risks7010016}, eprint={1901.08943}, archivePrefix={arXiv}}
@article{liu2019neural, author={Liu, Shuaiqiang and Borovykh, Anastasia and Grzelak, Lech A. and Oosterlee, Cornelis W.}, title={A neural network-based framework for financial model calibration}, journal={Journal of Mathematics in Industry}, volume={9}, number={1}, pages={9}, year={2019}, doi={10.1186/s13362-019-0066-7}}
@misc{stone2018calibrating, author={Stone, Henry}, title={Calibrating rough volatility models: a convolutional neural network approach}, year={2018}, eprint={1812.05315}, archivePrefix={arXiv}}
@misc{jacquier2023random, author={Jacquier, Antoine and Zuric, Zan}, title={Random neural networks for rough volatility}, year={2023}, eprint={2305.01035}, archivePrefix={arXiv}}
@misc{wang2026amortizing, author={Wang, Xiaozhen and Despr{\'e}s, Ana{\"i}s and Dureau, Martin and Buet-Golfouse, Francois}, title={Amortizing the Calibration Triple: A Projection-Consistent Neural Operator for Local-Stochastic Volatility}, year={2026}, eprint={2608.01217}, archivePrefix={arXiv}}
@article{chataigner2020deep, author={Chataigner, Marc and Cr{\'e}pey, St{\'e}phane and Dixon, Matthew}, title={Deep Local Volatility}, journal={Risks}, volume={8}, number={3}, pages={82}, year={2020}, doi={10.3390/risks8030082}, eprint={2007.10462}, archivePrefix={arXiv}}
@article{chataigner2021beyond, author={Chataigner, Marc and Cousin, Areski and Cr{\'e}pey, St{\'e}phane and Dixon, Matthew and Gueye, Djibril}, title={Short Communication: Beyond Surrogate Modeling: Learning the Local Volatility via Shape Constraints}, journal={SIAM Journal on Financial Mathematics}, volume={12}, number={3}, pages={SC58--SC69}, year={2021}, doi={10.1137/20M1381538}, eprint={2212.09957}, archivePrefix={arXiv}}
@article{tegner2021probabilistic, author={Tegn{\'e}r, Martin and Roberts, Stephen}, title={Probabilistic machine learning for local volatility}, journal={Journal of Computational Finance}, year={2021}, doi={10.21314/JCF.2021.012}}
@misc{tegner2019probabilistic, author={Tegn{\'e}r, Martin and Roberts, Stephen}, title={A Probabilistic Approach to Nonparametric Local Volatility}, year={2019}, eprint={1901.06021}, archivePrefix={arXiv}}
@article{cousin2016kriging, author={Cousin, Areski and Maatouk, Hassan and Rulli{\`e}re, Didier}, title={Kriging of financial term-structures}, journal={European Journal of Operational Research}, volume={255}, number={2}, pages={631--648}, year={2016}, doi={10.1016/j.ejor.2016.05.057}}
@article{dumas1998implied, author={Dumas, Bernard and Fleming, Jeff and Whaley, Robert E.}, title={Implied Volatility Functions: Empirical Tests}, journal={The Journal of Finance}, volume={53}, number={6}, pages={2059--2106}, year={1998}, doi={10.1111/0022-1082.00083}}
@article{goncalves2006predictable, author={Gon{\c{c}}alves, S{\'i}lvia and Guidolin, Massimo}, title={Predictable Dynamics in the {S\&P} 500 Index Options Implied Volatility Surface}, journal={The Journal of Business}, volume={79}, number={3}, pages={1591--1635}, year={2006}, doi={10.1086/500686}}
@article{bernales2014can, author={Bernales, Alejandro and Guidolin, Massimo}, title={Can we forecast the implied volatility surface dynamics of equity options? Predictability and economic value tests}, journal={Journal of Banking \& Finance}, volume={46}, pages={326--342}, year={2014}, doi={10.1016/j.jbankfin.2014.06.002}}
@article{medvedev2022multistep, author={Medvedev, Nikita and Wang, Zhiguang}, title={Multistep forecast of the implied volatility surface using deep learning}, journal={Journal of Futures Markets}, volume={42}, number={4}, pages={645--667}, year={2022}, doi={10.1002/fut.22302}}
@article{shang2022dynamic, author={Shang, Han Lin and Kearney, Fearghal}, title={Dynamic functional time-series forecasts of foreign exchange implied volatility surfaces}, journal={International Journal of Forecasting}, volume={38}, number={3}, pages={1025--1049}, year={2022}, doi={10.1016/j.ijforecast.2021.07.011}, eprint={2107.14026}, archivePrefix={arXiv}}
@article{cao2020neural, author={Cao, Jay and Chen, Jacky and Hull, John}, title={A neural network approach to understanding implied volatility movements}, journal={Quantitative Finance}, volume={20}, number={9}, pages={1405--1413}, year={2020}, doi={10.1080/14697688.2020.1750679}}
@article{ruf2020neural, author={Ruf, Johannes and Wang, Weiguan}, title={Neural networks for option pricing and hedging: a literature review}, journal={The Journal of Computational Finance}, year={2020}, doi={10.21314/JCF.2020.390}, eprint={1911.05620}, archivePrefix={arXiv}}
@article{cuchiero2023signature, author={Cuchiero, Christa and Gazzani, Guido and Svaluto-Ferro, Sara}, title={Signature-Based Models: Theory and Calibration}, journal={SIAM Journal on Financial Mathematics}, volume={14}, number={3}, pages={910--957}, year={2023}, doi={10.1137/22M1512338}, eprint={2207.13136}, archivePrefix={arXiv}}
@article{cuchiero2025joint, author={Cuchiero, Christa and Gazzani, Guido and M{\"o}ller, Janka and Svaluto-Ferro, Sara}, title={Joint calibration to {SPX} and {VIX} options with signature-based models}, journal={Mathematical Finance}, volume={35}, number={1}, pages={161--213}, year={2025}, doi={10.1111/mafi.12442}, eprint={2301.13235}, archivePrefix={arXiv}}
@misc{francois2024enhancing, author={Fran{\c{c}}ois, Pascal and Gauthier, Genevi{\`e}ve and Godin, Fr{\'e}d{\'e}ric and P{\'e}rez Mendoza, Carlos Octavio}, title={Enhancing Deep Hedging of Options with Implied Volatility Surface Feedback Information}, year={2024}, eprint={2407.21138}, archivePrefix={arXiv}}
@misc{francois2025deep, author={Fran{\c{c}}ois, Pascal and Gauthier, Genevi{\`e}ve and Godin, Fr{\'e}d{\'e}ric and P{\'e}rez-Mendoza, Carlos O.}, title={Deep Hedging with Options Using the Implied Volatility Surface}, year={2025}, eprint={2504.06208}, archivePrefix={arXiv}}
@misc{gauthier2025deep, author={Gauthier, Genevi{\`e}ve and Godin, Fr{\'e}d{\'e}ric and Legros, S{\'e}bastien}, title={Deep Implied Volatility Factor Models for Stock Options}, year={2025}, doi={10.2139/ssrn.5283770}}
@misc{gauthier2009fitting, author={Gauthier, Pierre and Rivaille, Pierre-Yves Henri}, title={Fitting the Smile, Smart Parameters for {SABR} and {Heston}}, year={2009}, doi={10.2139/ssrn.1496982}}
@article{sirignano2019universal, author={Sirignano, Justin and Cont, Rama}, title={Universal features of price formation in financial markets: perspectives from deep learning}, journal={Quantitative Finance}, volume={19}, number={9}, pages={1449--1459}, year={2019}, doi={10.1080/14697688.2019.1622295}}
```
