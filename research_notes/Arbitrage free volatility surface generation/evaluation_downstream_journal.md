# Evaluation metrics, downstream applications and target-journal requirements for IVS generators

Search cut-off: 1 Nov 2026. The local `paper` and `output` folders were not read.

**Evidence labels used throughout**

- **[FT]** I read the relevant passage in the source's full text.
- **[ABS]** I read the abstract or registry metadata only (arXiv API, Crossref, Kaggle API, GitHub API).
- **[SNIP]** Reported by the search tool's extract of a page I could not open myself. Treat as indirect.
- **[META]** Only the citation is verified. The description of the method is standard background knowledge, and I did not re-read the source.

**Access limits that affect Part 2**

- Direct fetches of `link.springer.com` were redirected to a cookie check. A cookie-keeping download attempt was refused by this environment's safety controls as bot-check circumvention, and I did not try to get around that.
- `web.archive.org` is not reachable from the fetch tool, and the Czech web-archive mirror returned HTTP 403.
- Every statement about the journal's own pages is therefore **[SNIP]**. **Re-read the live guidelines before submitting.**

---

## Generative-model scoring: which metrics should a proposal use?

### Takeaway
No single metric is enough. Theis et al. show that criteria do not transfer and that models must be evaluated for their intended application. A credible apparatus pairs a strictly proper score with a two-sample distance, a tail metric and a path-level metric, then tests the application directly. IVS papers mostly still report only Wasserstein, MAPE and arbitrage rates.

### Cited Findings

**General theory**
- [ABS] Average log-likelihood, Parzen window estimates and visual fidelity are "largely independent" in high dimension. Good performance on one need not imply good performance on another, so "generative models need to be evaluated directly with respect to the application(s) they were intended for"; Parzen estimates should generally be avoided. The paper focuses on image models. — [Theis et al., arXiv:1511.01844](https://arxiv.org/abs/1511.01844)
- [META] Strictly proper scoring rules, including the energy score for multivariate forecasts. — [Gneiting & Raftery 2007, JASA 102(477):359-378](https://doi.org/10.1198/016214506000001437)
- [META] A point forecast must be evaluated with a scoring function consistent for the target functional. — [Gneiting 2011, JASA 106(494):746-762](https://doi.org/10.1198/jasa.2011.r10138)

**Two-sample distances**
- [META] Maximum mean discrepancy kernel two-sample test. — [Gretton et al. 2012, JMLR 13](https://jmlr.org/papers/v13/gretton12a.html)
- [META] Energy distance. — [Székely & Rizzo 2013, JSPI 143(8):1249-1272](https://doi.org/10.1016/j.jspi.2013.03.018)
- [META] Sliced Wasserstein. — [Bonneel et al., J. Math. Imaging Vis. 51(1):22-45](https://doi.org/10.1007/s10851-014-0506-3)
- [ABS] C2ST trains a binary classifier on real versus generated samples. Under P = Q, held-out accuracy should remain near chance. — [Lopez-Paz & Oquab, arXiv:1610.06545](https://arxiv.org/abs/1610.06545)

**Precision and recall**
- [ABS] Precision and recall separate failure modes that one-dimensional scores such as FID cannot distinguish. — [Sajjadi et al., arXiv:1806.00035](https://arxiv.org/abs/1806.00035)
- [ABS] The improved metric uses non-parametric manifold representations and is demonstrated on image generation. — [Kynkäänniemi et al., arXiv:1904.06991](https://arxiv.org/abs/1904.06991)
- [ABS] Even the then-latest precision and recall variants are "not reliable yet". — [Naeem et al., arXiv:2002.09797](https://arxiv.org/abs/2002.09797)
- [ABS] Most metrics were "tailored solely to the image synthesis setup". This paper proposes domain-agnostic α-Precision, β-Recall and Authenticity. — [Alaa et al., arXiv:2102.08921](https://arxiv.org/abs/2102.08921)

**Path and signature methods**
- [META] Signature-based GAN objective. — [Ni et al. 2021, ICAIF](https://doi.org/10.1145/3490354.3494393)
- [ABS] Market simulation in small-data environments, with an overview of evaluation metrics for financial time series. — [Bühler et al., arXiv:2006.14498](https://arxiv.org/abs/2006.14498)
- [ABS] Scoring rules on path space built on signature kernels. — [Issa et al., arXiv:2305.16274](https://arxiv.org/abs/2305.16274)

**Tail-focused generation**
- [ABS] Tail-GAN uses the joint elicitability of VaR and ES as a training objective and targets tail risk across a class of static and dynamic strategies. Now published with 2026 dates. — [Cont et al., Management Science 72(4):2917-2936](https://doi.org/10.1287/mnsc.2023.00936); [arXiv:2203.01664](https://arxiv.org/abs/2203.01664)

**Sequential and anytime-valid tests**
- [ABS] Consistent sequential two-sample tests by betting. — [Shekhar & Ramdas, IEEE Trans. IT 70(2):1178-1203](https://doi.org/10.1109/TIT.2023.3305867)
- [META] Sequential non-parametric multivariate two-sample test. — [Lhéritier & Cazals 2018, IEEE Trans. IT 64(5):3361-3370](https://doi.org/10.1109/TIT.2018.2800658)
- [META] Overview of safe anytime-valid inference. — [Ramdas et al. 2023, Statistical Science 38(4):576-601](https://doi.org/10.1214/23-STS894)
- [ABS] Sequential tests for elicitable functionals via supermartingales. — [Casgrain, Larsson & Ziegel, arXiv:2204.05680](https://arxiv.org/abs/2204.05680)

**What IVS papers actually report**
- [FT, via fetch] Brooks et al. report global W1, sliced Wasserstein over 300 projections, smile and skew, W1 on quantile surfaces (Q5 to Q99), W1 on level, term structure, skew and curvature factors, and the arbitrage-free share. No hedging, VaR or pricing task. — [arXiv:2608.00616](https://arxiv.org/html/2608.00616)
- [FT, via fetch] Jin & Agarwal report MAPE, Diebold-Mariano tests and interval breach rates. — [arXiv:2511.07571](https://arxiv.org/html/2511.07571v3)
- [FT, via fetch] Vuletić & Cont report the arbitrage penalty, out-of-sample PCA comparisons, exceedance ratios and hedging tracking error. — [VolGAN](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/)
- [FT, via fetch] Hao & Ji report RMSE, MAE and CRPS plus negative-part residuals. — [arXiv:2607.29220](https://arxiv.org/html/2607.29220)

**Finance-specific benchmarks**
- [ABS] Ericson et al. propose KPIs covering distribution distance, autocorrelation and backtesting. Their data are financial time series including USD yield curves, not option surfaces. — [arXiv:2401.10370](https://arxiv.org/abs/2401.10370)

### Inferences
- MMD, energy distance, C2ST and precision-recall appear rarely or not at all in the IVS papers I read. Adding them is a cheap, defensible differentiator. **This is drawn from a sample of papers, not a census.**
- Report the energy score on a held-out, time-ordered block, because it is strictly proper and needs only samples. Reserve held-out log-likelihood for models with tractable densities (VAE ELBO bounds and flows differ), and do not compare likelihoods across model classes.
- Precision-recall needs an embedding. Image-feature embeddings do not apply, so use the surface grid, PCA factors or a fixed autoencoder, and declare that choice. Its validity for surfaces is unproven.
- Sequential tests suit a live or rolling evaluation, but they are optional for a proposal. E-backtesting (next section) is the most directly relevant use.

### Gaps
- I found no paper validating precision-recall, C2ST or MMD specifically on IVS data.
- Gretton et al. and Sliced Wasserstein were not re-read. Gretton's JMLR URL was checked for availability only.

---

## Risk backtests: Kupiec, Christoffersen, ES tests and FRTB

### Takeaway
Use the Kupiec, Christoffersen and Basel traffic-light tests for VaR, as Cohen et al. already do for option books. Add ES tests, which Cohen et al. explicitly leave as future work; this is a clear opening. NMRF and stress capital are in MAR33, the modellability test is in MAR31, and desk backtesting and PLA are in MAR32.

### Cited Findings

**VaR and interval tests**
- [META] Proportion-of-failures test. — [Kupiec 1995, J. Derivatives 3(2):73-84](https://doi.org/10.3905/jod.1995.407942)
- [META] Independence and conditional coverage tests. — [Christoffersen 1998, IER 39(4):841-862 (start page verified, end page from memory)](https://doi.org/10.2307/2527341)

**ES tests**
- [SNIP] Risk.net summarises Acerbi & Székely as proposing three ES back-testing methods more powerful than the Basel VaR test. The issue, volume and pages were not visible, so complete them before citing. — [Risk.net](https://www.risk.net/risk-magazine/technical-paper/2381658/back-testing-expected-shortfall)
- [ABS] Elicitability allows competing forecasts to be ranked by realised scores; the paper treats multi-dimensional functionals. — [Fissler & Ziegel 2016, AoS 44(4):1680-1707](https://doi.org/10.1214/16-AOS1439)
- [ABS] Proposes Diebold-Mariano tests for ES based on joint elicitability with VaR. — [Fissler, Ziegel & Gneiting, arXiv:1507.00244](https://arxiv.org/abs/1507.00244)
- [META] Joint quantile and ES regression. — [Dimitriadis & Bayer 2019, EJS 13(1):1823-1871](https://doi.org/10.1214/19-EJS1560)
- [META] Regression-based ES backtest. — [Bayer & Dimitriadis, JFEC 20(3):437-471](https://doi.org/10.1093/jjfinec/nbaa013)
- [META] Backtesting versus model comparison under regulation. — [Nolde & Ziegel 2017, AoAS 11(4):1833-1874](https://doi.org/10.1214/17-AOAS1041)
- [META] ES backtest. — [Du & Escanciano 2017, Management Science 63(4):940-958](https://doi.org/10.1287/mnsc.2015.2342)
- [ABS] Model-free e-process backtests for VaR and ES. Now published with 2026 dates. — [Wang, Wang & Ziegel, Management Science 72(6):4952-4973](https://doi.org/10.1287/mnsc.2023.01659); [arXiv:2209.00991](https://arxiv.org/abs/2209.00991)

**Cohen, Reisinger & Wang (cited in your brief as 2022; journal version is vol. 26 no. 3, 2023, DOI string says 2022)**
- [FT, via fetch] VaR at 0.99 and 0.95 over 1, 2, 5 and 10-day horizons. Tests are Kupiec two-sided and one-sided, Christoffersen independence, conditional coverage and the traffic light. Eurex EURO STOXX 50 and DAX options from OptionMetrics IvyDB Europe; 2002-2018 training and 2019 test (253 samples); 852 long and short portfolios; filtered historical simulation as baseline. — [arXiv:2202.07148](https://ar5iv.labs.arxiv.org/html/2202.07148)
- [FT, via fetch] 1-day VaR 0.99, nSDE versus FHS: coverage 0.9887 vs 0.9742; Kupiec failures 6.92% vs 25.23% of portfolios; Christoffersen 0.70% vs 11.03%; conditional coverage 3.53% vs 24.88%. ES is not backtested. — [same](https://ar5iv.labs.arxiv.org/html/2202.07148)
- [ABS] Published version. — [J. Computational Finance DOI 10.21314/JCF.2022.028](https://doi.org/10.21314/JCF.2022.028)

**Basel citation details**
- [FT] The standard is "Minimum capital requirements for market risk", BCBS, published 14 Jan 2019; a corrected version with errata followed on 25 Feb 2019. It replaces the January 2016 version. — [BIS d457](https://www.bis.org/bcbs/publ/d457.htm)
- [FT] MAR33 is "Internal models approach: capital requirements calculation". This version is effective 1 Jan 2023, first in the consolidated format and updated for the implementation date announced on 27 Mar 2020; the page gives last update 5 Jun 2020. — [MAR33 chapter PDF](https://www.bis.org/committees/bcbs/basel-framework/81327/chapter.pdf); [web page](https://www.bis.org/basel_framework/chapter/MAR/33.htm)
- [FT] MAR33.3: ES at the 97.5th percentile, one-tailed. — [MAR33](https://www.bis.org/committees/bcbs/basel-framework/81327/chapter.pdf)
- [FT] MAR33.4: base horizon of 10 days, scaled across liquidity horizons of 10, 20, 40, 60 and 120 days. — [MAR33](https://www.bis.org/committees/bcbs/basel-framework/81327/chapter.pdf)
- [FT] MAR33.6: stress ES uses "the most severe 12-month period of stress available over the observation horizon". — [MAR33](https://www.bis.org/committees/bcbs/basel-framework/81327/chapter.pdf)
- [FT] MAR33.11(2): banks "must model the volatility surface across both strike price and vertex (ie tenor)". — [MAR33](https://www.bis.org/committees/bcbs/basel-framework/81327/chapter.pdf)
- [FT] MAR33.16: each NMRF uses a stress scenario at least as prudent as the ES calibration (97.5% over a stress period), with a common 12-month stress period per risk class. Banks may, with approval, compute at bucket level for factors belonging to "curves, surfaces or cubes". The liquidity horizon is the greater of MAR33.12 and 20 days. MAR33.17 gives the SES aggregation. — [MAR33](https://www.bis.org/committees/bcbs/basel-framework/81327/chapter.pdf)
- [FT] MAR31.13 (d457 numbering): a risk factor passes the RFET with at least 24 real price observations per year and no 90-day period with fewer than four, or at least 100 over the previous 12 months. — [BCBS d457 with FAQs](https://www.bis.org/publications/201901-standards-minimum-capital-requirements-market-risk.pdf)
- [FT] MAR32.18-19 (d457 numbering): desk-level one-day VaR backtests at 97.5% and 99%. More than 12 exceptions at 99% or 30 at 97.5% moves the desk to the standardised approach. — [same](https://www.bis.org/publications/201901-standards-minimum-capital-requirements-market-risk.pdf)
- [FT] PLA Table 2: Spearman 0.80 (amber) and 0.70 (red); KS 0.09 and 0.12. — [same](https://www.bis.org/publications/201901-standards-minimum-capital-requirements-market-risk.pdf)
- [SNIP] The 97.5% ES is described as roughly equivalent to the 99% VaR used in Basel 2.5. — [BCBS explanatory note](https://www.bis.org/bcbs/publ/d457_note.pdf)

### Inferences
- **Open slot:** ES backtesting of generated option-book scenarios, using Acerbi-Székely, Fissler-Ziegel scoring with DM tests, or e-backtesting. Cohen et al. name it as an extension, and I found no IVS paper doing it.
- Separate two objects. A **backtest** checks whether one model is adequate; a **score comparison** ranks models. Comparing arbitrage-free and unconstrained variants needs the second, so the arbitrage question should use consistent scores with DM or MCS, not only Kupiec pass rates.
- A surface-level bucket under MAR33.16 is a natural hook for generators, particularly illiquid wings and long tenors. Keep the claim modest: I found nothing showing supervisors accept generative models for NMRF stress scenarios.
- Option-implied (risk-neutral) tail measures are not realised-loss backtests. Do not treat the two as interchangeable.

### Gaps
- MAR31 and MAR32 paragraph numbers come from the 2019 d457 text. Confirm them and the thresholds against the current consolidated chapters.
- I did not view the large-cap equity volatility horizon in the MAR33.12 table. I saw small-cap equity volatility at 60 days.

---

## Deep hedging and the claim "no published work has tested whether exact arbitrage-freeness produces measurable downstream benefit"

### Takeaway
**The claim as worded should not be used; it is partly refuted.** At least one peer-reviewed paper (Chataigner et al. 2020) compared hard constraints, soft constraints and no constraints on a downstream task, and exact enforcement did much worse there. VolGAN compared raw with reweighted scenarios on hedging and favoured raw. Two preprints from Sep-Oct 2026 report tail-metric or CVaR gains from stronger admissibility. **A narrower claim survives:** I found no controlled, within-model study that varies only exact static no-arbitrage, measures realised hedging or risk outcomes, and applies statistical inference.

### Cited Findings

**Direct or near-direct downstream evidence**

| Study | Status | What was varied | Downstream task | Result | Main limitation |
|---|---|---|---|---|---|
| Chataigner, Crépey & Dixon 2020 | Peer-reviewed (Risks) | Hard vs soft vs none | Pricing RMSE; Monte Carlo repricing via local vol | Hard constraints much worse | Architecture confounded (sparse vs dense); DAX, 3 days in Aug 2001 |
| Vuletić & Cont (VolGAN) | Peer-reviewed (AMF) | Raw vs arbitrage-reweighted scenarios | Hedging a straddle | Raw favoured | Histogram only; reweighting lowers but does not remove arbitrage |
| Han et al. 2026 | Preprint, Sep 2026 | Same diffusion model, with and without arbitrage fine-tuning | SPX straddle hedging | Mixed: better extreme tail, worse dispersion in places | Near-zero, not exact; no significance test found |
| Luo et al. 2026 (AddMart) | Preprint, Oct 2026 | By-construction model vs different baselines | Option-implied downside CVaR | Lowest error in 5 of 6 settings | Different models; risk-neutral target, not realised losses |
| Láza 2024 | MSc thesis | Arbitrage terms in loss; LP correction | IV prediction accuracy | Loss-based correction improves accuracy | Not peer-reviewed; prediction only |

**Chataigner et al. details** [FT]
- Pricing RMSE on test data: hard (sparse) 28.91, soft (sparse) 4.09, soft (dense) 3.53, no constraints (dense) 3.77. On training data: 28.13, 6.87, 2.28, 2.56. — [arXiv:2007.10462](https://arxiv.org/abs/2007.10462); [Risks 8(3):82](https://doi.org/10.3390/risks8030082)
- Monte Carlo backtesting repricing RMSE across three dates: Tikhonov 5.42, 5.55, 4.60; dense soft with Dupire penalty 10.18, 7.44, 8.18; dense soft without it 68.48, 50.82, 59.39; hard constraints with penalty 48.57, 56.63, 66.23; hard without 50.44, 56.98, 65.50. I reconstructed these columns from a scrambled PDF text layout, so check Table 7 before quoting them. — [same](https://arxiv.org/abs/2007.10462)
- Their conclusion: hard constraints are "the only fail-safe approach" but "reduce too much the representational power of the network numerically". Soft constraints leave only sporadic arbitrage, far from the money. — [same](https://arxiv.org/abs/2007.10462)

**VolGAN details** [FT, via fetch]
- Section 5.5 compares LASSO hedges on raw versus reweighted scenarios using 1,000 samples per method. The Figure 23 histogram favours raw, which the authors attribute to raw outputs better reflecting market behaviour. No statistics are given for the reweighted version. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/)
- Test-set arbitrage penalty, mean: market 0.0096, raw VolGAN 0.0199, reweighted 0.0127. — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/)
- 1-month straddle, 1.2·S₀, non-overlapping positions. 1% VaR: VolGAN+LASSO 13.172, BS delta 34.023, BS delta-vega 14.181. The paper calls static arbitrage constraints "a necessary but not sufficient requirement". — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/)
- [FT] The companion hedging paper uses "raw VolGAN outputs, without scenario re-weighting". — [Cont & Vuletić 2025, Annals of OR](https://doi.org/10.1007/s10479-025-06867-3)

**Han et al. details** [FT]
- Fine-tuning reduces violations "to near zero". Remark 3 concludes that it "improves the tail metrics important for risk management without sacrificing hedging accuracy". — [arXiv:2609.13402](https://arxiv.org/abs/2609.13402)
- Table 1, COVID included, base vs fine-tuned: std 10.55 vs 12.01; 5% VaR 11.16 vs 11.74; 2.5% VaR 16.48 vs 16.93; 1% VaR 21.33 vs 21.11. — [same](https://arxiv.org/abs/2609.13402)
- COVID excluded: 1% VaR 21.54 vs 20.35; 2.5% VaR 16.97 vs 16.41; std 8.33 vs 8.55. Near-money m₀=0.9, 2.5% VaR: 22.79 vs 21.16 and 25.52 vs 21.80. — [same](https://arxiv.org/html/2609.13402)
- My string search of the text found no "significan", "Diebold", "bootstrap", "p-value" or "confidence interval". — [same](https://arxiv.org/abs/2609.13402)

**Luo et al. details** [FT; extracted text found in the shared session scratchpad, with title and authors confirmed via the arXiv API]
- CVaR-MAE (×10⁻²), AddMart vs HyperIV: SPY 180d 1.87 vs 1.89; SPY 1y 2.27 vs 4.76; QQQ 180d 3.05 vs 2.88; QQQ 1y 3.12 vs 4.65; NVDA 180d 3.86 vs 4.72; NVDA 1y 2.42 vs 5.39. — [arXiv:2610.25671](https://arxiv.org/abs/2610.25671)
- Invalid-density rate before repair: AddMart none; HyperIV 10-100%; GNO 5.2-100%; VAE 100%. Baselines need clipping and renormalisation, so their CVaR depends on the repair. — [same](https://arxiv.org/abs/2610.25671)
- The authors state the experiment "does not constitute a forecast of realized portfolio losses". The reference is itself a non-negative fitted distribution. — [same](https://arxiv.org/abs/2610.25671)
- Within-model ablation: exact linear decoder 0.000% calendar violations with SPY IV-MAE 0.56, cropped 3.855% with 0.56, circular 3.652% with 0.55. So exactness cost no reconstruction accuracy here, but this ablation was not carried through to CVaR. — [same](https://arxiv.org/abs/2610.25671)

**Láza thesis** [FT]
- Loss-based correction reduces out-of-sample errors by a further 8% at 1 day and up to 16% at 1 month, with a DM test, while reducing violations by 95%. LP correction is more efficient at reducing arbitrage. — [Erasmus MSc thesis, Aug 2024](https://thesis.eur.nl/pub/72884/JakubLaza_MScThesis_final3.pdf)

**The named papers that do not test the question**
- Cohen et al. [FT, via fetch]: no VaR comparison of arbitrage-free against unconstrained models, so nothing isolates the benefit. — [arXiv:2202.07148](https://ar5iv.labs.arxiv.org/html/2202.07148)
- Brooks et al. [FT, via fetch]: no downstream test; penalties are soft. Pushing the arbitrage-free share to 99.9% raises global W1 from 0.0028 to 0.0306, and Q99 error reaches 23.78. Arbitrage-free rates: L-FM 90.8%, data 76.6%. — [arXiv:2608.00616](https://arxiv.org/html/2608.00616)
- Jin & Agarwal [FT, via fetch and string search]: penalty cuts violations by about 3.5 times with no forecast-accuracy loss. Soft penalty; no hedging or VaR experiment found. — [arXiv:2511.07571](https://arxiv.org/html/2511.07571v3)
- Ning et al. [string search]: "hedg" does not occur in the arXiv text. Arbitrage-free by construction through SDE parameters. — [SIAM J. Fin. Math. 14(4):1004-1027](https://doi.org/10.1137/21M1443546)
- Buchegger & Gonon [FT]: says the value of IVS forecasts "should ultimately be assessed in downstream applications" and leaves this as future work. — [arXiv:2608.22478](https://arxiv.org/abs/2608.22478)
- Wang, Liu & Vuik [FT, via fetch]: static margins and reconstruction only. "Local stability does not imply a global no-arbitrage guarantee." — [arXiv:2609.00332](https://arxiv.org/html/2609.00332)
- Hao & Ji [FT, via fetch]: no downstream test. "Stronger geometric penalization can reduce residual violations but may also degrade fitting accuracy." — [arXiv:2607.29220](https://arxiv.org/html/2607.29220)
- FuNVol [FT]: a delta-hedging P&L check for faithfulness to history, with no arbitrage comparison. — [arXiv:2303.00859](https://arxiv.org/abs/2303.00859)

**Assertions without a test**
- [FT] "An implied volatility surface that admits even slight arbitrage is a significant issue for any downstream pricing and risk model." Small residual violations "translate into locally undefined or negative local volatility". — [Wiedemann et al., arXiv:2606.13803](https://arxiv.org/abs/2606.13803)
- [FT] Only hard constraints theoretically guarantee a positive Dupire local volatility. — [Chataigner et al.](https://arxiv.org/abs/2007.10462)

**Deep hedging background**
- [META] Deep hedging framework. — [Buehler et al. 2019, QF 19(8):1271-1291](https://doi.org/10.1080/14697688.2019.1571683)
- [ABS] GAN-based equity option market simulators; the abstract does not mention arbitrage. — [Wiese et al., arXiv:1911.01700](https://arxiv.org/abs/1911.01700)
- [META] Quant GANs. — [Wiese et al. 2020, QF 20(9):1419-1440](https://doi.org/10.1080/14697688.2020.1730426)
- [FT, snippet of text] Discrete local volatilities guarantee no static arbitrage in the reconstructed surface; removal of statistical arbitrage is treated separately. — [Wiese et al., arXiv:2112.06823](https://arxiv.org/abs/2112.06823)
- [META] Deep hedging under rough volatility. Does not vary surface arbitrage, as far as the title and scope indicate; not read in full. — [Horvath et al. 2021, Risks 9(7):138](https://doi.org/10.3390/risks9070138)
- [ABS] Absence of statistical arbitrage is equivalent to a risk-neutral measure when there are no transaction costs. — [Buehler et al., arXiv:2103.11948](https://arxiv.org/abs/2103.11948)
- [FT] **Dynamic statistical arbitrage does have a tested effect.** A hedge trained under P mixes a true hedge with a speculative component. The risk-neutral hedge has a less wide-tailed P&L and is more robust to drift error. — [Buehler et al., arXiv:2111.07844](https://arxiv.org/abs/2111.07844)
- [FT] François et al. use the surface as a deep-hedging input and examine statistical arbitrage relative to the risk measure, not static surface arbitrage. — [arXiv:2504.06208](https://arxiv.org/abs/2504.06208)

### Inferences
**Suggested wording for the proposal**

> "To our knowledge, as of November 2026, no study isolates the effect of exact static no-arbitrage on realised hedging or risk outcomes using a within-model design with formal inference. Existing evidence is partial and mixed: exact architectural constraints have degraded pricing and repricing (Chataigner et al., 2020); penalty-based reweighting did not help hedging in one study (Vuletić and Cont); and near-zero-violation fine-tuning and by-construction models improved some tail metrics in recent preprints (Han et al., 2026; Luo et al., 2026)."

**Why this matters**
- The gap is closing. Two relevant preprints appeared in the two months before this search, so **re-run the search just before submission**.
- Evidence so far does not support assuming that exact is better. An honest hypothesis has three parts: accuracy cost, tail-risk benefit, and repair dependence. The result could be null.
- Han's differences look small relative to dispersion: a 0.22 gain in 1% VaR against a standard deviation of about 10-12. Without formal testing they should not be read as established.
- VolGAN's test window (17 Jun 2019 to 28 Feb 2023) gives roughly 44 non-overlapping one-month positions per strike. A 1% VaR cannot be estimated meaningfully on that sample. A credible design needs overlapping positions with HAC-robust inference, multiple moneyness levels, or a daily rolling book.

**Recommended experiment**
1. **Factorial ablation.** Same base generator, same seeds, same data, with four arms: none, soft penalty, post-hoc projection or repair, exact by construction. Vary the penalty strength too. This removes the architecture confound in Chataigner et al. and Luo et al.
2. **Fix the hedging pipeline.** Use the published LASSO scenario hedge with half-spread costs as a common benchmark, plus delta and delta-vega.
3. **Risk block.** Option-book VaR with Kupiec, Christoffersen and traffic light as in Cohen et al.; ES by score comparison.
4. **Pricing block.** Dupire local-vol Monte Carlo repricing on market prices, plus a path-dependent payoff if feasible.
5. **Inference.** DM or Giacomini-White across arms, MCS across all models, multiple-testing control, and time-ordered splits (Arratia et al. 2025 show leakage from random splits in this literature).
6. **Dose-response.** Regress downstream loss on the residual arbitrage measure across arms and penalties. Report the point at which residual arbitrage stops mattering.
7. **Bid-ask stratification.** Separate violations inside and outside the spread (see the next section).

### Gaps
- Cont & Vuletić 2023 (Simulation of Arbitrage-Free IVS) was inaccessible at Taylor & Francis (HTTP 403). I know it from its citation and from search extracts only, so whether it has a downstream test is unconfirmed.
- Horvath et al. and Wiese et al. 2019 were not read in full. Han and Luo are unrefereed, and Han's Table 1 layout was partly scrambled in text extraction; the COVID-excluded std comes from the HTML version.
- "No study found" is a search result, not proof of absence. Paywalled journals and proprietary bank work are likely under-represented.
- I did not assess hand-repair effects on pricing beyond the above: [Fengler 2009](https://doi.org/10.1080/14697680802595585), [Aït-Sahalia & Duarte 2003](https://doi.org/10.1016/S0304-4076(03)00102-7) and [Ulrich & Walther 2020](https://doi.org/10.1007/s11147-020-09166-0) are possibly relevant and unread.

---

## Option-surface fragility and forecast comparison

### Takeaway
Market data are themselves not arbitrage-free at mid, and violations coincide with wide spreads. A credible evaluation therefore tests against bid-ask bounds, reports errors in both IV and price, and keeps the estimation and evaluation losses aligned. Compare forecasts with DM, Giacomini-White and MCS.

### Cited Findings

**Bid-ask treatment**
- [FT] Non-zero arbitrage penalties coincide with high bid-ask spreads, "consistent with the notion of no-arbitrage, since the arbitrage penalty is calculated using implied volatilities of mid-prices". — [Cont & Vuletić 2025](https://doi.org/10.1007/s10479-025-06867-3)
- [FT, via fetch] Only 76.6% of Brooks et al.'s SVI-calibrated data surfaces pass all tested static conditions. — [arXiv:2608.00616](https://arxiv.org/html/2608.00616)
- [FT, via fetch] VolGAN's market data mean penalty is 0.0096. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/)
- [ABS] SANOS calibration is a linear program that incorporates bid-ask spreads directly through linear penalties or inequalities. — [Buehler et al., arXiv:2601.11209](https://arxiv.org/abs/2601.11209)
- [FT] Linear interpolation is "the most expensive" and unsuitable if the surface drives automated trading such as Deep Hedging. — [same](https://arxiv.org/abs/2601.11209)
- [META, code ABS] Detecting and repairing arbitrage in traded prices. — [Cohen et al. 2020, AMF 27(5):345-373](https://doi.org/10.1080/1350486X.2020.1846573); [code](https://github.com/vicaws/arbitragerepair)
- [FT, via fetch] Han et al. use half the bid-ask spread as the transaction cost and vega-weighted Nadaraya-Watson smoothing. — [arXiv:2609.13402](https://arxiv.org/html/2609.13402)
- [FT] Checks are finite-grid and interior-only; a positive discrete margin does not guarantee no arbitrage on the continuous domain. — [Wang et al., arXiv:2609.00332](https://arxiv.org/html/2609.00332)

**IV versus price error, and loss choice**
- [SNIP] Consistency matters most: estimation and evaluation losses should be identical. Aligning them cut RMSE by over 50% for the practitioner Black-Scholes model on S&P 500 options. — [Christoffersen & Jacobs 2004, JFE 72(2):291-318](https://doi.org/10.1016/j.jfineco.2003.02.001); [CIRANO version](https://depot.erudit.org/bitstream/000058dd/1/2003s-52.pdf)
- [FT] The CIRANO 2003 version discusses $MSE, %MSE and implied-volatility losses, but the string "vega" does not occur in it. **Do not attribute vega-weighting to this paper.** — [same](https://depot.erudit.org/bitstream/000058dd/1/2003s-52.pdf)
- [SNIP] A separate 2009 paper on DAX options, by **Bams, Lehnert and Wolff** (Crossref-verified authors; not Christoffersen and Jacobs), suggests squared pricing error may serve as a general-purpose loss. — [Management Science 55(5):853-862](https://doi.org/10.1287/mnsc.1080.0976)
- [META] Multifactor stochastic volatility and the smirk. — [Christoffersen, Heston & Jacobs 2009, MS 55(12):1914-1932](https://doi.org/10.1287/mnsc.1090.1065)
- [META] Variance-dependent pricing kernel. — [Christoffersen, Heston & Jacobs 2013, RFS 26(8):1963-2006](https://doi.org/10.1093/rfs/hht033)
- [META] Measurement errors in IV. — [Hentschel 2003, JFQA 38(4)](https://doi.org/10.2307/4126743)
- [META] Option panel inference. — [Andersen, Fusari & Todorov 2015, Econometrica 83(3):1081-1145](https://doi.org/10.3982/ECTA10719)
- [FT] Arratia et al. replicate Cao et al.'s neural IV model and argue its performance is inflated by leakage from randomised splits of time-series data. — [Computational Economics 68(4):3323-3345](https://doi.org/10.1007/s10614-025-11172-z)

**Forecast comparison tests**
- [META] Predictive-accuracy test. — [Diebold & Mariano 1995, JBES 13(3):253-263](https://doi.org/10.1080/07350015.1995.10524599)
- [META] Conditional predictive ability. — [Giacomini & White 2006, Econometrica 74(6):1545-1578](https://doi.org/10.1111/j.1468-0262.2006.00718.x)
- [META] Model Confidence Set. — [Hansen, Lunde & Nason 2011, Econometrica 79(2):453-497](https://doi.org/10.3982/ECTA5771)
- [FT, via fetch] Jin & Agarwal apply Diebold-Mariano to IVS forecasts, significant at the 0.1% level against all competitors. MAPE 3.00% vs VAR(1) 3.32%, VolGAN 3.84%, PCA-AR(1) 3.90%. — [arXiv:2511.07571](https://arxiv.org/html/2511.07571v3)

### Inferences
- **Report arbitrage twice:** at mid, and after allowing bid-ask tolerance. A generator can look worse than the market purely because surfaces were calibrated at mid.
- Check on a denser grid than the one trained on, plus Durrleman or density-based checks. Report integrated negative density mass, as Luo et al. do, not only a binary pass rate.
- Report IV RMSE, a price RMSE and a vega-weighted measure, plus the share of quotes inside the bid-ask interval. Vega-weighted price error approximates IV error near the money and differs in the wings. This is my reasoning, so verify against a citable source before relying on it.
- Surface smoothing before training (SVI, Nadaraya-Watson) changes the arbitrage content of the "real" data. Disclose it, and test sensitivity to the smoother.
- American-style options need early-exercise treatment before a European IV surface is built (relevant to SPY; see the next section).

### Gaps
- I could not verify a source stating that Christoffersen, Heston and Jacobs use a vega-weighted IV approximation. I recall this from memory for their 2013 paper. Check before citing it for that purpose.
- Hentschel, Andersen et al. and Giacomini-White are citation-verified only.

---

## Public option data and benchmark code for reproducibility

### Takeaway
Licensed data (OptionMetrics, Cboe) are the quality benchmark but cannot be shared. The reproducible path is a public panel, with its **limits disclosed**. Kaggle licence labels are uploader assertions and are not evidence of redistribution rights. Reproducibility should combine a public-data replication with licensed results.

### Cited Findings

**Licensed or paid sources**

| Source | What is verified | Status | Evidence |
|---|---|---|---|
| OptionMetrics IvyDB US | From Jan 1996; EOD prices, IV, Greeks. WRDS through Aug 2023 per a dated page; annual updates. "Must be used for academic purposes only" per Princeton | Licensed; vendor redistribution clause not found | [SNIP Princeton](https://libguides.princeton.edu/econ-finance/options); [WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/optionmetrics) |
| Cboe DataShop Option EOD Summary | Snapshots at 15:45 ET and end of day. Academic discount 50% with $500 minimum | Paid; US redistribution terms not confirmed | [SNIP product](https://datashop.cboe.com/option-quotes-end-of-day-with-calcs); [academic discount](https://datashop.cboe.com/academic-discount) |
| OptionsDX | Brooks et al. use its SPX EOD data for 2020-2023 | Licence not stated in the paper | [arXiv:2608.00616](https://arxiv.org/html/2608.00616) |
| Tardis (Deribit history) | Deribit data since 2019-03-30; `markprice.options` since 2019-10-01; sample CSV files | Terms not found | [SNIP Tardis](https://docs.tardis.dev/historical-data-details/deribit.md) |

- [SNIP] The Deribit `public/get_book_summary_by_currency` endpoint is public but gives current summary data, not a history. — [Deribit docs](https://docs.deribit.com/api-reference/market-data/public-get_book_summary_by_currency.md)

**Kaggle panels** [ABS, Kaggle API, retrieved 1 Nov 2026]

| Dataset | Stated range | Licence label | Notes |
|---|---|---|---|
| [kylegraupe SPY option chains](https://www.kaggle.com/datasets/kylegraupe/spy-daily-eod-options-quotes-2020-2022) | 01-2020 to 12-2022 (subtitle says Q1 2019: internal inconsistency) | CC0 | 4 pm quotes; American-style; no provenance given. Sibling sets for TSLA, AAPL, NVDA, QQQ |
| [dudesurfin SPY EOD](https://www.kaggle.com/datasets/dudesurfin/spy-options-eod-volatility-surface-2010-2023) | 2010-2023 | MIT | States source is OptionsDX; unfiltered, with bid, ask, IV, Greeks |
| [harshitsama AAPL & SPY surface](https://www.kaggle.com/datasets/harshitsama/aapl-spy-options-volatility-surface) | 2016-2023 | CC0 | Search listing only: "validated" IV from 5.1M quotes |
| [benjaminbtang SPY](https://www.kaggle.com/datasets/benjaminbtang/spy-options-2010-2023-eod) | 2010-2023 | Unknown | Avoid unless licence is resolved |
| [senthilkumarvaithi Nifty 2024](https://www.kaggle.com/datasets/senthilkumarvaithi/historical-nifty-options-2024-all-expiries) | 2024, all expiries | Apache 2.0 | Files per expiry and trade day; no provenance |
| [pariminikhil NIFTY chain](https://www.kaggle.com/datasets/pariminikhil/nifty-option-chain-3-oct-24-to-24-mar-26) | Oct 2024 to Mar 2026, 1-minute | CC BY-NC-SA 4.0 | Last 10 trading days per expiry only; Greeks from py_vollib with r = 10% |
| [ayushsacri Nifty/BankNifty](https://www.kaggle.com/datasets/ayushsacri/indian-nifty-and-banknifty-options-data-2020-2024) | 2020-2024 | Unknown | Longest NSE panel found; licence unresolved |
| [samardubey Nifty/BankNifty](https://www.kaggle.com/datasets/samardubey/niftybanknifty-options-data) | Not stated in listing | MIT | Provenance not checked |
| [kaalicharan9080 NSE F&O](https://www.kaggle.com/datasets/kaalicharan9080/nse-future-and-options-data) | 2024 | CC0 | Index and stock F&O |

**NSE and Indian-market studies**
- [SNIP, informal forum source] NSE historical contract-wise files and bhavcopies are the usual route. An old-site notice raises doubts on continued access; terms are unconfirmed. — [TradingQnA](https://tradingqna.com/t/is-nse-stock-option-historical-data-no-longer-available/145329)
- [SNIP] The R package `nser` downloads bhavcopies and cites NSE as source. — [nser vignette](https://search.r-project.org/CRAN/packages/nser/vignettes/bhav.html)
- [SNIP] U-shaped smile on Nifty options; IV is higher at shorter maturities. — [Shaikh & Padhi 2014, J. Indian Business Research 6(3):231-254](https://doi.org/10.1108/JIBR-12-2013-0103)
- [SNIP] NSE data June 2001 to May 2011: call and put IV carry information on future realised volatility. — [Padhi & Shaikh 2014, JBEM 15(5):915-934](https://doi.org/10.3846/16111699.2013.793605)
- [SNIP] Parametric Nifty IVS models. — [Dash 2019, IJFE, via IDEAS](https://ideas.repec.org/a/wsi/ijfexx/v06y2019i03ns2424786319500282.html)
- [SNIP] 80.66% to 94.47% of IVS variation explained by three principal components. — [SFU project](https://summit.sfu.ca/item/13059)
- [SNIP] **Target-journal evidence:** Computational Economics has published NIFTY option-pricing deep learning. — [Sharma & Verma 2025, 68(2):1801-1814](https://doi.org/10.1007/s10614-025-11117-6); [Sharma, Verma & Singh, 65(6):3751-3778](https://doi.org/10.1007/s10614-024-10689-z)

**Other public-data leads**
- [ABS] 6,034 hourly Binance BTC and ETH option surfaces, May-Oct 2023. — [Singh et al., arXiv:2606.16961](https://arxiv.org/abs/2606.16961)

**Benchmark code** [ABS, GitHub API, retrieved 1 Nov 2026]

| Repository | Purpose | Licence |
|---|---|---|
| [milenavuletic/VolGAN](https://github.com/milenavuletic/VolGAN) | VolGAN | **None stated** |
| [BrianNingUT/ArbFreeIV-VAE](https://github.com/BrianNingUT/ArbFreeIV-VAE) | Ning et al. VAE demos | CC0-1.0 |
| [vicaws/arbitragerepair](https://github.com/vicaws/arbitragerepair) | Detect and repair arbitrage | MIT |
| [vicaws/neuralSDE-marketmodel](https://github.com/vicaws/neuralSDE-marketmodel) | Arbitrage-free neural SDE | MIT |
| [hansbuehler/deephedging](https://github.com/hansbuehler/deephedging) | Deep hedging engine | GPL-3.0 |
| [amuguruza/NN-StochVol-Calibrations](https://github.com/amuguruza/NN-StochVol-Calibrations) | Deep Learning Volatility | MIT |
| [JPNotleks/VolaDiff](https://github.com/JPNotleks/VolaDiff) | Diffusion for arbitrage-free surface forecasts; link to a paper not confirmed | GPL-3.0 |
| [daniel-norouzi-m/pre-training-transformers-for-no-arbitrage-implied-volatility-surfaces](https://github.com/daniel-norouzi-m/pre-training-transformers-for-no-arbitrage-implied-volatility-surfaces) | Transformer surfaces | MIT |
| [gavinwunz/volsurface](https://github.com/gavinwunz/volsurface) | Deribit SSVI-style surface pipeline | MIT |

- [FT] Arratia et al. publish data and code on GitHub (the PDF's Data Availability URL extracted with broken spacing, apparently `daou1997/Volatility_Forecasting_DSM`; confirm from the article). — [Computational Economics](https://doi.org/10.1007/s10614-025-11172-z)

### Inferences
- **A CC0 or MIT tag on Kaggle does not establish rights.** The dudesurfin set says its data came from a product page at OptionsDX, so the uploader's MIT label may not bind or clear the vendor's terms. This is my reading, not legal advice. Ask the vendor before redistribution, or share code and derived statistics only.
- **Recommended tiering:** (1) licensed OptionMetrics SPX results where WRDS access exists, sharing code only; (2) a full replication on a public panel with a documented cleaning script.
- **SPY is American-style,** so public SPY replication needs de-Americanisation or an explicit caveat. Nifty index options are, from my background knowledge, European-style, which would make them cleaner for static tests. Verify on NSE's contract specifications.
- **Differentiator:** I found no arbitrage-free or generative IVS study on NSE data. This is a possible contribution, but the data's provenance and licence are the main risk. Weekly-heavy short tenors may also make long-tenor surfaces hard to build.
- VolGAN has no stated licence, so ask the authors before redistributing a modified version. Running it for comparison is a separate matter worth checking.

### Gaps
- I found no authoritative statement of NSE's terms for academic reuse, or OptionMetrics' redistribution clause. Check with NSE and your WRDS subscription agreement.
- I did not inspect the actual columns or quality of Kaggle files, apart from the dudesurfin dictionary.
- Tail-GAN code location and an official Jin-Agarwal repository could not be confirmed. My guessed repository names returned "Not Found".

---

## Existing surveys overlapping ours

### Takeaway
I found **no dedicated survey of arbitrage-free or generative IVS models** as of 1 Nov 2026. Adjacent reviews cover either neural option pricing (mostly pre-generative) or synthetic financial data (with little or no option-surface content). Differentiate on three things they lack: constraint enforcement taxonomy, IVS-specific evaluation, and downstream evidence. **Search again before submission, given the 2026 preprint rate.**

### Cited Findings

Counts below are case-insensitive line matches in extracted PDF text. They indicate coverage only and can miss split or image text.

| Survey | Covers | Omits or barely covers | Basis |
|---|---|---|---|
| [Ruf & Wang 2020, J. Comp. Finance](https://doi.org/10.21314/JCF.2020.390) ([arXiv:1911.05620](https://arxiv.org/abs/1911.05620)) | Over a hundred ANN pricing and hedging papers, compared by features, outputs, benchmarks, metrics, data partition | Generative IVS: notes Wiese et al. appeared "just after finishing this survey". No-arbitrage only in passing (10 hits, several from references) | FT, grep |
| [Potluru et al., arXiv:2401.00081](https://arxiv.org/abs/2401.00081) | Synthetic data across tabular, time-series, event-series, unstructured | 0 "arbitrage", 0 "implied vol" or "volatility surface" hits | ABS, grep |
| [Eckerli & Osterrieder, arXiv:2106.06364](https://arxiv.org/abs/2106.06364) | GANs in finance, overview and three GAN tests on time series | 0 "arbitrage", 0 IVS hits | ABS, grep |
| [Meldrum et al., arXiv:2510.26076](https://arxiv.org/abs/2510.26076) | Systematic review of 72 studies since 2018, GANs and VAEs | 0 "arbitrage", 0 IVS hits | ABS, grep |
| [Ericson et al., arXiv:2401.10370](https://arxiv.org/abs/2401.10370) | Comparative review with KPIs including backtesting; VaR application | 0 "arbitrage", 0 IVS hits; focus on yield curves and equity-like series | ABS, grep |
| [Assefa et al. 2020, ICAIF](https://doi.org/10.1145/3383455.3422554) | Generating synthetic data in finance | Not read | Citation only |
| [Feng et al. 2026, Memetic Computing 18(2)](https://doi.org/10.1007/s12293-026-00513-6) and [companion](https://doi.org/10.1007/s12293-026-00512-7) | Generative AI in finance: techniques; applications | Not read; **check for IVS content** | Citation only |
| [Gunnarsson et al. 2024, IRFA 93](https://doi.org/10.1016/j.irfa.2024.103221) | AI and ML prediction of realised vol and implied vol **indices** | Surfaces and arbitrage appear out of scope, from the abstract extract | SNIP |
| [Ge et al. 2022, ACM CSUR 55(1)](https://doi.org/10.1145/3483596) | NN volatility forecasting; 35 studies; IV used in only 3 | Not surfaces | SNIP |
| [arXiv:2511.21588](https://arxiv.org/abs/2511.21588) | PRISMA review of ML and DL in computational finance | 0 "arbitrage", 0 IVS hits | SNIP, grep |
| [Arratia et al. 2025, Computational Economics](https://doi.org/10.1007/s10614-025-11172-z) | **In the target journal:** critical review and replication on IV forecasting, leakage and feature engineering | Generative models and arbitrage are not its focus (front matter read only) | FT partial |
| [Praveen et al. 2025, Computational Economics 67(2):963-989](https://doi.org/10.1007/s10614-025-10899-z) | **In the target journal:** review of financial time series forecasting | Not an IVS review, judging from title and keywords | SNIP |

**Items in your brief that are not what they were listed as, or could not be found**
- [META] Hutchinson, Lo & Poggio 1994 is primary research, not a survey. — [JF 49(3):851-889](https://doi.org/10.1111/j.1540-6261.1994.tb00081.x)
- [META] Horvath, Muguruza & Tomas ("Deep learning volatility") is primary research, not a survey. — [QF 21(1):11-27](https://doi.org/10.1080/14697688.2020.1817974)
- **Not found:** a Horvath survey titled "Deep learning in option pricing"; any Mahajan survey; any Liu "Survey of deep generative models in finance". Do not cite these unless the sources are located.
- [SNIP] The nearest Liu-related items are TU Delft project descriptions (not surveys). — [Liu & Vuik report](https://homepage.tudelft.nl/d2b4e/numanal/ma.pdf); [follow-up](https://diamhomes.ewi.tudelft.nl/~kvuik/numanal/hu.pdf)
- [SNIP] Emergent Mind topic pages exist for IVS but are aggregator summaries, not citable surveys. — [Emergent Mind](https://www.emergentmind.com/topics/arbitrage-free-implied-volatility-surface-forecasting)

### Inferences
Suggested differentiation statement:

> "Prior reviews address neural option pricing without the generative and constraint-enforcement literature (Ruf and Wang), or synthetic financial data without option-surface structure (Potluru et al.; Eckerli and Osterrieder; Meldrum et al.). None, to our knowledge, compares how arbitrage constraints are enforced in IVS generators, standardises how they are evaluated, or synthesises the evidence on downstream effects."

Arratia et al. sits in the target journal and is highly relevant: cite it, and show compliance with its leakage warnings.

### Gaps
- The two Feng et al. surveys, Assefa et al., and the Praveen and Gunnarsson reviews were not read in full. Their omissions are unconfirmed.
- Other researchers may be covering the IVS method literature, so a survey I missed might surface there.

---

## Journal fit and formal requirements: Computational Economics (Springer, 10614)

### Takeaway
"Critical reviews" are within stated scope, and the journal has recently published reviews on volatility and forecasting. However, the same sentence pairs "state of the art reports" with "invited authors", so **a pre-submission enquiry to the editor is sensible**. Key rules: 150-250 word abstract, 4-6 keywords, author-year references, editable sources, and Statements and Declarations after the References. A JEL requirement was not confirmed.

### Cited Findings

All from extracts of the journal's own pages unless marked otherwise, so all **[SNIP]**.

**Aims and scope**
- The journal publishes research using advanced computing for complex problems across economics, including computational econometrics, agent-based methods and machine learning, dynamic systems and optimisation, and hardware and software developments. — [Aims and scope](https://link.springer.com/journal/10614/aims-and-scope)
- It publishes "state of the art reports by invited authors, brief software reports, critical reviews and special issues". — [same](https://link.springer.com/journal/10614/aims-and-scope)
- It is the official journal of the society, worded there as "Society of Computational Economics" (the society's site uses "for"). — [same](https://link.springer.com/journal/10614/aims-and-scope); [comp-econ.org](https://comp-econ.org)

**Requirements**

| Item | Requirement | Source |
|---|---|---|
| Abstract | 150-250 words; no undefined abbreviations or unspecified references | [Guidelines](https://link.springer.com/journal/10614/submission-guidelines) |
| Keywords | 4-6 | same |
| JEL | **Not confirmed** (see below) | n/a |
| Format | "Manuscripts should be submitted in LaTeX"; Springer Nature template recommended; Word also accepted | same |
| Source files | Editable sources, style files, figures and compiled PDF. An incomplete set means "not being considered for review" | same |
| In-text citation | Author and year in parentheses | same |
| Reference list | Alphabetical by first author; italic journal names; full-link DOIs where available; only cited works; APA 7 encouraged for number of authors | same |
| Declarations | Under "Statements and Declarations", **after the References**. Missing statements mean the submission is returned as incomplete | same |
| Author contributions, competing interests | Entered through the submission interface; only that information is published | same |
| Competing interests | Financial and non-financial; 3-year look-back before the work began | same |
| Funding | Agency and grant number; a sample covers no funding | same |
| Data availability | Springer Nature research data policy; statement required for original research; persistent identifiers for data citations | same |
| Permissions | Copyright-holder permission for print and online, with evidence; material lacking evidence is assumed to be the authors' own; costs not refunded | same |

**Figures**
- Vector preferably EPS; halftones TIFF; MS Office accepted. Fonts embedded. Named "Fig" plus number. — [Guidelines](https://link.springer.com/journal/10614/submission-guidelines)
- Line art at least 1200 dpi, halftones 300, combination 600. Colour RGB, 8 bits per channel. — [same](https://link.springer.com/journal/10614/submission-guidelines)
- Captions go in the text file, not the figure; previously published figures cite the source at the caption end. — [same](https://link.springer.com/journal/10614/submission-guidelines)
- Large-size journals: 84 or 174 mm wide, up to 234 mm high. Small-size: 119 mm wide, up to 195 mm high. Which applies to this journal was not shown. — [same](https://link.springer.com/journal/10614/submission-guidelines)
- Online colour is free; print colour costs authors extra. — [same](https://link.springer.com/journal/10614/submission-guidelines)

**LaTeX template**
- [FT] Version 3.1, December 2024. Class options: `sn-basic`, `sn-nature`, `sn-mathphys-num`, `sn-mathphys-ay`, `sn-aps`, `sn-vancouver-num`, `sn-vancouver-ay`, `sn-apa`, `sn-chicago`. The sample uses `\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}`. — [Overleaf](https://www.overleaf.com/latex/templates/springer-nature-latex-template/myxmhdsbzkyd)
- [FT] Template comments: "Submit your LaTeX manuscript as one .tex document" and "Please do not use \input{...} to include other tex files". The journal's guidelines and policies take precedence. — [same](https://www.overleaf.com/latex/templates/springer-nature-latex-template/myxmhdsbzkyd)
- [SNIP] Upload the correct `.bst` and reference the chosen bibliography file in the `.tex`. — [Springer Nature Support](https://support.springernature.com/en/support/solutions/articles/6000250920-latex-template-package-for-article-book-submissions)
- [SNIP] Another Springer journal (466) says authors may use `sn-basic.bst`. Not confirmed for this one. — [Journal 466 guidelines](https://link.springer.com/journal/466/submission-guidelines)

**Evidence on what it publishes**
- [ABS] Arratia et al. carry "A Critical Review" in the title. — [Computational Economics 68(4):3323-3345](https://doi.org/10.1007/s10614-025-11172-z)
- [ABS] Praveen et al. carry "A Comprehensive Review" in the title. — [67(2):963-989](https://doi.org/10.1007/s10614-025-10899-z)
- [ABS] Generative pricing article. — [Cho, Lee & Kim, 68(4):3287-3321](https://doi.org/10.1007/s10614-025-11171-0)
- [FT] The Arratia et al. PDF has "Keywords" and no "JEL" string. It places Funding, Data Availability and Competing interests near the end, and gives GitHub code. — [repository copy](https://upcommons.upc.edu/bitstreams/0846a55b-aaee-4f14-9f04-93f5fdc1fafc/download)

**Journal metrics (low confidence)**
- [SNIP] Editor-in-chief named as Hans M. Amman. — [Journal home](https://link.springer.com/journal/10614)
- [SNIP] Impact factor 3.120 for 2025 per an aggregator; not confirmed against JCR. — [SciJournal](https://scijournal.org/comput-econ)
- [SNIP] First decision: 88 days (2021 archived page) vs a median of 4 days (current page). These conflict and may measure different things. — [search result summary of journal pages](https://link.springer.com/journal/10614)

### Inferences
- **Article type:** present it as a "critical review", not a "state of the art report", to avoid implying the invited category. Original comparative evidence (even a small reproducible benchmark) would strengthen fit given the journal's computational focus. Confirm by emailing the editor before submitting.
- **JEL:** the guideline extracts are silent, and one recent published article has none, so JEL looks optional or absent. This is inference from limited evidence. Prepare 2-4 codes (for example G13, C45, C63) in case the portal asks. These are my suggestions, not journal-specified.
- **Style option:** with author-year citations and APA number-of-authors guidance, `sn-apa` or `sn-basic` look the most natural. Neither is stated as required, so check the template manual and ask if uncertain.
- **Single-file rule:** the git status supplied for this session lists separate section files (`01_introduction.tex` to `11_conclusion.tex`) under the submission folder. I did not open them, but the template asks for one `.tex` and no `\input`. Flatten before submission if the current layout still uses `\input`. That folder's name (`ArbFreeIVS_JOCS`) also suggests it was prepared for a different journal, so re-check the class, bibliography and declarations.
- **Figures:** the guidelines' preferred vector format is EPS. PDF vector figures were not confirmed as acceptable, though LaTeX workflows commonly use them. Check the live page.
- **Survey and data statement:** the data statement is stated for original research. Include one for a review anyway, particularly if it contains a benchmark.

### Gaps
- Whether the live guidelines list named article types, word limits, or JEL requirements: extracts did not show these.
- ORCID requirements, blinding model, and page limits were not visible.
- Whether vector PDF is accepted, and the exact `.bst` for `sn-apa`.
- Current impact factor and acceptance rate from a primary source.

---

## Springer AI policy, screening, prior submissions and preprints

### Takeaway
LLMs cannot be authors, substantive use must be documented in the Methods section or an equivalent, and generative AI images are generally not allowed. The journal page exempts AI-assisted copy editing from declaration, but Springer Nature's group guidance page contradicts itself on this, so **disclosing is the safer choice**. Springer Nature uses Similarity Check and its own Geppetto screening. I found no evidence that the journal or the society uses Turnitin specifically.

### Cited Findings

**Journal-level wording** [SNIP, from the guidelines page]
- "Large Language Models (LLMs), such as ChatGPT, do not currently satisfy our authorship criteria." Authorship carries accountability, "which cannot be effectively applied to LLMs". — [Guidelines](https://link.springer.com/journal/10614/submission-guidelines)
- "Use of an LLM should be properly documented in the Methods section (and if a Methods section is not available, in a suitable alternative part) of the manuscript." — [same](https://link.springer.com/journal/10614/submission-guidelines)
- "The use of an LLM (or other AI-tool) for 'AI assisted copy editing' purposes does not need to be declared." This covers AI-assisted improvements to human-written text for readability, style and error correction, including wording and formatting, but not generative editorial work or autonomous content creation. — [same](https://link.springer.com/journal/10614/submission-guidelines)

**Publisher-level guidance** [FT, via fetch; page shows © 2026 and no last-updated date]
- **Conflict on location:** the "AI authorship Guidance" FAQ says declare generative AI use "in the Introduction or Acknowledgements"; another FAQ says "Methods section (or equivalent)". The page does not reconcile these. — [Springer Nature AI guidance](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities)
- **Conflict on copy editing:** one FAQ says it "does not need to be declared"; another says it "should be declared in line with our AI guidance". — [same](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities)
- "Using an LLM to polish or refine the language" appears as permitted assistive use. "Extensive copy editing or writing support" appears under caution-required use. — [same](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities)
- Disclosure should cover tool versions, usage dates, prompts and extent of contribution. — [same](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities)
- Generative AI images are generally not allowed. Covered types include video, animation, photography, and scientific and editorial illustrations. Tables, flow charts and simple graphs without images are excluded. Non-generative edits should be disclosed in the caption. — [same](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities)
- Reviewers may not upload manuscripts to unsecured or public AI systems or delegate review to an LLM. — [same](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities)
- [SNIP] Exceptions for AI-specific pieces are case by case and must be labelled as AI-generated within the image field. — [Springer editorial policy, AI](https://WWW.SPRINGER.COM/us/editorial-policies/artificial-intelligence--ai-/25428500)

**Screening**
- [SNIP] Springer Nature routinely runs manuscripts through Crossref Similarity Check, powered by iThenticate; this came from a Springer Nature imprint policy page. — [Palgrave journal policies](https://link.springer.com/brands/palgrave/journal-policies); [Springer journal policies](https://link.springer.com/brands/springer/journal-policies)
- [SNIP] Geppetto, built with Slimmer AI, flags AI-written content as a paper-mill signal. Higher scores trigger human checks. One source says it pre-screens most book and journal submissions since Nov 2023. SnappShot checks images, and a tortured-phrases tool also exists. — [Springer Nature blog](https://www.springernature.com/gp/researchers/the-source/blog/blogposts-research-integrity/protecting-research-integrity-new-ai-tools/27385130); [Chemistry World](https://www.chemistryworld.com/news/springer-nature-launches-new-ai-tool-to-spot-awkward-tortured-phrases/4021892.article)
- [FT, via fetch] The group guidance page does not describe AI-detection screening of authors' submissions. It mentions detectors only in the reviewer FAQ, warning that some retain uploaded content. — [AI guidance](https://group.springernature.com/gp/group/ai/ai-guidance-for-our-researchers-and-communities)
- [SNIP] **Turnitin:** I found no statement that Springer Nature's AI-text screening or the Society for Computational Economics uses Turnitin. The society's site returned nothing on AI policy. — [comp-econ.org](https://comp-econ.org)

**Prior submissions and preprints**
- [SNIP] A manuscript may not be under simultaneous consideration elsewhere; it must be original and not published elsewhere unless expanding earlier work; be transparent about reused material. Wording from the Palgrave imprint policy. — [Palgrave policies](https://link.springer.com/brands/palgrave/journal-policies)
- [SNIP] A preprint is not prior publication. Disclose its details, including DOI and licence, at submission or later. — [same](https://link.springer.com/brands/palgrave/journal-policies)
- [SNIP] One other Springer journal bars resubmission of manuscripts it rejected. The extract did not make clear which of the returned journals this was, and it is not confirmed for 10614 or as a Springer-wide rule. — [Journal 436 guidelines](https://link.springer.com/journal/436/submission-guidelines); [Journal 11145 guidelines](https://link.springer.com/journal/11145/submission-guidelines)
- [SNIP] Authors must acknowledge closely copied, summarised or paraphrased material, and verbatim text needs quotation marks. — [Guidelines](https://link.springer.com/journal/10614/submission-guidelines)
- [SNIP] Authors must not present others' data, text or theories as their own and must correct significant errors after publication. — [Ethical responsibilities](https://www.springer.com/us/editorial-policies/ethical-responsibilities-of-authors)

### Inferences
- **Practical disclosure:** if an LLM was used beyond light language polishing, for example for drafting, literature search, code or figures, document it. A survey has no conventional Methods section, but a review methodology section is the natural equivalent, with a matching sentence in Acknowledgements to satisfy the conflicting FAQ. Declaring light copy editing as well costs little and avoids reliance on either side of the conflict.
- **Suggested contents:** tool and version, dates, tasks, and a statement that authors verified all outputs and take responsibility. Every LLM-assisted reference should be verified against a registry, which is especially relevant because several of my remembered DOIs were wrong on first check in this very exercise.
- **AI-detector scores are not a compliance standard** in the policy text I could read. The relevant duty is disclosure, accountability and accuracy. Do not design the writing around a detector score, and do not use paraphrasing tools to lower one; the tortured-phrases tool and similarity checks target exactly that behaviour.
- **Similarity Check risk:** a review with reused preprint or thesis text should disclose the overlap. Parallel submission to the journal implied by the `JOCS` folder name and to Computational Economics would breach the simultaneous-consideration rule. Withdraw or complete the earlier process first.
- **Figures:** diagrams in flow-chart or simple-graph form fall outside the generative image ban per the guidance, but AI-generated illustrations do not. Any reproduced figure from other papers needs permission unless its licence covers it. VolGAN is CC BY 4.0 per PMC, which permits reuse with citation.

### Gaps
- The live Springer policy page and the journal's complete AI section could not be read directly. I relied on extracts and the group guidance page.
- No rule was found on disclosing rejection by other journals to Computational Economics. I found no requirement, but cannot rule one out.
- No preprint policy wording was found specifically for journal 10614; the Palgrave page is a sibling imprint, and Springer Nature's preprint page URL I tried returned 404.
- Whether this journal runs Geppetto is unconfirmed beyond the general publisher statement.

### BibTeX

DOIs below were checked against Crossref. Items without a DOI were checked on arXiv or the named site where indicated. Comments mark uncertainty. Keys use the year in the verified metadata.

```bibtex
% ---- Generative-model evaluation ----
@misc{theis2015note, title={A note on the evaluation of generative models}, author={Theis, Lucas and van den Oord, A{\"a}ron and Bethge, Matthias}, year={2015}, eprint={1511.01844}, archivePrefix={arXiv}, note={Your brief gives 2016 (ICLR); venue not re-verified}}
@article{gneiting2007strictly, title={Strictly Proper Scoring Rules, Prediction, and Estimation}, author={Gneiting, Tilmann and Raftery, Adrian E.}, journal={Journal of the American Statistical Association}, volume={102}, number={477}, pages={359--378}, year={2007}, doi={10.1198/016214506000001437}}
@article{gneiting2011making, title={Making and Evaluating Point Forecasts}, author={Gneiting, Tilmann}, journal={Journal of the American Statistical Association}, volume={106}, number={494}, pages={746--762}, year={2011}, doi={10.1198/jasa.2011.r10138}}
@article{gretton2012kernel, title={A Kernel Two-Sample Test}, author={Gretton, Arthur and others}, journal={Journal of Machine Learning Research}, volume={13}, year={2012}, url={https://jmlr.org/papers/v13/gretton12a.html}, note={No DOI; pages and full author list to complete}}
@article{szekely2013energy, title={Energy statistics: A class of statistics based on distances}, author={Sz{\'e}kely, G{\'a}bor J. and Rizzo, Maria L.}, journal={Journal of Statistical Planning and Inference}, volume={143}, number={8}, pages={1249--1272}, year={2013}, doi={10.1016/j.jspi.2013.03.018}}
@article{bonneel2014sliced, title={Sliced and Radon Wasserstein Barycenters of Measures}, author={Bonneel, Nicolas and others}, journal={Journal of Mathematical Imaging and Vision}, volume={51}, number={1}, pages={22--45}, year={2014}, doi={10.1007/s10851-014-0506-3}, note={Crossref issued year 2014; complete author list}}
@misc{lopezpaz2016revisiting, title={Revisiting Classifier Two-Sample Tests}, author={Lopez-Paz, David and Oquab, Maxime}, year={2016}, eprint={1610.06545}, archivePrefix={arXiv}}
@misc{sajjadi2018assessing, title={Assessing Generative Models via Precision and Recall}, author={Sajjadi, Mehdi S. M. and Bachem, Olivier and Lucic, Mario and Bousquet, Olivier and Gelly, Sylvain}, year={2018}, eprint={1806.00035}, archivePrefix={arXiv}}
@misc{kynkaanniemi2019improved, title={Improved Precision and Recall Metric for Assessing Generative Models}, author={Kynk{\"a}{\"a}nniemi, Tuomas and Karras, Tero and Laine, Samuli and Lehtinen, Jaakko and Aila, Timo}, year={2019}, eprint={1904.06991}, archivePrefix={arXiv}}
@misc{naeem2020reliable, title={Reliable Fidelity and Diversity Metrics for Generative Models}, author={Naeem, Muhammad Ferjad and Oh, Seong Joon and Uh, Youngjung and Choi, Yunjey and Yoo, Jaejun}, year={2020}, eprint={2002.09797}, archivePrefix={arXiv}}
@misc{alaa2021faithful, title={How Faithful is your Synthetic Data? Sample-level Metrics for Evaluating and Auditing Generative Models}, author={Alaa, Ahmed M. and van Breugel, Boris and Saveliev, Evgeny and van der Schaar, Mihaela}, year={2021}, eprint={2102.08921}, archivePrefix={arXiv}}
@inproceedings{ni2021sig, title={Sig-{W}asserstein {GAN}s for time series generation}, author={Ni, Hao and others}, booktitle={Proceedings of the Second ACM International Conference on AI in Finance}, pages={1--8}, year={2021}, doi={10.1145/3490354.3494393}}
@misc{buhler2020data, title={A Data-driven Market Simulator for Small Data Environments}, author={B{\"u}hler, Hans and Horvath, Blanka and Lyons, Terry and Perez Arribas, Imanol and Wood, Ben}, year={2020}, eprint={2006.14498}, archivePrefix={arXiv}}
@misc{issa2023nonadversarial, title={Non-adversarial training of Neural SDEs with signature kernel scores}, author={Issa, Zacharia and Horvath, Blanka and Lemercier, Maud and Salvi, Cristopher}, year={2023}, eprint={2305.16274}, archivePrefix={arXiv}}
@article{cont2026tail, title={Tail-{GAN}: Learning to Simulate Tail Risk Scenarios}, author={Cont, Rama and Cucuringu, Mihai and Xu, Renyuan and Zhang, Chao}, journal={Management Science}, volume={72}, number={4}, pages={2917--2936}, year={2026}, doi={10.1287/mnsc.2023.00936}}
@article{shekhar2024nonparametric, title={Nonparametric Two-Sample Testing by Betting}, author={Shekhar, Shubhanshu and Ramdas, Aaditya}, journal={IEEE Transactions on Information Theory}, volume={70}, number={2}, pages={1178--1203}, year={2024}, doi={10.1109/TIT.2023.3305867}}
@article{lheritier2018sequential, title={A Sequential Non-Parametric Multivariate Two-Sample Test}, author={Lh{\'e}ritier, Alix and Cazals, Fr{\'e}d{\'e}ric}, journal={IEEE Transactions on Information Theory}, volume={64}, number={5}, pages={3361--3370}, year={2018}, doi={10.1109/TIT.2018.2800658}}
@article{ramdas2023game, title={Game-Theoretic Statistics and Safe Anytime-Valid Inference}, author={Ramdas, Aaditya and others}, journal={Statistical Science}, volume={38}, number={4}, pages={576--601}, year={2023}, doi={10.1214/23-STS894}}
@misc{casgrain2022anytime, title={Anytime-valid sequential testing for elicitable functionals via supermartingales}, author={Casgrain, Philippe and Larsson, Martin and Ziegel, Johanna}, year={2022}, eprint={2204.05680}, archivePrefix={arXiv}}

% ---- Risk backtests and regulation ----
@article{kupiec1995techniques, title={Techniques for Verifying the Accuracy of Risk Measurement Models}, author={Kupiec, Paul H.}, journal={The Journal of Derivatives}, volume={3}, number={2}, pages={73--84}, year={1995}, doi={10.3905/jod.1995.407942}}
@article{christoffersen1998evaluating, title={Evaluating Interval Forecasts}, author={Christoffersen, Peter F.}, journal={International Economic Review}, volume={39}, number={4}, pages={841--862}, year={1998}, doi={10.2307/2527341}, note={Crossref gives start page only; end page from memory}}
@article{acerbi2014backtesting, title={Back-testing expected shortfall}, author={Acerbi, Carlo and Sz{\'e}kely, Bal{\'a}zs}, journal={Risk}, year={2014}, url={https://www.risk.net/risk-magazine/technical-paper/2381658/back-testing-expected-shortfall}, note={No DOI; issue and pages not verified}}
@article{fissler2016higher, title={Higher order elicitability and Osband's principle}, author={Fissler, Tobias and Ziegel, Johanna F.}, journal={The Annals of Statistics}, volume={44}, number={4}, pages={1680--1707}, year={2016}, doi={10.1214/16-AOS1439}}
@misc{fissler2015expected, title={Expected Shortfall is jointly elicitable with Value at Risk: Implications for backtesting}, author={Fissler, Tobias and Ziegel, Johanna F. and Gneiting, Tilmann}, year={2015}, eprint={1507.00244}, archivePrefix={arXiv}, note={Authors and title confirmed via arXiv API}}
@article{bams2009loss, title={Loss Functions in Option Valuation: A Framework for Selection}, author={Bams, Dennis and Lehnert, Thorsten and Wolff, Christian C. P.}, journal={Management Science}, volume={55}, number={5}, pages={853--862}, year={2009}, doi={10.1287/mnsc.1080.0976}, note={Given names from memory; verify}}
@article{dimitriadis2019joint, title={A joint quantile and expected shortfall regression framework}, author={Dimitriadis, Timo and Bayer, Sebastian}, journal={Electronic Journal of Statistics}, volume={13}, number={1}, pages={1823--1871}, year={2019}, doi={10.1214/19-EJS1560}}
@article{bayer2020regression, title={Regression-Based Expected Shortfall Backtesting}, author={Bayer, Sebastian and Dimitriadis, Timo}, journal={Journal of Financial Econometrics}, volume={20}, number={3}, pages={437--471}, year={2020}, doi={10.1093/jjfinec/nbaa013}, note={Crossref issued 2020; volume 20 is the 2022 volume}}
@article{nolde2017elicitability, title={Elicitability and backtesting: Perspectives for banking regulation}, author={Nolde, Natalia and Ziegel, Johanna F.}, journal={The Annals of Applied Statistics}, volume={11}, number={4}, pages={1833--1874}, year={2017}, doi={10.1214/17-AOAS1041}}
@article{du2017backtesting, title={Backtesting Expected Shortfall: Accounting for Tail Risk}, author={Du, Zaichao and Escanciano, Juan Carlos}, journal={Management Science}, volume={63}, number={4}, pages={940--958}, year={2017}, doi={10.1287/mnsc.2015.2342}}
@article{wang2026ebacktesting, title={E-backtesting}, author={Wang, Qiuqi and Wang, Ruodu and Ziegel, Johanna}, journal={Management Science}, volume={72}, number={6}, pages={4952--4973}, year={2026}, doi={10.1287/mnsc.2023.01659}}
@techreport{bcbs2019minimum, title={Minimum capital requirements for market risk}, author={{Basel Committee on Banking Supervision}}, institution={Bank for International Settlements}, number={d457}, year={2019}, month={January}, note={Corrected version 25 February 2019}, url={https://www.bis.org/bcbs/publ/d457.htm}}
@misc{bcbs2023mar33, title={{MAR33}: Internal models approach: capital requirements calculation}, author={{Basel Committee on Banking Supervision}}, howpublished={Basel Framework}, year={2023}, note={Version effective 1 January 2023; last update 5 June 2020}, url={https://www.bis.org/basel_framework/chapter/MAR/33.htm}}
@article{cohen2023estimating, title={Estimating risks of European option books using neural stochastic differential equation market models}, author={Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng}, journal={Journal of Computational Finance}, volume={26}, number={3}, pages={33--72}, year={2023}, doi={10.21314/JCF.2022.028}, note={Volume and pages from a search extract; Crossref lacks them}}
@article{cohen2023arbitrage, title={Arbitrage-Free Neural-{SDE} Market Models}, author={Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng}, journal={Applied Mathematical Finance}, volume={30}, number={1}, pages={1--46}, year={2023}, doi={10.1080/1350486X.2023.2257217}}
@article{cohen2020detecting, title={Detecting and Repairing Arbitrage in Traded Option Prices}, author={Cohen, Samuel N. and Reisinger, Christoph and Wang, Sheng}, journal={Applied Mathematical Finance}, volume={27}, number={5}, pages={345--373}, year={2020}, doi={10.1080/1350486X.2020.1846573}}

% ---- Deep hedging and downstream evidence ----
@article{buehler2019deep, title={Deep hedging}, author={Buehler, Hans and Gonon, Lukas and Teichmann, Josef and Wood, Ben}, journal={Quantitative Finance}, volume={19}, number={8}, pages={1271--1291}, year={2019}, doi={10.1080/14697688.2019.1571683}}
@misc{wiese2019deep, title={Deep Hedging: Learning to Simulate Equity Option Markets}, author={Wiese, Magnus and Bai, Lianjun and Wood, Ben and Buehler, Hans}, year={2019}, eprint={1911.01700}, archivePrefix={arXiv}}
@article{wiese2020quant, title={Quant {GAN}s: deep generation of financial time series}, author={Wiese, Magnus and others}, journal={Quantitative Finance}, volume={20}, number={9}, pages={1419--1440}, year={2020}, doi={10.1080/14697688.2020.1730426}}
@misc{wiese2021multi, title={Multi-Asset Spot and Option Market Simulation}, author={Wiese, Magnus and Wood, Ben and Pachoud, Alexandre and Korn, Ralf and Buehler, Hans and Murray, Phillip}, year={2021}, eprint={2112.06823}, archivePrefix={arXiv}}
@article{horvath2021deep, title={Deep Hedging under Rough Volatility}, author={Horvath, Blanka and others}, journal={Risks}, volume={9}, number={7}, pages={138}, year={2021}, doi={10.3390/risks9070138}}
@misc{buehler2021deep, title={Deep Hedging: Learning Risk-Neutral Implied Volatility Dynamics}, author={Buehler, Hans and Murray, Phillip and Pakkanen, Mikko S. and Wood, Ben}, year={2021}, eprint={2103.11948}, archivePrefix={arXiv}}
@misc{buehler2021remove, title={Deep Hedging: Learning to Remove the Drift under Trading Frictions with Minimal Equivalent Near-Martingale Measures}, author={Buehler, Hans and Murray, Phillip and Pakkanen, Mikko S. and Wood, Ben}, year={2021}, eprint={2111.07844}, archivePrefix={arXiv}}
@misc{francois2025deep, title={Deep Hedging with Options Using the Implied Volatility Surface}, author={Fran{\c{c}}ois, Pascal and Gauthier, Genevi{\`e}ve and Godin, Fr{\'e}d{\'e}ric and P{\'e}rez-Mendoza, Carlos O.}, year={2025}, eprint={2504.06208}, archivePrefix={arXiv}, doi={10.2139/ssrn.5209935}}
@article{vuletic2024volgan, title={{VolGAN}: A Generative Model for Arbitrage-Free Implied Volatility Surfaces}, author={Vuleti{\'c}, Milena and Cont, Rama}, journal={Applied Mathematical Finance}, volume={31}, number={4}, pages={203--238}, year={2024}, doi={10.1080/1350486X.2025.2471317}, note={Crossref and IDEAS give 2024; PMC cites 2025; check the publisher page}}
@article{cont2025data, title={Data-driven hedging with generative models}, author={Cont, Rama and Vuleti{\'c}, Milena}, journal={Annals of Operations Research}, year={2025}, doi={10.1007/s10479-025-06867-3}}
@article{cont2023simulation, title={Simulation of Arbitrage-Free Implied Volatility Surfaces}, author={Cont, Rama and Vuleti{\'c}, Milena}, journal={Applied Mathematical Finance}, volume={30}, number={2}, pages={94--121}, year={2023}, doi={10.1080/1350486X.2023.2277960}}
@article{chataigner2020deep, title={Deep Local Volatility}, author={Chataigner, Marc and Cr{\'e}pey, St{\'e}phane and Dixon, Matthew}, journal={Risks}, volume={8}, number={3}, pages={82}, year={2020}, doi={10.3390/risks8030082}}
@misc{han2026diffusion, title={Diffusion models for dynamic volatility surface generation and data-driven hedging}, author={Han, Yinbin and Zhang, Jack Yuxiang and Torres, Manuel and Acero, Fernando and Xu, Renyuan}, year={2026}, eprint={2609.13402}, archivePrefix={arXiv}}
@misc{luo2026arbitrage, title={Arbitrage-Free Implied Volatility Surface Reconstruction via Additive Martingales}, author={Luo, Haochen and Lin, Sifan and Luo, Xiaolong and Minh, An Binh and Zhang, Yuan}, year={2026}, eprint={2610.25671}, archivePrefix={arXiv}}
@mastersthesis{laza2024correcting, title={Correcting Static Arbitrage in Machine Learning-Derived Implied Volatility Surfaces}, author={L{\'a}za, Jakub}, school={Erasmus University Rotterdam}, year={2024}, url={https://thesis.eur.nl/pub/72884/JakubLaza_MScThesis_final3.pdf}}
@misc{brooks2026latent, title={Latent Flow Matching for Arbitrage-Aware Implied Volatility Surface Generation}, author={Brooks, Oscar and Bajalica, Dusica and Liu, Yating and Ben Tahar, Imen}, year={2026}, eprint={2608.00616}, archivePrefix={arXiv}, note={PDF metadata lists ICAIF 2026}}
@misc{jin2025forecasting, title={Forecasting implied volatility surface with generative diffusion models}, author={Jin, Chen and Agarwal, Ankush}, year={2025}, eprint={2511.07571}, archivePrefix={arXiv}}
@misc{wang2026latent, title={Latent-Space No-Arbitrage Geometry of Generative Models for Implied Volatility Surfaces}, author={Wang, Jing and Liu, Shuaiqiang and Vuik, Cornelis}, year={2026}, eprint={2609.00332}, archivePrefix={arXiv}}
@misc{hao2026decoupled, title={Decoupled Probabilistic Forecasting and Arbitrage-Aware Refinement of Implied Volatility Surfaces}, author={Hao, Lifeng and Ji, Shaolin}, year={2026}, eprint={2607.29220}, archivePrefix={arXiv}}
@misc{buchegger2026arbitrage, title={Arbitrage-Aware Probabilistic Multi-Step Forecasting of Implied Volatility Surfaces: Joint Generation of Surface-Return Trajectories Using Latent Diffusion}, author={Buchegger, Dominik Manuel and Gonon, Lukas}, year={2026}, eprint={2608.22478}, archivePrefix={arXiv}}
@misc{wiedemann2026neural, title={Neural Slack Variables for Shape Constraints}, author={Wiedemann, Ruben and Jacquier, Antoine and Gonon, Lukas}, year={2026}, eprint={2606.13803}, archivePrefix={arXiv}}
@misc{choudhary2023funvol, title={{FuNVol}: A Multi-Asset Implied Volatility Market Simulator using Functional Principal Components and Neural {SDE}s}, author={Choudhary, Vedant and Jaimungal, Sebastian and Bergeron, Maxime}, year={2023}, eprint={2303.00859}, archivePrefix={arXiv}}
@article{ning2023arbitrage, title={Arbitrage-Free Implied Volatility Surface Generation with Variational Autoencoders}, author={Ning, Brian and Jaimungal, Sebastian and Zhang, Xiaorong and Bergeron, Maxime}, journal={SIAM Journal on Financial Mathematics}, volume={14}, number={4}, pages={1004--1027}, year={2023}, doi={10.1137/21M1443546}}
@article{bergeron2022variational, title={Variational Autoencoders: A Hands-Off Approach to Volatility}, author={Bergeron, Maxime and Fung, Nicholas and Hull, John and Poulos, Zissis and Veneris, Andreas}, journal={The Journal of Financial Data Science}, volume={4}, number={2}, pages={125--138}, year={2022}, doi={10.3905/jfds.2022.1.093}, note={Given names from memory; verify}}
@misc{buehler2026sanos, title={{SANOS}: Smooth strictly Arbitrage-free Non-parametric Option Surfaces}, author={Buehler, Hans and Horvath, Blanka and Kratsios, Anastasis and Limmer, Yannick and Saqur, Raeid}, year={2026}, eprint={2601.11209}, archivePrefix={arXiv}}

% ---- Surface construction, option losses and forecast comparison ----
@article{gatheral2013arbitrage, title={Arbitrage-free {SVI} volatility surfaces}, author={Gatheral, Jim and Jacquier, Antoine}, journal={Quantitative Finance}, volume={14}, number={1}, pages={59--71}, year={2013}, doi={10.1080/14697688.2013.819986}}
@article{fengler2009arbitrage, title={Arbitrage-free smoothing of the implied volatility surface}, author={Fengler, Matthias R.}, journal={Quantitative Finance}, volume={9}, number={4}, pages={417--428}, year={2009}, doi={10.1080/14697680802595585}}
@article{aitsahalia2003nonparametric, title={Nonparametric option pricing under shape restrictions}, author={A{\"i}t-Sahalia, Yacine and Duarte, Jefferson}, journal={Journal of Econometrics}, volume={116}, number={1-2}, pages={9--47}, year={2003}, doi={10.1016/S0304-4076(03)00102-7}}
@article{ulrich2020option, title={Option-implied information: What's the vol surface got to do with it?}, author={Ulrich, Maxim and Walther, Simon}, journal={Review of Derivatives Research}, volume={23}, number={3}, pages={323--355}, year={2020}, doi={10.1007/s11147-020-09166-0}, note={Second author's given name from memory; verify}}
@article{christoffersen2004importance, title={The importance of the loss function in option valuation}, author={Christoffersen, Peter and Jacobs, Kris}, journal={Journal of Financial Economics}, volume={72}, number={2}, pages={291--318}, year={2004}, doi={10.1016/j.jfineco.2003.02.001}}
@article{christoffersen2009shape, title={The Shape and Term Structure of the Index Option Smirk: Why Multifactor Stochastic Volatility Models Work So Well}, author={Christoffersen, Peter and Heston, Steven and Jacobs, Kris}, journal={Management Science}, volume={55}, number={12}, pages={1914--1932}, year={2009}, doi={10.1287/mnsc.1090.1065}}
@article{christoffersen2013capturing, title={Capturing Option Anomalies with a Variance-Dependent Pricing Kernel}, author={Christoffersen, Peter and Heston, Steven L. and Jacobs, Kris}, journal={Review of Financial Studies}, volume={26}, number={8}, pages={1963--2006}, year={2013}, doi={10.1093/rfs/hht033}}
@article{hentschel2003errors, title={Errors in Implied Volatility Estimation}, author={Hentschel, Ludger}, journal={The Journal of Financial and Quantitative Analysis}, volume={38}, number={4}, pages={779}, year={2003}, doi={10.2307/4126743}, note={Crossref gives start page only}}
@article{andersen2015parametric, title={Parametric Inference and Dynamic State Recovery From Option Panels}, author={Andersen, Torben G. and Fusari, Nicola and Todorov, Viktor}, journal={Econometrica}, volume={83}, number={3}, pages={1081--1145}, year={2015}, doi={10.3982/ECTA10719}}
@article{diebold1995comparing, title={Comparing Predictive Accuracy}, author={Diebold, Francis X. and Mariano, Roberto S.}, journal={Journal of Business \& Economic Statistics}, volume={13}, number={3}, pages={253--263}, year={1995}, doi={10.1080/07350015.1995.10524599}}
@article{giacomini2006tests, title={Tests of Conditional Predictive Ability}, author={Giacomini, Raffaella and White, Halbert}, journal={Econometrica}, volume={74}, number={6}, pages={1545--1578}, year={2006}, doi={10.1111/j.1468-0262.2006.00718.x}}
@article{hansen2011model, title={The Model Confidence Set}, author={Hansen, Peter R. and Lunde, Asger and Nason, James M.}, journal={Econometrica}, volume={79}, number={2}, pages={453--497}, year={2011}, doi={10.3982/ECTA5771}}

% ---- Surveys and adjacent reviews ----
@article{ruf2020neural, title={Neural networks for option pricing and hedging: a literature review}, author={Ruf, Johannes and Wang, Weiguan}, journal={The Journal of Computational Finance}, year={2020}, doi={10.21314/JCF.2020.390}, note={Volume 24(1) per Risk.net listing; pages to complete}}
@article{hutchinson1994nonparametric, title={A Nonparametric Approach to Pricing and Hedging Derivative Securities Via Learning Networks}, author={Hutchinson, James M. and Lo, Andrew W. and Poggio, Tomaso}, journal={The Journal of Finance}, volume={49}, number={3}, pages={851--889}, year={1994}, doi={10.1111/j.1540-6261.1994.tb00081.x}, note={Primary research, not a survey}}
@article{horvath2020deep, title={Deep learning volatility: a deep neural network perspective on pricing and calibration in (rough) volatility models}, author={Horvath, Blanka and Muguruza, Aitor and Tomas, Mehdi}, journal={Quantitative Finance}, volume={21}, number={1}, pages={11--27}, year={2020}, doi={10.1080/14697688.2020.1817974}, note={Primary research; subtitle from memory; verify}}
@inproceedings{assefa2020generating, title={Generating synthetic data in finance}, author={Assefa, Samuel A. and others}, booktitle={Proceedings of the First ACM International Conference on AI in Finance}, pages={1--8}, year={2020}, doi={10.1145/3383455.3422554}}
@misc{potluru2023synthetic, title={Synthetic Data Applications in Finance}, author={Potluru, Vamsi K. and others}, year={2023}, eprint={2401.00081}, archivePrefix={arXiv}}
@misc{eckerli2021generative, title={Generative Adversarial Networks in finance: an overview}, author={Eckerli, Florian and Osterrieder, Joerg}, year={2021}, eprint={2106.06364}, archivePrefix={arXiv}, doi={10.2139/ssrn.3864965}}
@misc{meldrum2025new, title={New Money: A Systematic Review of Synthetic Data Generation for Finance}, author={Meldrum, James and Suleiman, Basem and Rabhi, Fethi and Alibasa, Muhammad Johan}, year={2025}, eprint={2510.26076}, archivePrefix={arXiv}}
@misc{ericson2024deep, title={Deep Generative Modeling for Financial Time Series with Application in {VaR}: A Comparative Review}, author={Ericson, Lars and Zhu, Xuejun and Han, Xusi and Fu, Rao}, year={2024}, eprint={2401.10370}, archivePrefix={arXiv}}
@article{arratia2025examining, title={Examining Challenges in Implied Volatility Forecasting: A Critical Review of Data Leakage and Feature Engineering combined with High-Complexity Models}, author={Arratia, Argimiro and El Daou, Mahmoud and Kagerhuber, Jan and Smolyarova, Yulia}, journal={Computational Economics}, volume={68}, number={4}, pages={3323--3345}, year={2025}, doi={10.1007/s10614-025-11172-z}}
@article{praveen2025financial, title={Financial Time Series Forecasting: A Comprehensive Review of Signal Processing and Optimization-Driven Intelligent Models}, author={Praveen and others}, journal={Computational Economics}, volume={67}, number={2}, pages={963--989}, year={2025}, doi={10.1007/s10614-025-10899-z}, note={Complete author names from the publisher}}
@article{feng2026rise, title={The Rise of Generative AI in Finance: A Survey of Techniques and Studies}, author={Feng and others}, journal={Memetic Computing}, volume={18}, number={2}, pages={30}, year={2026}, doi={10.1007/s12293-026-00513-6}, note={Complete author names from the publisher}}
@article{feng2026new, title={The new era in financial evolution: a review of applications of generative AI in finance}, author={Feng and others}, journal={Memetic Computing}, volume={18}, number={2}, pages={28}, year={2026}, doi={10.1007/s12293-026-00512-7}, note={Complete author names from the publisher}}
@article{gunnarsson2024prediction, title={Prediction of realized volatility and implied volatility indices using AI and machine learning: A review}, author={Gunnarsson and others}, journal={International Review of Financial Analysis}, volume={93}, pages={103221}, year={2024}, doi={10.1016/j.irfa.2024.103221}, note={Complete author names from the publisher}}
@article{ge2022neural, title={Neural Network--Based Financial Volatility Forecasting: A Systematic Review}, author={Ge and others}, journal={ACM Computing Surveys}, volume={55}, number={1}, pages={1--30}, year={2022}, doi={10.1145/3483596}, note={Complete author names from the publisher}}

% ---- Indian market and target-journal examples ----
@article{shaikh2014stylized, title={Stylized patterns of implied volatility in India: a case study of NSE Nifty options}, author={Shaikh, Imlak and Padhi, Puja}, journal={Journal of Indian Business Research}, volume={6}, number={3}, pages={231--254}, year={2014}, doi={10.1108/JIBR-12-2013-0103}, note={Given names from memory; verify}}
@article{padhi2014relationship, title={On the relationship of implied, realized and historical volatility: evidence from NSE equity index options}, author={Padhi, Puja and Shaikh, Imlak}, journal={Journal of Business Economics and Management}, volume={15}, number={5}, pages={915--934}, year={2014}, doi={10.3846/16111699.2013.793605}, note={Given names from memory; verify}}
@article{sharma2025leveraging, title={Leveraging Wavelet Transform \& Deep Learning for Option Price Prediction: Insights from the Indian Derivative Market}, author={Sharma and Verma}, journal={Computational Economics}, volume={68}, number={2}, pages={1801--1814}, year={2025}, doi={10.1007/s10614-025-11117-6}, note={Complete author names from the publisher}}
@article{sharma2024enhancing, title={Enhancing Option Pricing Accuracy in the Indian Market: A CNN-BiLSTM Approach}, author={Sharma and Verma and Singh}, journal={Computational Economics}, volume={65}, number={6}, pages={3751--3778}, year={2024}, doi={10.1007/s10614-024-10689-z}, note={Complete author names from the publisher}}
@article{cho2025generative, title={A Generative Neural Network-Based Approach for Efficient Estimation of Option Prices and Greeks}, author={Cho and Lee and Kim}, journal={Computational Economics}, volume={68}, number={4}, pages={3287--3321}, year={2025}, doi={10.1007/s10614-025-11171-0}, note={Complete author names from the publisher}}
```
