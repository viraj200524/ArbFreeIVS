# ArbFreeIV-VAE — Full Reference List

Compiled from the project document plus a verification pass against current arXiv/journal listings (August 2026). Organized by role in the project. Use this as the working bibliography — cite Group A for the core method, Group B/C as benchmarks and related work, Group D as required background, Group E as optional extra reading if you pursue a Tier‑2/3 novel-idea direction.

---

## A. Core paper (this project replicates/extends this)

1. **Ning, B. (Xin), Jaimungal, S., Zhang, X., Bergeron, M.** (2023). *Arbitrage-Free Implied Volatility Surface Generation with Variational Autoencoders.* SIAM Journal on Financial Mathematics, 14(4), 1004–1027. Originally arXiv, Aug 2021.
   arXiv: https://arxiv.org/abs/2108.04941 · DOI: https://doi.org/10.1137/21M1443546 · Code: https://github.com/BrianNingUT/ArbFreeIV-VAE

---

## B. Direct lineage / closest prior work

2. **Bergeron, M., Fung, N., Poulos, J., Hull, J., Veneris, A.** (2022). *Variational Autoencoders: A Hands-Off Approach to Volatility.* Journal of Financial Data Science, 4(2), 125–138.
3. **Ackerer, D., Tagasovska, N., Vatter, T.** (2020). *Deep Smoothing of the Implied Volatility Surface.* NeurIPS 2020. (Canonical soft-penalty baseline — nn surface fit with arbitrage penalty, not a hard guarantee.)
4. **Zhang, W., Li, L., Zhang, G.** (2022). *A Two-Step Framework for Arbitrage-Free Prediction of the Implied Volatility Surface.* arXiv:2106.07177. (Feature-extraction step — PCA / VAE / surface sampling — then a constrained DNN reconstructs the surface without static arbitrage; direct methodological cousin worth citing alongside the core paper.)

---

## C. Grid-based generative competitors (your benchmark set)

5. **Vuletić, M., Cont, R.** (2025). *VolGAN: A Generative Model for Arbitrage-Free Implied Volatility Surfaces.* Applied Mathematical Finance, 31(4). DOI: https://doi.org/10.1080/1350486X.2025.2471317 · Open access: https://pmc.ncbi.nlm.nih.gov/articles/PMC13060012/
6. **Jin, C., Agarwal, A.** (2025/2026). *Forecasting Implied Volatility Surfaces with Generative Diffusion Models.* arXiv:2511.07571. Code: https://github.com/Austinjinc/diffusion-paper-code
7. **Wang, [first initial], Liu, [first initial], Vuik, [first initial].** (2025). *Controllable Generation of Implied Volatility Surfaces with VAEs.* arXiv:2509.01743.
8. *Latent Flow Matching for Arbitrage-Aware IVS Generation.* (2026). arXiv:2608.00616. (Most recent entry — VAE + differentiable arbitrage penalties, then flow matching in latent space; 90.8% static-arbitrage pass rate.)
9. *Decoupled Probabilistic Forecasting and Arbitrage-Aware Refinement of IVS.* (2026). arXiv:2607.29220 (CSI 300 options, including minute-level data).
10. *Beyond the Smile: A Hybrid Convolutional VAE for Crypto Volatility Surfaces.* (2026). arXiv:2606.16961 (BTC/ETH surface completion, shared manifold across assets).
11. **Ferreira Filipe, et al. / GAN-based approach** — *Computing Volatility Surfaces using GANs with Minimal Arbitrage Violations.* arXiv:2304.13128. (Useful extra GAN baseline if you want a fourth grid-based comparator.)

---

## D. Neural-SDE / "hard constraint" camp (structural competitors)

12. **Cohen, S., Reisinger, C., Wang, S.** (2023). *Arbitrage-Free Neural-SDE Market Models.* Applied Mathematical Finance / arXiv:2105.11053. DOI: https://doi.org/10.1080/1350486X.2023.2257217
13. **Cohen, S., Reisinger, C., Wang, S.** (2022). *Estimating Risks of Option Books Using Neural-SDE Market Models.* arXiv:2202.07148. (Template for downstream VaR/ES evaluation — copy this for Phase 2.)
14. **Cuchiero, C., Khosrawi, W., Teichmann, J.** (2020). *A Generative Adversarial Network Approach to Calibration of Local Stochastic Volatility Models.* Risks / arXiv.
15. **Jaimungal, S., et al.** (2023/2024). *FuNVol: A Multi-Asset Implied Volatility Market Simulator using Functional Principal Components and Neural SDEs.* Quantitative Finance, 24(8). arXiv:2303.00859. (Same senior author as the core paper — natural companion citation, and the reference point for Idea 5, multi-asset extension.)
16. *A Risk-Neutral Neural Operator for Arbitrage-Free SPX–VIX Term Structures.* (2025). arXiv:2511.06451. (Recent — neural-operator approach to joint SPX/VIX no-arbitrage term structures; good related-work citation for the "hard guarantee" framing.)
17. **Kratsios, A., Hyndman, C.** (2020). *Deep Arbitrage-Free Learning in a Generalized HJM Framework via Arbitrage Regularization.* Risks, 8, 40.

---

## E. Classical / theoretical foundations (must-cite background)

18. **Gatheral, J., Jacquier, A.** (2014). *Arbitrage-Free SVI Volatility Surfaces.* Quantitative Finance, 14(1), 59–71. DOI: https://doi.org/10.1080/14697688.2013.819986
19. **Guo, G., Jacquier, A., Martini, C., Neufcourt, L.** (2016). *Generalized Arbitrage-Free SVI Volatility Surfaces.* SIAM Journal on Financial Mathematics, 7(1), 619–641.
20. **Roper, M.** (2010). *Arbitrage-Free Implied Volatility Surfaces.* Preprint, University of Sydney. (Necessary-and-sufficient static no-arbitrage conditions — the theoretical backbone of your Phase 0/Phase 2 test battery.)
21. **Fengler, M. R.** (2009). *Arbitrage-Free Smoothing of the Implied Volatility Surface.* Quantitative Finance, 9(4), 417–428.
22. **Carr, P., Madan, D.** (2005). *A Note on Sufficient Conditions for No Arbitrage.* Finance Research Letters, 2(3), 125–130.
23. **Davis, M., Hobson, D.** (2007). *The Range of Traded Option Prices.* Mathematical Finance, 17(1), 1–14.
24. **Breeden, D. T., Litzenberger, R. H.** (1978). *Prices of State-Contingent Claims Implicit in Option Prices.* Journal of Business, 51(4), 621–651.
25. **Cont, R., da Fonseca, J.** (2002). *Dynamics of Implied Volatility Surfaces.* Quantitative Finance, 2(1), 45–60. (Defines the stylized facts — PCA factor structure, leverage effect — your generator should be scored against.)
26. **Heston, S. L.** (1993). *A Closed-Form Solution for Options with Stochastic Volatility with Applications to Bond and Currency Options.* Review of Financial Studies, 6(2), 327–343.
27. **Dupire, B.** (1994). *Pricing with a Smile.* Risk, 7(1), 18–20.
28. **Fang, F., Oosterlee, C. W.** (2008). *A Novel Pricing Method for European Options Based on Fourier-Cosine Series Expansions (the COS method).* SIAM Journal on Scientific Computing, 31(2), 826–848. (Your pricer's workhorse — read this closely in Week 1–2.)
29. **Mijatović, A., Pistorius, M.** (2013). *Continuously Monitored Barrier Options under Markov Processes.* Mathematical Finance, 23(1), 1–38. (CTMC approximation methodology used for regime-switching calibration.)

---

## F. Related empirical / downstream value

30. **Kelly, B., Malamud, S., Zhou, K.** *Deep Learning from Implied Volatility Surfaces.* SSRN 4531181. https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4531181 (Shows IV surfaces carry return-predictive information beyond known factors — relevant if you pursue Idea 9, the latent-as-regime-indicator direction.)
31. IVS survey/overview (living reference): https://www.emergentmind.com/topics/implied-volatility-surface-ivs

---

## G. Optional — only if you pursue a specific Tier‑2/3 novel-idea track

- **Rough volatility (for Idea 4):** Bayer, Friz, Gatheral (2016) *Pricing under Rough Volatility*, Quantitative Finance; El Euch, Rosenbaum (2019) *The Characteristic Function of Rough Heston Models*, Mathematical Finance (fractional Riccati solution — needed if you swap in rough Heston as the SDE family).
- **Sigmoid/static parameterizations (background for calibration robustness):** Itkin, A. (2024). *A Sigmoid-Based Functional Description of the Volatility Smile.* https://ar5iv.arxiv.org/html/1407.0256
- **Crypto SV models (for Idea 8):** Sepp, A. — lognormal stochastic volatility with quadratic drift (search SSRN for latest working paper; used to explain crypto's fat tails / positive spot–vol correlation).
- **Symbolic/interpretable parameterizations (adjacent, for discussion section):** *Discovering Parametrizations of Implied Volatility with Symbolic Regression.* arXiv:2603.21892.

---

### Notes on using this list

- Items in **Group A–D** are your evaluation set: replicate A, benchmark against C and D, and use B for methodological framing.
- Items in **Group E** are non-negotiable — cite the no-arbitrage conditions (Roper; Fengler; Breeden–Litzenberger) precisely when you describe your test battery in the report.
- A few 2025–2026 preprints (Groups C, D, G) postdate most training data and were confirmed via a live search on 2026‑08‑18; re-check DOIs/venues before final submission in case of subsequent journal publication.
- Full author lists for entries 7 and 8 should be pulled directly from the arXiv abstract pages when you build your final citation list, since abbreviated author fields above were not fully resolved in search snippets.
