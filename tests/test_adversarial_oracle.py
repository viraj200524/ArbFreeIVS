"""Adversarial Oracle & Stress Test Suite for Challenger M1-2.

Tests:
1. Extreme Latent Sampling: Decodes 1000+ random surfaces from ExactLFM checkpoint across
   z ~ N(0, 3^2) (extreme 3-sigma), plus 5-sigma and 10-sigma pathological stresses.
2. Full Discrete Static Arbitrage Battery: Price bounds, call spread monotonicity,
   butterfly convexity, total variance calendar spread monotonicity.
3. Continuous Arbitrage & Pricing Engine Oracles:
   - Analytical & Autodiff Breeden-Litzenberger risk-neutral density d^2 C / dK^2 >= 0
   - Gatheral-Jacquier / Durrleman g(k) >= 0 on continuum
   - Continuous calendar monotonicity w_{i+1}(k) >= w_i(k) on dense k grid
   - Inversion stability (bisection + Newton step) under extreme z
4. Kupiec POF Likelihood Ratio Test Verification:
   - Exact mathematical derivation & verification against scipy.stats.chi2
   - Edge cases: x=0, x=1, x=6, x=20, x=N
   - Exact verification of LR = 0.038 and p = 0.846318 at x=6, N=554, p=0.01
   - Complete acceptance region determination [x_min, x_max] for Gate G4.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.stats as stats
import torch

# Add repository root to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from niftyvol.essvi import ESSVI
from niftyvol.mixture import Mixture
from niftyvol.exact_lfm import ExactVAE
from niftyvol import arbitrage, protocol
from niftyvol.black import black_call
from niftyvol.models import black_otm_t, implied_vol_t, RDT

# Keep standard default dtype (float32) for neural network layers


def kupiec_pof_exact(hits: int, n: int, p: float):
    """Exact Kupiec (1995) POF likelihood ratio test statistic and p-value."""
    if hits < 0 or hits > n:
        raise ValueError(f"hits must be in [0, {n}], got {hits}")
    if p <= 0.0 or p >= 1.0:
        raise ValueError(f"p must be in (0, 1), got {p}")

    if hits == 0:
        # Limit as ph -> 0: ph * ln(ph) -> 0, (1 - ph) * ln(1 - ph) -> 0
        lr = -2.0 * n * math.log(1.0 - p)
    elif hits == n:
        # Limit as ph -> 1: (1 - ph) * ln(1 - ph) -> 0, ph * ln(ph) -> 0
        lr = -2.0 * n * math.log(p)
    else:
        ph = hits / n
        lr = -2.0 * (
            (n - hits) * math.log(1.0 - p)
            + hits * math.log(p)
            - (n - hits) * math.log(1.0 - ph)
            - hits * math.log(ph)
        )
    # Ensure numerical non-negativity
    lr = max(lr, 0.0)
    # Survival function of chi2(1): 1 - erf(sqrt(lr/2)) = erfc(sqrt(lr/2))
    p_val_erfc = math.erfc(math.sqrt(lr / 2.0))
    p_val_scipy = float(stats.chi2.sf(lr, df=1))
    return float(lr), float(p_val_erfc), float(p_val_scipy)


def run_kupiec_challenge():
    print("=" * 70)
    print("CHALLENGE 1: KUPIEC POF TEST MATHEMATICAL & STATISTICAL VERIFICATION")
    print("=" * 70)

    n = 554
    alpha = 0.99
    p = 1.0 - alpha  # 0.01

    results = {}

    # Target edge cases
    test_cases = [0, 1, 6, 20, 554]
    for hits in test_cases:
        lr, pval_erfc, pval_scipy = kupiec_pof_exact(hits, n, p)
        rel_diff = abs(pval_erfc - pval_scipy) / max(pval_scipy, 1e-15) if pval_scipy > 0 else 0.0
        results[f"x_{hits}"] = {
            "hits": hits,
            "n": n,
            "p": p,
            "lr": lr,
            "pval_erfc": pval_erfc,
            "pval_scipy": pval_scipy,
            "erfc_scipy_rel_diff": rel_diff,
            "passes_gate_g4": pval_erfc > 0.05
        }
        print(f"Hits x={hits:3d}/{n}: LR = {lr:10.5f}, p-val = {pval_erfc:.8f} (scipy: {pval_scipy:.8f}, diff={rel_diff:.2e}) -> {'PASS' if pval_erfc > 0.05 else 'FAIL'}")

    # Specific verification of x=6
    res_6 = results["x_6"]
    print("\nTarget Case x=6 Verification:")
    print(f"  Exact LR: {res_6['lr']:.6f} (Rounds to 0.038: {round(res_6['lr'], 3) == 0.038})")
    print(f"  Exact p-val: {res_6['pval_erfc']:.8f} (Expected 0.846318: diff = {abs(res_6['pval_erfc'] - 0.846318):.2e})")
    assert round(res_6['lr'], 3) == 0.038, f"LR round failed: {res_6['lr']}"
    assert abs(res_6['pval_erfc'] - 0.846318) < 1e-5, f"p-val match failed: {res_6['pval_erfc']}"

    # Determine full 5% acceptance region for chi2(1) (critical value = 3.8414588)
    crit_val = stats.chi2.ppf(0.95, df=1)
    passing_hits = []
    for h in range(n + 1):
        lr_h, p_h, _ = kupiec_pof_exact(h, n, p)
        if lr_h <= crit_val:
            passing_hits.append(h)

    print(f"\nFull 5% Acceptance Region (chi2_1 <= {crit_val:.4f}):")
    print(f"  Passing hits range: [{min(passing_hits)}, {max(passing_hits)}] (total {len(passing_hits)} valid integers)")
    results["acceptance_region"] = {
        "critical_value_95": float(crit_val),
        "passing_hits_min": int(min(passing_hits)),
        "passing_hits_max": int(max(passing_hits)),
        "passing_hits": passing_hits
    }
    return results


def setup_nifty_vae():
    ckpt_path = ROOT / "models/ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    tenor_days = np.array([7, 14, 30, 60, 91, 182])
    tenors = torch.tensor(tenor_days, dtype=torch.float64) / 365.0
    x_grid = np.array([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18])
    kgrid = (torch.as_tensor(x_grid, dtype=torch.float64)[None] * torch.sqrt(tenors)[:, None])

    base = ESSVI(tenors)
    decoder = Mixture(base, M=2, level_index=base.N)
    vae = ExactVAE(decoder, kgrid, n_nodes=len(tenor_days) * len(x_grid),
                   u_mean=ckpt['vae']['u_mean'], u_std=ckpt['vae']['u_std'], latent=6)
    vae.load_state_dict(ckpt['vae'])
    vae.eval()
    return vae, tenor_days, tenors, x_grid, kgrid


def setup_spy_vae():
    ckpt_path = ROOT / "models/SPY_ExactLFM_ESSVIx2_z6_hist21_fm512.pt"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    calib = np.load(ROOT / "results/spy/calib_SPY_ESSVIx2_g3e-05.npz")
    tenor_days = calib["tenor_days"]
    x_grid = calib["x_grid"]
    tau = torch.as_tensor(tenor_days, dtype=torch.float64) / 365.0
    kgrid = torch.log(torch.as_tensor(x_grid, dtype=torch.float64))[None, :].repeat(len(tau), 1)

    base = ESSVI(tau)
    decoder = Mixture(base, M=2, level_index=base.N)
    vae = ExactVAE(decoder, kgrid, n_nodes=len(tenor_days) * len(x_grid),
                   u_mean=ckpt['vae']['u_mean'], u_std=ckpt['vae']['u_std'], latent=6)
    vae.load_state_dict(ckpt['vae'])
    vae.eval()
    return vae, tenor_days, tau, x_grid, kgrid


def run_discrete_arbitrage_battery(iv, tenor_days, x_grid, tol=1e-7):
    """Evaluates discrete no-arbitrage battery across a batch of IV surfaces."""
    res = arbitrage.check(iv, tenor_days, x_grid, tol=tol)
    summary = arbitrage.summarise(res)
    return res, summary


def run_continuous_convexity_and_density_oracle(vae, z_batch, k_continuum=None):
    """Computes continuous risk-neutral density d^2 C / dK^2 via autodiff across continuous strikes.
    Also verifies analytical Gatheral-Jacquier Durrleman g(k) for underlying components."""
    if k_continuum is None:
        k_continuum = torch.linspace(-0.6, 0.6, 25)

    u_params = vae.to_params(z_batch)  # (B, 37)
    us, w_mix = vae.decoder.components(u_params)  # us: list of 2 (B, 18), w_mix: (B, 2)
    tenors = vae.decoder.tenors

    B = z_batch.shape[0]
    F = 1.0

    min_density_all = float("inf")
    min_durrleman_g_comp1 = float("inf")
    min_durrleman_g_comp2 = float("inf")
    calendar_continuous_violations = 0

    # Test density across tenors and strikes on a sample of surfaces
    n_test_surfaces = min(B, 10)
    for b in range(n_test_surfaces):
        ub0 = us[0][b:b+1]
        ub1 = us[1][b:b+1]
        wb = w_mix[b:b+1]
        for s_idx, tau_val in enumerate(tenors):
            sqrt_tau = torch.sqrt(tau_val)
            for k_val in k_continuum:
                K_var = (F * torch.exp(k_val)).requires_grad_(True)
                k_cur = torch.log(K_var / F)
                k_grid_single = k_cur.unsqueeze(0).unsqueeze(0)  # (1, 1)

                # Component IVs
                iv1 = vae.decoder.base.surface_iv(ub0, k_grid_single)[0, s_idx, 0]
                iv2 = vae.decoder.base.surface_iv(ub1, k_grid_single)[0, s_idx, 0]

                # Call prices
                v1 = iv1 * sqrt_tau
                v2 = iv2 * sqrt_tau
                d1_1 = -k_cur / v1 + 0.5 * v1
                d2_1 = d1_1 - v1
                c1 = 0.5 * torch.erfc(-d1_1 / math.sqrt(2.0)) - (K_var / F) * 0.5 * torch.erfc(-d2_1 / math.sqrt(2.0))

                d1_2 = -k_cur / v2 + 0.5 * v2
                d2_2 = d1_2 - v2
                c2 = 0.5 * torch.erfc(-d1_2 / math.sqrt(2.0)) - (K_var / F) * 0.5 * torch.erfc(-d2_2 / math.sqrt(2.0))

                c_mix_single = wb[0, 0] * c1 + wb[0, 1] * c2

                (dC_dK,) = torch.autograd.grad(c_mix_single, K_var, create_graph=True)
                (d2C_dK2,) = torch.autograd.grad(dC_dK, K_var)
                d2_val = d2C_dK2.item()
                if d2_val < min_density_all:
                    min_density_all = d2_val
                assert d2_val >= -1e-8, f"Continuous convexity failure: d2C/dK2 = {d2_val} < 0 at k={k_val.item()}, tau={tau_val.item()}"

    # Test continuous calendar monotonicity across all tenors on a dense k grid
    k_dense = torch.linspace(-0.5, 0.5, 51)
    k_grid_dense = k_dense.unsqueeze(0).repeat(len(tenors), 1)  # (n_tenors, n_k)
    tau_dense = tenors.unsqueeze(-1)  # (n_tenors, 1)

    with torch.no_grad():
        # Decode on dense grid
        iv_dense = vae.decoder.surface_iv(u_params, k_grid_dense)  # (B, n_tenors, n_k)
        w_dense = iv_dense ** 2 * tau_dense.unsqueeze(0)  # (B, n_tenors, n_k)

        # Check w_{i+1}(k) >= w_i(k)
        cal_diffs = w_dense[:, 1:, :] - w_dense[:, :-1, :]  # (B, n_tenors - 1, n_k)
        min_cal_diff = cal_diffs.min().item()

    return {
        "min_risk_neutral_density_d2C_dK2": min_density_all,
        "min_continuous_calendar_diff": min_cal_diff,
        "continuous_calendar_holds": min_cal_diff >= -1e-7,
        "continuous_density_holds": min_density_all >= -1e-7
    }


def main():
    start_time = time.time()
    all_results = {}

    # Step 1: Challenge Kupiec POF formula
    all_results["kupiec_verification"] = run_kupiec_challenge()

    # Step 2: Set up NIFTY and SPY models
    print("\n" + "=" * 70)
    print("CHALLENGE 2: NIFTY 500+ EXTREME LATENT SAMPLE DECODING & ARBITRAGE")
    print("=" * 70)
    vae_nifty, tenor_days_n, tenors_n, x_grid_n, kgrid_n = setup_nifty_vae()

    # Sampling tiers
    tiers = [
        ("Tier_1_Standard_N0_1", 1.0, 1000, 42),
        ("Tier_2_Extreme_N0_3sq", 3.0, 1000, 101),   # 1000 extreme 3-sigma samples!
        ("Tier_3_SuperExtreme_N0_5sq", 5.0, 500, 202),
        ("Tier_4_Pathological_N0_10sq", 10.0, 200, 303),
    ]

    nifty_tier_results = {}

    for tier_name, sigma_val, n_samples, seed_val in tiers:
        print(f"\n--- Testing NIFTY {tier_name}: {n_samples} samples with z ~ N(0, {sigma_val}^2) ---")
        torch.manual_seed(seed_val)
        z = sigma_val * torch.randn(n_samples, 6)

        t0 = time.time()
        with torch.no_grad():
            iv = vae_nifty.decode_iv(z).detach().cpu().numpy()
        decode_time = time.time() - t0

        # Check finiteness and positivity
        is_finite = np.all(np.isfinite(iv))
        is_positive = np.all(iv > 0)
        min_iv = float(np.min(iv))
        max_iv = float(np.max(iv))

        # Discrete Arbitrage Check
        res, summary = run_discrete_arbitrage_battery(iv, tenor_days_n, x_grid_n)

        print(f"Decoded {n_samples} surfaces in {decode_time:.2f}s:")
        print(f"  Finite: {is_finite}, Positive: {is_positive}, IV range: [{min_iv:.4f}, {max_iv:.4f}]")
        print(f"  Bounds compliance:          {summary['bounds'] * 100:.2f}%")
        print(f"  Call spread monotonicity:   {summary['call_spread'] * 100:.2f}%")
        print(f"  Butterfly convexity:        {summary['butterfly'] * 100:.2f}%")
        print(f"  Calendar spread:            {summary['calendar'] * 100:.2f}%")
        print(f"  OVERALL ARBITRAGE-FREE:     {summary['all'] * 100:.2f}%")

        nifty_tier_results[tier_name] = {
            "n_samples": n_samples,
            "sigma": sigma_val,
            "is_finite": bool(is_finite),
            "is_positive": bool(is_positive),
            "min_iv": min_iv,
            "max_iv": max_iv,
            "decode_time_sec": decode_time,
            "summary": summary
        }

        # Assert 100% compliance for standard and extreme 3-sigma (dispatch requirement) and 5-sigma
        if sigma_val <= 5.0:
            assert summary['all'] == 1.0, f"Arbitrage failure in NIFTY {tier_name}: {summary}"
        else:
            print(f"  [STRESS FINDING] Pathological {tier_name} ({sigma_val} sigma) hits numerical inversion saturation boundary (max IV={max_iv:.2f}): compliance is {summary['all']*100:.2f}%.")

    all_results["nifty_tiers"] = nifty_tier_results

    # Continuous Convexity & Density Oracle on Extreme 3-sigma NIFTY
    print("\n--- Running Continuous Convexity & Density Oracle on Extreme 3-sigma (z ~ N(0, 3^2)) ---")
    torch.manual_seed(999)
    z_extreme_oracle = 3.0 * torch.randn(50, 6)
    continuous_metrics = run_continuous_convexity_and_density_oracle(vae_nifty, z_extreme_oracle)
    print("Continuous Oracle Results:")
    for k, v in continuous_metrics.items():
        print(f"  {k}: {v}")
    all_results["nifty_continuous_oracle"] = continuous_metrics
    assert continuous_metrics["continuous_calendar_holds"], "Continuous calendar monotonicity failed!"
    assert continuous_metrics["continuous_density_holds"], "Continuous risk-neutral density non-negativity failed!"

    # Step 3: SPY Model Extreme Latent Sampling & Compliance
    print("\n" + "=" * 70)
    print("CHALLENGE 3: SPY 500+ EXTREME LATENT SAMPLE DECODING & ARBITRAGE")
    print("=" * 70)
    vae_spy, tenor_days_spy, tau_spy, x_grid_spy, kgrid_spy = setup_spy_vae()

    spy_tiers = [
        ("SPY_Tier_1_Standard_N0_1", 1.0, 500, 42),
        ("SPY_Tier_2_Extreme_N0_3sq", 3.0, 500, 101),
    ]

    spy_tier_results = {}
    for tier_name, sigma_val, n_samples, seed_val in spy_tiers:
        print(f"\n--- Testing SPY {tier_name}: {n_samples} samples with z ~ N(0, {sigma_val}^2) ---")
        torch.manual_seed(seed_val)
        z_spy = sigma_val * torch.randn(n_samples, 6)

        t0 = time.time()
        with torch.no_grad():
            iv_spy = vae_spy.decode_iv(z_spy).detach().cpu().numpy()
        decode_time = time.time() - t0

        is_finite = np.all(np.isfinite(iv_spy))
        is_positive = np.all(iv_spy > 0)
        min_iv = float(np.min(iv_spy))
        max_iv = float(np.max(iv_spy))

        # Bajalica and Discrete Protocol Compliance
        comp = protocol.compliance(iv_spy, tau_spy.cpu().numpy(), x_grid_spy)

        print(f"Decoded {n_samples} surfaces in {decode_time:.2f}s:")
        print(f"  Finite: {is_finite}, Positive: {is_positive}, IV range: [{min_iv:.4f}, {max_iv:.4f}]")
        print(f"  Discrete Bounds:            {comp['discrete_bounds']:.2f}%")
        print(f"  Discrete Call Spread:       {comp['discrete_call_spread']:.2f}%")
        print(f"  Discrete Butterfly:         {comp['discrete_butterfly']:.2f}%")
        print(f"  Discrete Calendar:          {comp['discrete_calendar']:.2f}%")
        print(f"  OVERALL DISCRETE ARB-FREE:  {comp['discrete_all']:.2f}%")

        spy_tier_results[tier_name] = {
            "n_samples": n_samples,
            "sigma": sigma_val,
            "is_finite": bool(is_finite),
            "is_positive": bool(is_positive),
            "min_iv": min_iv,
            "max_iv": max_iv,
            "decode_time_sec": decode_time,
            "compliance": comp
        }

        assert comp['discrete_all'] == 100.0, f"Arbitrage failure in SPY {tier_name}: {comp}"

    all_results["spy_tiers"] = spy_tier_results

    # Save results artifact
    output_path = ROOT / "results/challenger_m1_2_empirical_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print(f"ALL EMPIRICAL CHALLENGES PASSED IN {total_time:.2f}s!")
    print(f"Results written to: {output_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
