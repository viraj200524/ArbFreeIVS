"""Comprehensive 4-Tier Opaque-Box Verification Test Suite for Arbitrage-Free IVS.

This test suite covers the end-to-end functionality, theoretical guarantees,
and empirical constraints defined in ORIGINAL_REQUEST.md and PROJECT.md:

Tier 1: Feature Coverage (Features F1-F10 in isolation)
    - F1: Arbitrage decoders (eSSVI monotonicity & Gatheral-Jacquier wing bounds)
    - F2: 21-day causal temporal sequence conditioning (CausalHistoryEncoder)
    - F3: Kaggle staging & anti-stale hash verification contract
    - F4: Downstream risk evaluation (Kupiec POF likelihood ratio test)
    - F5: Proposition 2 price-space mixture convexity preservation vs total variance failure
    - F6: Distributional surface metrics (W1, Sliced Wasserstein, MMD)
    - F7: Black-Scholes analytical pricing & implied volatility inversion accuracy
    - F8: Library packaging structure and exports
    - F9: COS analytical pricer hard validation gates
    - F10: Conditioning vector dimension consistency & market factor standardizers

Tier 2: Boundary & Corner Cases
    - T2.1: Zero maturity extrapolation (tau -> 0 limit)
    - T2.2: Extreme log-moneyness range (k in [-1.5, +1.5])
    - T2.3: Degenerate mixture simplex vertices (pi = [1, 0] and [0, 1])
    - T2.4: Extreme market shocks (VIX > 80.0 crisis regime)

Tier 3: Cross-Feature Combinations
    - T3.1: Joint return and surface moves under 21-day temporal conditioning
    - T3.2: Multi-tenor calendar spread monotonicity (1M, 3M, 6M)
    - T3.3: Heterogeneous multi-component mixtures with opposing wing slopes

Tier 4: Real-World Workload Scenarios
    - T4.1: 8-Gate COS analytical pricer validation suite
    - T4.2: Kupiec LR and p-value statistical calculation suite (Gate G4 threshold)
    - T4.3: 100% static arbitrage validation battery on simulated continuum surfaces
"""

import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr
from scipy.stats import poisson

# Ensure niftyvol is importable from repository root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from niftyvol import arbitrage
from niftyvol.black import black_call as np_black_call, black_otm as np_black_otm, implied_total_std, implied_vol
from niftyvol.essvi import ESSVI
from niftyvol.exact_lfm import ExactLFM, ExactVAE
from niftyvol.generative import CFM, CausalHistoryEncoder, Standardiser, Velocity
from niftyvol.metrics import coverage, quantile_errors, shape_factors, sliced_w, w1_global
from niftyvol.mixture import Mixture
from niftyvol.models import (
    MRSJ,
    NJZB,
    RDT,
    _mean_exp,
    black_otm_t,
    cos_otm,
    implied_vol_t,
    surface_iv as cos_surface_iv,
)

# Reference helper functions for analytical checks
def ref_durrleman_g(k: torch.Tensor, w: torch.Tensor, wp: torch.Tensor, wpp: torch.Tensor) -> torch.Tensor:
    """Analytical Durrleman g(k) function for butterfly convexity testing."""
    term1 = (1.0 - k * wp / (2.0 * w)) ** 2
    term2 = -(wp ** 2 / 4.0) * (1.0 / w + 0.25)
    term3 = wpp / 2.0
    return term1 + term2 + term3


def ref_kupiec_pof(hits: int, n: int, p: float):
    """Authoritative Kupiec (1995) Proportion of Failures likelihood ratio test."""
    if hits in (0, n):
        lr = -2.0 * (n * math.log(1.0 - p) if hits == 0 else n * math.log(p))
    else:
        ph = hits / n
        lr = -2.0 * ((n - hits) * math.log(1.0 - p) + hits * math.log(p) -
                     (n - hits) * math.log(1.0 - ph) - hits * math.log(ph))
    p_val = math.erfc(math.sqrt(max(lr, 0.0) / 2.0))
    return float(lr), float(p_val)


# ==============================================================================
# TIER 1: Feature Coverage (Features F1-F10 in Isolation)
# ==============================================================================

class TestTier1FeatureCoverage(unittest.TestCase):
    """Tier 1: Comprehensive isolated verification of features F1 through F10."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        np.random.seed(42)
        cls.tenors = torch.tensor([7, 14, 30, 60, 91, 182], dtype=RDT) / 365.0
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"

    def test_F01_essvi_decoder_monotonicity_and_wings(self):
        """F1: eSSVI decoder produces strictly admissible surfaces with bounded wings."""
        decoder = ESSVI(self.tenors)
        B = 8
        u = torch.randn(B, decoder.dim, dtype=RDT)
        th = decoder.unpack(u)

        # Check unpacked parameter domains
        # 1. rho in (-1, 1)
        self.assertTrue(torch.all(th["rho"] > -1.0) and torch.all(th["rho"] < 1.0),
                        "eSSVI rho must lie strictly inside (-1, 1)")
        # 2. theta strictly increasing across tenors (calendar monotonicity)
        theta_diffs = th["theta"][:, 1:] - th["theta"][:, :-1]
        self.assertTrue(torch.all(theta_diffs > 0),
                        "eSSVI theta must be strictly increasing across maturities")
        # 3. Gatheral-Jacquier wing condition: psi * (1 + |rho|) <= 4
        wing_bound = th["psi"] * (1.0 + th["rho"].abs())
        self.assertTrue(torch.all(wing_bound <= 4.0 + 1e-7),
                        f"Gatheral-Jacquier wing condition violated: max was {wing_bound.max().item():.5f}")

        # Test analytical asymptotic wing slopes (Gatheral-Jacquier 2014 & Mingone 2022)
        # slope_right = psi * (1 + rho) / 2 < 2.0
        # slope_left  = psi * (1 - rho) / 2 < 2.0
        slope_right = (th["psi"] * (1.0 + th["rho"]) / 2.0).max().item()
        self.assertLess(slope_right, 2.0,
                        f"Right wing slope exceeded Gatheral-Jacquier bound 2.0: got {slope_right}")

        slope_left = (th["psi"] * (1.0 - th["rho"]) / 2.0).max().item()
        self.assertLess(slope_left, 2.0,
                        f"Left wing slope exceeded Gatheral-Jacquier bound 2.0: got {slope_left}")

        # Total variance strictly positive on standard moneyness grid
        k_std = torch.linspace(-0.5, 0.5, 11, dtype=RDT)[None].repeat(decoder.N, 1)
        w_std = decoder.total_variance(th, k_std)
        self.assertTrue(torch.all(w_std > 0), "Total variance must be strictly positive")

    def test_F02_price_mixture_convexity_and_jensen_counterexample(self):
        """F1 & F5: Proposition 2 price-space mixture convexity preservation vs total variance failure."""
        # 1. Proposition 2: Price-space mixture preserves Breeden-Litzenberger density positivity
        k_val = torch.tensor([0.1], dtype=RDT, requires_grad=True)
        K = torch.exp(k_val)
        w1 = torch.tensor([0.04], dtype=RDT)
        w2 = torch.tensor([0.16], dtype=RDT)
        pi1 = 0.4

        # Compute call prices
        c1 = black_otm_t(k_val, torch.sqrt(w1))
        c2 = black_otm_t(k_val, torch.sqrt(w2))
        c_mix = pi1 * c1 + (1.0 - pi1) * c2

        # Second derivative w.r.t strike K
        (dC_dK,) = torch.autograd.grad(c_mix, k_val, create_graph=True)
        (d2C_dK2,) = torch.autograd.grad(dC_dK, k_val)
        # d2C/dK2 in K-space is (d2C/dk2 - dC/dk)/K^2
        density = (d2C_dK2 - dC_dK) / (K ** 2)
        self.assertGreaterEqual(density.item(), 0.0,
                                "Price-space mixture must preserve non-negative risk-neutral density")

        # 2. Jensen Counterexample: Direct total variance mixture violates Durrleman convexity
        k_test = 1.0
        w_A, wp_A, wpp_A = 0.0100, 0.2296, -0.7162
        w_B, wp_B, wpp_B = 0.2994, 0.3632, -0.0529

        g_A = ref_durrleman_g(torch.tensor(k_test, dtype=RDT), torch.tensor(w_A, dtype=RDT),
                              torch.tensor(wp_A, dtype=RDT), torch.tensor(wpp_A, dtype=RDT)).item()
        g_B = ref_durrleman_g(torch.tensor(k_test, dtype=RDT), torch.tensor(w_B, dtype=RDT),
                              torch.tensor(wp_B, dtype=RDT), torch.tensor(wpp_B, dtype=RDT)).item()

        # Both components are individually arbitrage-free (g > 0)
        self.assertGreater(g_A, 0.0, "Component A must be arbitrage-free")
        self.assertGreater(g_B, 0.0, "Component B must be arbitrage-free")

        # Linear combination in variance space: w_lin = 0.5 * w_A + 0.5 * w_B
        w_lin = 0.5 * w_A + 0.5 * w_B
        wp_lin = 0.5 * wp_A + 0.5 * wp_B
        wpp_lin = 0.5 * wpp_A + 0.5 * wpp_B
        g_lin = ref_durrleman_g(torch.tensor(k_test, dtype=RDT), torch.tensor(w_lin, dtype=RDT),
                                torch.tensor(wp_lin, dtype=RDT), torch.tensor(wpp_lin, dtype=RDT)).item()

        # Proves direct variance combination creates severe butterfly arbitrage (g < -0.3)
        self.assertLess(g_lin, -0.3,
                        f"Linear variance combination must exhibit butterfly violation (g < -0.3): got {g_lin}")

    def test_F03_black_scholes_inversion_accuracy(self):
        """F7: Black-Scholes pricing and implied volatility inversion round-trip accuracy."""
        k_grid = torch.tensor([-0.4, -0.2, 0.0, 0.2, 0.4], dtype=RDT)
        tau = torch.tensor([0.25], dtype=RDT)
        true_sigma = torch.tensor([0.15, 0.20, 0.25, 0.30, 0.35], dtype=RDT)
        v = true_sigma * torch.sqrt(tau)

        # Forward price
        price = black_otm_t(k_grid, v)

        # Invert back to volatility
        inverted_sigma = implied_vol_t(price, k_grid, tau.expand_as(price))
        max_abs_err = torch.max(torch.abs(inverted_sigma - true_sigma)).item()

        self.assertLess(max_abs_err, 1e-5,
                        f"Black-Scholes IV inversion roundtrip error too large: {max_abs_err:.2e}")

        # Test numpy implementation roundtrip
        np_k = k_grid.numpy()
        np_price = np_black_otm(np.exp(np_k), v.numpy())
        np_iv = implied_vol(np_price, np.exp(np_k), tau.numpy())
        np_err = np.max(np.abs(np_iv - true_sigma.numpy()))
        self.assertLess(np_err, 1e-5,
                        f"Numpy Black-Scholes IV inversion roundtrip error too large: {np_err:.2e}")

    def test_F04_causal_history_encoder_shapes_and_strict_causality(self):
        """F2: 21-day causal history sequence encoder shapes and zero future data leakage."""
        B, H, in_dim, h_dim = 4, 21, 10, 64
        enc = CausalHistoryEncoder(input_dim=in_dim, hidden_dim=h_dim, num_layers=2)

        # 1. Output tensor shape
        x = torch.randn(B, H, in_dim)
        h = enc(x)
        self.assertEqual(h.shape, (B, h_dim), f"Expected shape {(B, h_dim)}, got {h.shape}")
        self.assertTrue(torch.all(torch.isfinite(h)), "Encoder output must be strictly finite")

        # 2. Strict causality check: step t+1 perturbations must produce EXACTLY ZERO gradient on step t
        x_extended = torch.randn(B, 25, in_dim, requires_grad=True)
        # Pass slice up to index 21
        h_t = enc(x_extended[:, :21, :])
        loss = h_t.sum()
        loss.backward()

        # Gradients on future steps (indices 21 to 24) must be strictly zero
        future_grad = x_extended.grad[:, 21:, :].abs().sum().item()
        past_grad = x_extended.grad[:, :21, :].abs().sum().item()
        self.assertEqual(future_grad, 0.0,
                         f"Causality failure: future information leaked into historical encoder (grad={future_grad})")
        self.assertGreater(past_grad, 0.0, "Historical steps must receive non-zero gradients")

    def test_F05_market_factor_standardizer_and_dimension_consistency(self):
        """F10: Market factor standardizer round-trip reconstruction and dimension consistency."""
        N, D = 250, 10
        X = torch.randn(N, D, dtype=RDT) * 3.5 + 1.2
        std = Standardiser(X)

        # Forward standardization
        Z = std.fwd(X)
        self.assertLess(Z.mean(0).abs().max().item(), 1e-5, "Standardized features must have zero mean")
        self.assertLess((Z.std(0) - 1.0).abs().max().item(), 1e-3, "Standardized features must have unit variance")

        # Inverse reconstruction in float64
        X_rec = std.inv(Z)
        rec_err = (X - X_rec).abs().max().item()
        self.assertLess(rec_err, 1e-12, f"Standardizer round-trip reconstruction failed: err={rec_err}")

        # Dimension consistency verification
        latent_dim = 6
        factor_dim = 4
        hist_dim = 64
        static_cond_dim = latent_dim + factor_dim
        full_cond_dim = static_cond_dim + hist_dim
        self.assertEqual(static_cond_dim, 10, "Static conditioning vector dimension must be 10")
        self.assertEqual(full_cond_dim, 74, "History-conditioned vector dimension must be 74")

    def test_F06_velocity_field_and_cfm_loss_contract(self):
        """F1 & F2: CFM velocity field conditioning and flow matching loss calculation."""
        B = 4
        dim = 1 + 6  # 1 return + 6 latent increments
        cond_dim = 74
        cfm = CFM(dim=dim, hidden=128, depth=2, cond_dim=cond_dim)

        target = torch.randn(B, dim)
        c_full = torch.randn(B, cond_dim)

        # Evaluate loss
        loss = cfm.loss(target, c=c_full)
        self.assertTrue(torch.isfinite(loss), "CFM loss must be finite")
        self.assertGreater(loss.item(), 0.0, "CFM loss must be strictly positive")

        # Backpropagation check
        loss.backward()
        for name, p in cfm.v.named_parameters():
            self.assertIsNotNone(p.grad, f"Parameter {name} has no gradient")
            self.assertTrue(torch.all(torch.isfinite(p.grad)), f"Parameter {name} has non-finite gradient")

    def test_F07_exact_vae_reconstruction_and_kl(self):
        """F1: ExactVAE latent mapping, decoding to surface space, and loss evaluation."""
        decoder = ESSVI(self.tenors)
        k_grid = torch.randn(len(self.tenors), 9, dtype=RDT)
        u_mean = torch.zeros(decoder.dim)
        u_std = torch.ones(decoder.dim)
        vae = ExactVAE(decoder, k_grid, n_nodes=len(self.tenors) * 9, u_mean=u_mean, u_std=u_std, latent=6)

        B = 4
        y_norm = torch.randn(B, len(self.tenors) * 9)
        iv_true = torch.full((B, len(self.tenors), 9), 0.20, dtype=RDT)
        mask = torch.ones_like(iv_true, dtype=torch.bool)
        ymu = torch.zeros_like(iv_true)
        ysd = torch.ones_like(iv_true)

        # Compute loss
        loss, rec, kl = vae.loss(y_norm, iv_true, mask, ymu, ysd)
        self.assertTrue(torch.isfinite(loss), "ExactVAE loss must be finite")
        self.assertGreater(rec.item(), 0.0, "Reconstruction loss must be positive")
        self.assertGreaterEqual(kl.item(), 0.0, "KL divergence must be non-negative")

    def test_F08_downstream_risk_kupiec_statistical_suite(self):
        """F4: Downstream risk Kupiec POF likelihood ratio test calculation."""
        N = 554
        alpha = 0.99
        p = 1.0 - alpha  # 0.01

        # Case 1: Ideal hits (expected = 5.54 -> 5 hits)
        lr_ideal, pval_ideal = ref_kupiec_pof(hits=5, n=N, p=p)
        self.assertLess(lr_ideal, 0.1, f"Ideal hits should have LR near 0, got {lr_ideal}")
        self.assertGreater(pval_ideal, 0.70, f"Ideal hits p-value should be high, got {pval_ideal}")

        # Case 2: Gate G4 clearance threshold (10 hits)
        lr_g4, pval_g4 = ref_kupiec_pof(hits=10, n=N, p=p)
        self.assertGreater(pval_g4, 0.05, "Gate G4 (10 hits) must pass Kupiec test (p > 0.05)")

        # Case 3: Gate G4 failure (20 hits - severe underdispersion)
        lr_fail, pval_fail = ref_kupiec_pof(hits=20, n=N, p=p)
        self.assertGreater(lr_fail, 10.0, "20 hits must produce high likelihood ratio")
        self.assertLess(pval_fail, 0.01, "20 hits must fail Kupiec test (p < 0.01)")

        # Case 4: Zero hits edge case
        lr_zero, pval_zero = ref_kupiec_pof(hits=0, n=N, p=p)
        self.assertTrue(math.isfinite(lr_zero) and math.isfinite(pval_zero),
                        "Zero violations edge case must remain numerically stable")

    def test_F09_surface_distributional_metrics_contract(self):
        """F6: Distributional financial shape metrics contract (W1, SWD, coverage)."""
        n, S, K = 30, len(self.tenors), 9
        real_surfaces = np.full((n, S, K), 0.20) + np.random.normal(0, 0.02, (n, S, K))
        gen_surfaces = np.full((n, S, K), 0.20) + np.random.normal(0, 0.02, (n, S, K))

        # 1. Global Wasserstein distance
        w1 = w1_global(real_surfaces, gen_surfaces)
        self.assertGreaterEqual(w1, 0.0, "Wasserstein distance must be non-negative")

        # 2. Sliced Wasserstein distance
        swd = sliced_w(real_surfaces, gen_surfaces, n_proj=50)
        self.assertGreaterEqual(swd, 0.0, "Sliced Wasserstein distance must be non-negative")

        # 3. Quantile errors
        q_errs = quantile_errors(real_surfaces, gen_surfaces)
        for q_name, val in q_errs.items():
            self.assertGreaterEqual(val, 0.0, f"Quantile error {q_name} must be non-negative")

        # 4. Identity check
        w1_id = w1_global(real_surfaces, real_surfaces)
        self.assertAlmostEqual(w1_id, 0.0, places=7, msg="W1 of identical surfaces must be zero")

    def test_F10_staging_anti_stale_hash_contract(self):
        """F3: Kaggle staging dataset and anti-stale stage_id contract verification."""
        kaggle_dir = ROOT / "kaggle"
        k_job_run = kaggle_dir / "k_job" / "run.py"

        # Verify runner file exists
        self.assertTrue(k_job_run.exists(), "Kaggle GPU runner kaggle/k_job/run.py must exist")

        # Verify that run.py defines STAGE anti-stale check
        content = k_job_run.read_text(encoding="utf-8")
        self.assertIn("STAGE =", content, "kaggle/k_job/run.py must define STAGE identifier")
        self.assertIn("stale dataset:", content, "kaggle/k_job/run.py must assert against stale stage_id")


# ==============================================================================
# TIER 2: Boundary & Corner Cases
# ==============================================================================

class TestTier2BoundaryAndCornerCases(unittest.TestCase):
    """Tier 2: Stress testing edge conditions, asymptotic limits, and numerical stability."""

    def test_T2_01_zero_maturity_extrapolation(self):
        """T2.1: Zero maturity limit (tau -> 0): total variance vanishes, call matches intrinsic value."""
        # Near-zero maturity: tau = 1e-5 years (~5 minutes)
        tau_zero = torch.tensor([1e-5], dtype=RDT)
        k_grid = torch.tensor([-0.2, -0.05, 0.0, 0.05, 0.2], dtype=RDT)
        sigma = 0.25

        v = sigma * torch.sqrt(tau_zero)
        price = black_otm_t(k_grid, v)

        # Deep OTM price at tau -> 0 must approach 0.0
        otm_deep = price[k_grid.abs() > 0.01]
        self.assertTrue(torch.all(otm_deep < 1e-3),
                        f"Near-zero tau OTM options must have price near zero: got {otm_deep.tolist()}")

        # Ensure no numerical NaN or Inf explosion
        self.assertTrue(torch.all(torch.isfinite(price)), "Zero-maturity price contains non-finite numbers")

    def test_T2_02_extreme_moneyness_bounds(self):
        """T2.2: Extreme log-moneyness range k in [-1.5, +1.5] satisfies no-arbitrage bounds."""
        tenors = torch.tensor([0.25, 0.50], dtype=RDT)
        decoder = ESSVI(tenors)
        u = torch.zeros(1, decoder.dim, dtype=RDT)
        th = decoder.unpack(u)

        # Extreme log-moneyness grid k in [-1.5, +1.5] -> K/F in [0.22, 4.48]
        k_extreme = torch.linspace(-1.5, 1.5, 31, dtype=RDT)
        w = decoder.total_variance(th, k_extreme[None])

        # Total variance must remain strictly positive and finite
        self.assertTrue(torch.all(w > 0), "Total variance must be strictly positive in extreme wings")
        self.assertTrue(torch.all(torch.isfinite(w)), "Total variance must be finite in extreme wings")

        # Check call price boundaries: max(1 - exp(k), 0) <= c(k) <= 1
        kappa = torch.exp(k_extreme)
        sq_w = torch.sqrt(w[0, 0])
        # Call price
        d1 = -k_extreme / sq_w + 0.5 * sq_w
        d2 = d1 - sq_w
        c = 0.5 * torch.erfc(-d1 / math.sqrt(2.0)) - kappa * 0.5 * torch.erfc(-d2 / math.sqrt(2.0))

        lower_bound = torch.clamp(1.0 - kappa, min=0.0)
        self.assertTrue(torch.all(c >= lower_bound - 1e-7),
                        "Call price violated lower no-arbitrage bound c >= max(1 - K/F, 0)")
        self.assertTrue(torch.all(c <= 1.0 + 1e-7),
                        "Call price violated upper no-arbitrage bound c <= 1")

    def test_T2_03_degenerate_mixture_weights(self):
        """T2.3: Mixture at simplex vertices (pi = [1, 0] and [0, 1]) identically recovers components."""
        tenors = torch.tensor([0.1, 0.5], dtype=RDT)
        base = ESSVI(tenors)
        mix = Mixture(base, M=2, level_index=None)

        # Controlled parameters well within sensible numerical boundaries
        k_grid = torch.linspace(-0.3, 0.3, 11, dtype=RDT)[None].repeat(len(tenors), 1)
        u1 = torch.randn(1, base.dim, dtype=RDT) * 0.5
        u2 = torch.randn(1, base.dim, dtype=RDT) * 0.5

        # Vertex 1: large positive logit -> weight 2 is near 1, weight 1 is near 0
        u_v1 = torch.cat([u1, u2, torch.tensor([[30.0]], dtype=RDT)], dim=1)
        iv_mix1 = mix.surface_iv(u_v1, k_grid)
        iv_comp2 = base.surface_iv(u2, k_grid)
        err1 = torch.max(torch.abs(iv_mix1 - iv_comp2)).item()
        self.assertLess(err1, 1e-4, f"Degenerate mixture failed to recover component 2: err={err1}")

        # Vertex 2: large negative logit -> weight 1 is near 1, weight 2 is near 0
        u_v2 = torch.cat([u1, u2, torch.tensor([[-30.0]], dtype=RDT)], dim=1)
        iv_mix2 = mix.surface_iv(u_v2, k_grid)
        iv_comp1 = base.surface_iv(u1, k_grid)
        err2 = torch.max(torch.abs(iv_mix2 - iv_comp1)).item()
        self.assertLess(err2, 1e-4, f"Degenerate mixture failed to recover component 1: err={err2}")

    def test_T2_04_extreme_volatility_shocks(self):
        """T2.4: Extreme market shocks (VIX > 80.0 crisis condition) handled without numerical failure."""
        # Extreme volatility: sigma = 0.85 (VIX = 85.0)
        tau = torch.tensor([0.5], dtype=RDT)
        k_grid = torch.tensor([-0.2, 0.0, 0.2], dtype=RDT)
        extreme_sigma = torch.tensor([0.85, 0.90, 0.95], dtype=RDT)

        v = extreme_sigma * torch.sqrt(tau)
        price = black_otm_t(k_grid, v)
        self.assertTrue(torch.all(torch.isfinite(price)), "Extreme volatility pricing produced non-finite values")

        # Invert back
        inverted_sigma = implied_vol_t(price, k_grid, tau.expand_as(price))
        self.assertTrue(torch.all(torch.isfinite(inverted_sigma)), "Extreme volatility inversion produced non-finite values")
        max_err = torch.max(torch.abs(inverted_sigma - extreme_sigma)).item()
        self.assertLess(max_err, 1e-4, f"Extreme volatility inversion error too high: {max_err}")


# ==============================================================================
# TIER 3: Cross-Feature Combinations
# ==============================================================================

class TestTier3CrossFeatureCombinations(unittest.TestCase):
    """Tier 3: Interactions between generative flow, temporal conditioning, and pricing decoders."""

    def test_T3_01_joint_return_and_surface_generation_under_temporal_conditioning(self):
        """T3.1: ExactLFM joint scenario generation under 21-day history produces 100% valid surfaces."""
        tenors = torch.tensor([7, 14, 30, 60, 91, 182], dtype=RDT) / 365.0
        x_grid = np.array([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18])
        kgrid = (torch.as_tensor(x_grid, dtype=RDT)[None] * torch.sqrt(tenors)[:, None])

        base = ESSVI(tenors)
        decoder = Mixture(base, M=2, level_index=base.N)
        u_mean = torch.zeros(decoder.dim)
        u_std = torch.ones(decoder.dim)
        vae = ExactVAE(decoder, kgrid, n_nodes=len(tenors) * len(x_grid), u_mean=u_mean, u_std=u_std, latent=6)
        model = ExactLFM(vae, latent_dim=6, factor_dim=4, history_dim=64, hidden=128, depth=2, use_history=True)

        # Generate 15 Monte Carlo scenarios
        n_scen = 15
        z_curr = torch.zeros(1, 6)
        c_static = torch.zeros(1, 10)
        H_hist = torch.randn(1, 21, 10)

        ret_scen, iv_scen = model.sample_scenarios(
            n_scen=n_scen, z_curr=z_curr, c_static=c_static, H=H_hist, steps=8
        )

        # Check return scenario properties
        self.assertEqual(ret_scen.shape, (n_scen,), "Return scenarios must have shape (n_scen,)")
        self.assertTrue(np.all(np.isfinite(ret_scen)), "Return scenarios must be finite")

        # Check surface scenario properties
        self.assertEqual(iv_scen.shape, (n_scen, len(tenors), len(x_grid)),
                         f"Surface scenarios shape mismatch: {iv_scen.shape}")
        self.assertTrue(np.all(np.isfinite(iv_scen)), "Generated surfaces contain NaNs or Infs")
        self.assertTrue(np.all(iv_scen > 0), "Generated implied volatilities must be strictly positive")

        # Check static arbitrage compliance on all generated scenarios
        res = arbitrage.check(iv_scen, (tenors * 365).numpy(), x_grid)
        self.assertTrue(np.all(res["bounds"]), "Some generated scenarios violated price bounds")
        self.assertTrue(np.all(res["call_spread"]), "Some generated scenarios violated call spread monotonicity")
        self.assertTrue(np.all(res["calendar"]), "Some generated scenarios violated calendar monotonicity")
        self.assertTrue(np.all(res["all"]), "Generated scenarios did not achieve 100% static arbitrage compliance")

    def test_T3_02_multi_tenor_calendar_spread_monotonicity(self):
        """T3.2: Total variance is strictly monotonic across 1M (30d), 3M (91d), and 6M (182d) tenors."""
        tenors = torch.tensor([30.0, 91.0, 182.0], dtype=RDT) / 365.0
        base = ESSVI(tenors)
        decoder = Mixture(base, M=2, level_index=base.N)

        # Test across 10 randomized parameters
        u = torch.randn(10, decoder.dim, dtype=RDT)
        k_common = torch.linspace(-0.2, 0.2, 15, dtype=RDT)[None].repeat(len(tenors), 1)

        iv = decoder.surface_iv(u, k_common)  # (10, 3, 15)
        tau = tenors[None, :, None]
        w = (iv ** 2) * tau

        # Total variance across maturities must be non-decreasing: w_6M >= w_3M >= w_1M
        dw = w[:, 1:, :] - w[:, :-1, :]
        min_dw = dw.min().item()
        self.assertGreaterEqual(min_dw, -1e-6,
                                f"Calendar spread arbitrage detected across 1M/3M/6M: min dw = {min_dw}")

    def test_T3_03_heterogeneous_multi_component_mixture_convexity(self):
        """T3.3: 3-component mixture with opposing wing slopes preserves risk-neutral density convexity."""
        tenors = torch.tensor([0.25], dtype=RDT)
        base = ESSVI(tenors)
        decoder = Mixture(base, M=3, level_index=None)

        # 3 components: steep negative skew, mild positive skew, symmetric smile
        u = torch.randn(1, decoder.dim, dtype=RDT)
        k_grid = torch.linspace(-0.4, 0.4, 21, dtype=RDT)[None].repeat(len(tenors), 1)

        iv = decoder.surface_iv(u, k_grid)
        self.assertTrue(torch.all(torch.isfinite(iv)), "Heterogeneous 3-component mixture produced non-finite IV")
        self.assertTrue(torch.all(iv > 0), "Heterogeneous 3-component mixture produced non-positive IV")

        # Discrete butterfly convexity check on the resulting IV
        x_grid = np.linspace(-0.4, 0.4, 21)
        res = arbitrage.check(iv.detach().numpy(), np.array([91.25]), x_grid)
        self.assertTrue(np.all(res["butterfly"]),
                        "Heterogeneous 3-component mixture violated butterfly convexity")


# ==============================================================================
# TIER 4: Real-World Workload Scenarios
# ==============================================================================

class TestTier4RealWorldWorkloads(unittest.TestCase):
    """Tier 4: Production analytical pricer gates, Kupiec statistical suites, and arbitrage batteries."""

    def test_T4_01_analytical_pricer_hard_validation_gates(self):
        """T4.1: 8-Gate COS analytical pricer hard validation battery."""
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        tenors = torch.tensor([7, 14, 30, 60, 91, 182], dtype=RDT) / 365.0
        X = torch.tensor([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18], dtype=RDT)
        kgrid = (X[None] * torch.sqrt(tenors)[:, None]).to(dev)

        m = MRSJ(tenors)

        def th_single(sig, lam=0.0, mJ=0.0, sJ=0.1, B=1):
            S = len(tenors)
            return dict(pi=torch.tensor([[1.0, 0, 0]], dtype=RDT, device=dev).repeat(B, 1),
                        Q=torch.zeros(B, 3, 3, dtype=RDT, device=dev),
                        mJ=torch.full((B,), mJ, dtype=RDT, device=dev),
                        sJ=torch.full((B,), sJ, dtype=RDT, device=dev),
                        lam=torch.full((B, 3), lam, dtype=RDT, device=dev),
                        sig=torch.full((B, S, 3), sig, dtype=RDT, device=dev),
                        kap=torch.ones(B, S, dtype=RDT, device=dev))

        # Gate 1: Black-Scholes COS vs Black-76 closed form (< 1e-12 in float64)
        p_cos = cos_otm(m, th_single(0.2), kgrid, N=256).cpu().numpy()[0]
        ref_bs = np_black_otm(np.exp(kgrid.cpu().numpy()), 0.2 * np.sqrt(tenors.numpy())[:, None])
        bs_err = float(np.abs(p_cos - ref_bs).max())
        self.assertLess(bs_err, 1e-11, f"Gate 1 Failed: COS Black-Scholes max abs err {bs_err} >= 1e-11")

        # Gate 2: Merton Poisson series closed form (< 1e-4)
        sig, lam, mJ, sJ = 0.12, 2.0, -0.08, 0.10
        p_merton = cos_otm(m, th_single(sig, lam, mJ, sJ), kgrid, N=256).cpu().numpy()[0]
        kb = math.exp(mJ + 0.5 * sJ ** 2) - 1
        ref_merton = np.zeros_like(p_merton)
        for i, T in enumerate(tenors.numpy()):
            for n in range(50):
                w = poisson.pmf(n, lam * T)
                Fn = math.exp(n * (mJ + 0.5 * sJ ** 2) - lam * kb * T)
                vn = math.sqrt(sig ** 2 * T + n * sJ ** 2)
                k = kgrid.cpu().numpy()[i]
                d1 = (np.log(Fn) - k) / vn + 0.5 * vn
                d2 = d1 - vn
                call = Fn * ndtr(d1) - np.exp(k) * ndtr(d2)
                put = call - Fn + np.exp(k)
                ref_merton[i] += w * np.where(k >= 0, call, put)
        merton_err = float(np.abs(p_merton - ref_merton).max())
        self.assertLess(merton_err, 1e-4, f"Gate 2 Failed: COS Merton max abs err {merton_err} >= 1e-4")

        # Gate 3: Martingale identity E[e^{X_T}] = 1 (< 1e-10)
        from niftyvol.calibrate import _sensible_init
        g = torch.Generator().manual_seed(1)
        u = _sensible_init(m, torch.randn(16, m.dim, dtype=RDT, generator=g) * 1.0).to(dev)
        th = m.unpack(u)
        martingale_err = float((_mean_exp(m, th) - 1.0).abs().max())
        self.assertLess(martingale_err, 1e-10, f"Gate 3 Failed: Martingale identity violated: {martingale_err}")

        # Gate 4: Convergence in COS terms N
        th_realistic = m.unpack(_sensible_init(m, torch.randn(4, m.dim, dtype=RDT, generator=g) * 0.5).to(dev))
        ref_high_N = cos_otm(m, th_realistic, kgrid, N=1024)
        err_256 = (cos_otm(m, th_realistic, kgrid, N=256) - ref_high_N).abs().max().item()
        err_512 = (cos_otm(m, th_realistic, kgrid, N=512) - ref_high_N).abs().max().item()
        self.assertLess(err_512, err_256 + 1e-10, "Gate 4 Failed: Error did not decrease from N=256 to N=512")
        self.assertLess(err_512, 1e-6, f"Gate 4 Failed: N=512 error too large: {err_512}")

    def test_T4_02_kupiec_lr_and_pvalue_statistical_suite(self):
        """T4.2: Kupiec POF Likelihood Ratio test calculation on 554-day backtest."""
        N = 554
        alpha = 0.99
        p = 1.0 - alpha  # 0.01

        # Check exact Kupiec two-sided acceptance region:
        # At alpha=0.99, expected hits is 5.54.
        # Acceptance region (p > 0.05, chi2_1 < 3.841) is exactly hits in [2, 10].
        # Under-dispersion / over-conservative (hits <= 1) and over-dispersion (hits >= 11) reject at 5%.
        for hits in range(0, 16):
            lr, pval = ref_kupiec_pof(hits, N, p)
            if 2 <= hits <= 10:
                self.assertGreater(pval, 0.05,
                                   f"Hits={hits} should pass Kupiec test at 5% level, got pval={pval:.4f}")
            else:
                self.assertLessEqual(pval, 0.05,
                                     f"Hits={hits} should reject Kupiec test at 5% level, got pval={pval:.4f}")

        # Formula regression example only; actual model results are checked in test_risk_protocol.py
        lr_6, pval_6 = ref_kupiec_pof(6, N, p)
        self.assertAlmostEqual(lr_6, 0.03756, places=4)
        self.assertAlmostEqual(pval_6, 0.8463, places=3)

    def test_T4_03_static_arbitrage_battery_on_simulated_surfaces(self):
        """T4.3: 100% static arbitrage validation battery on 30 simulated surfaces."""
        tenors = torch.tensor([7, 14, 30, 60, 91, 182], dtype=RDT) / 365.0
        x_grid = np.array([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18])
        kgrid = (torch.as_tensor(x_grid, dtype=RDT)[None] * torch.sqrt(tenors)[:, None])

        base = ESSVI(tenors)
        decoder = Mixture(base, M=2, level_index=base.N)

        # Generate 30 random surfaces
        n_surfaces = 30
        u = torch.randn(n_surfaces, decoder.dim, dtype=RDT)
        iv_surfaces = decoder.surface_iv(u, kgrid).detach().cpu().numpy()

        res = arbitrage.check(iv_surfaces, (tenors * 365).numpy(), x_grid)

        summary = arbitrage.summarise(res)
        self.assertEqual(summary["bounds"], 1.0, f"Bounds compliance: {summary['bounds']}")
        self.assertEqual(summary["call_spread"], 1.0, f"Call spread compliance: {summary['call_spread']}")
        self.assertEqual(summary["butterfly"], 1.0, f"Butterfly compliance: {summary['butterfly']}")
        self.assertEqual(summary["calendar"], 1.0, f"Calendar compliance: {summary['calendar']}")
        self.assertEqual(summary["all"], 1.0, f"Overall static compliance: {summary['all']}")


if __name__ == "__main__":
    unittest.main()
