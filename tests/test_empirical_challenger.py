"""Empirical Challenger Test Suite for Arbitrage-Free IVS deliverables.

This script tests:
1. Exact algebraic and numerical validity of the Durrleman condition g(k) >= 0 vs PyTorch autodiff d^2 C / dK^2.
2. The necessity of the squared derivative (w')^2 in the Durrleman formula (showing unsquared fails).
3. The Nelder-Mead counterexample proving linear combinations of total variance fail Durrleman convexity.
4. Mathematical soundness of the price-space mixture of martingales C_mix = sum pi_m C_m and BS inversion.
5. Calendar spread monotonicity preservation under price-space mixture.
6. Boundary and extreme stress conditions (deep OTM, extreme maturities, high/low vol, simplex boundaries).
"""

import math
import sys
import unittest
import torch

class Float64TestCase(unittest.TestCase):
    """Restore process state so discovery order cannot alter other models."""
    def setUp(self):
        self.previous_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float64)

    def tearDown(self):
        torch.set_default_dtype(self.previous_dtype)


def black_call(k: torch.Tensor, w: torch.Tensor, F: float = 1.0) -> torch.Tensor:
    """Black-Scholes call price with forward F=1, total variance w, log-moneyness k=ln(K/F)."""
    K = F * torch.exp(k)
    sqrt_w = torch.sqrt(torch.clamp(w, min=1e-12))
    d1 = -k / sqrt_w + 0.5 * sqrt_w
    d2 = d1 - sqrt_w
    phi1 = 0.5 * torch.erfc(-d1 / math.sqrt(2.0))
    phi2 = 0.5 * torch.erfc(-d2 / math.sqrt(2.0))
    return F * phi1 - K * phi2


def durrleman_g(k: torch.Tensor, w: torch.Tensor, wp: torch.Tensor, wpp: torch.Tensor, squared: bool = True) -> torch.Tensor:
    """Evaluates Durrleman function g(k).

    If squared=True:  -(wp^2 / 4) * (1/w + 1/4)
    If squared=False: -(wp / 4) * (1/w + 1/4)  (the bugged formula)
    """
    term1 = (1.0 - k * wp / (2.0 * w)) ** 2
    if squared:
        term2 = -(wp ** 2 / 4.0) * (1.0 / w + 0.25)
    else:
        term2 = -(wp / 4.0) * (1.0 / w + 0.25)
    term3 = wpp / 2.0
    return term1 + term2 + term3


def invert_bs_call(C: torch.Tensor, k: torch.Tensor, F: float = 1.0, iters: int = 100) -> torch.Tensor:
    """Bisection inversion of Black-Scholes call price to find total variance w."""
    lo = torch.full_like(C, 1e-8)
    hi = torch.full_like(C, 10.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        c_mid = black_call(k, mid, F)
        mask = c_mid < C
        lo = torch.where(mask, mid, lo)
        hi = torch.where(mask, hi, mid)
    return 0.5 * (lo + hi)


def essvi_total_var(k: torch.Tensor, theta: float, rho: float, phi: float) -> torch.Tensor:
    """Standard eSSVI total variance slice: w(k) = (theta / 2) * (1 + rho * phi * k + sqrt((phi * k + rho)^2 + (1 - rho^2)))."""
    term = torch.sqrt((phi * k + rho) ** 2 + (1.0 - rho ** 2))
    return (theta / 2.0) * (1.0 + rho * phi * k + term)


class TestEmpiricalChallenger(Float64TestCase):

    def test_01_durrleman_algebraic_identity_vs_autodiff(self):
        """Verify that d^2C/dK^2 == phi(d2)/(K*sqrt(w)) * g(k) to high precision across a grid."""
        configs = [
            (0.04, -0.7, 0.8),
            (0.10, -0.4, 0.5),
            (0.25, 0.0, 0.4),
            (0.15, 0.5, 0.6),
            (0.02, -0.85, 1.2),
        ]
        F = 1.0

        for theta, rho, phi in configs:
            k_vals = torch.linspace(-0.6, 0.6, 25)
            for k_scalar in k_vals:
                k_t = k_scalar.clone().detach().requires_grad_(True)
                K_t = F * torch.exp(k_t)

                # Compute w and derivatives w.r.t k
                w = essvi_total_var(k_t, theta, rho, phi)
                (wp,) = torch.autograd.grad(w, k_t, create_graph=True)
                (wpp,) = torch.autograd.grad(wp, k_t)

                # Theoretical Durrleman g(k) with squared derivative
                g_true = durrleman_g(k_t.detach(), w.detach(), wp.detach(), wpp.detach(), squared=True)

                # Direct price differentiation w.r.t strike K
                K_var = K_t.clone().detach().requires_grad_(True)
                k_from_K = torch.log(K_var / F)
                w_from_K = essvi_total_var(k_from_K, theta, rho, phi)
                C = black_call(k_from_K, w_from_K, F)

                (dC_dK,) = torch.autograd.grad(C, K_var, create_graph=True)
                (d2C_dK2,) = torch.autograd.grad(dC_dK, K_var)

                # Breeden-Litzenberger formula: d2C/dK2 = phi(d2) / (K * sqrt(w)) * g(k)
                sqrt_w = torch.sqrt(w.detach())
                d2 = -k_t.detach() / sqrt_w - 0.5 * sqrt_w
                phi_d2 = torch.exp(-0.5 * d2 ** 2) / math.sqrt(2.0 * math.pi)
                density_from_g = (phi_d2 / (K_t.detach() * sqrt_w)) * g_true

                diff = torch.abs(d2C_dK2 - density_from_g)
                rel_diff = diff / torch.clamp(d2C_dK2, min=1e-12)

                self.assertLess(
                    rel_diff.item(),
                    1e-6,
                    f"Autodiff d2C/dK2 does not match Durrleman formula! rel_diff={rel_diff.item()}",
                )

    def test_02_unsquared_durrleman_bug_fails_massively(self):
        """Demonstrates that omitting the square (w')^2 in the Durrleman formula causes massive errors."""
        theta, rho, phi = 0.08, -0.75, 0.9
        k_t = torch.tensor(-0.25, requires_grad=True)
        w = essvi_total_var(k_t, theta, rho, phi)
        (wp,) = torch.autograd.grad(w, k_t, create_graph=True)
        (wpp,) = torch.autograd.grad(wp, k_t)

        g_squared = durrleman_g(k_t.detach(), w.detach(), wp.detach(), wpp.detach(), squared=True)
        g_unsquared = durrleman_g(k_t.detach(), w.detach(), wp.detach(), wpp.detach(), squared=False)

        error = torch.abs(g_squared - g_unsquared)
        self.assertGreater(
            error.item(),
            0.01,
            f"Unsquared error should be significant but was {error.item()}",
        )

    def test_03_jensens_inequality_variance_mixture_counterexample(self):
        """Verify the exact Nelder-Mead counterexample proving variance linear combinations fail."""
        k = 1.0
        # Component A
        w_A = 0.0100
        wp_A = 0.2296
        wpp_A = -0.7162
        g_A = durrleman_g(torch.tensor(k), torch.tensor(w_A), torch.tensor(wp_A), torch.tensor(wpp_A), squared=True).item()

        # Component B
        w_B = 0.2994
        wp_B = 0.3632
        wpp_B = -0.0529
        g_B = durrleman_g(torch.tensor(k), torch.tensor(w_B), torch.tensor(wp_B), torch.tensor(wpp_B), squared=True).item()

        # Both components are strictly non-negative (arbitrage-free)
        self.assertGreater(g_A, 100.0, f"g_A should be > 100, got {g_A}")
        self.assertGreater(g_B, 0.005, f"g_B should be > 0, got {g_B}")

        # Direct linear combination in total variance space with pi = [0.5, 0.5]
        w_lin = 0.5 * w_A + 0.5 * w_B
        wp_lin = 0.5 * wp_A + 0.5 * wp_B
        wpp_lin = 0.5 * wpp_A + 0.5 * wpp_B
        g_lin = durrleman_g(torch.tensor(k), torch.tensor(w_lin), torch.tensor(wp_lin), torch.tensor(wpp_lin), squared=True).item()

        # Verify linear mixture violates butterfly convexity!
        self.assertLess(
            g_lin,
            -0.3,
            f"g_lin must be negative (< -0.3), got {g_lin}",
        )
        self.assertAlmostEqual(g_A, 108.1511, places=2)
        self.assertAlmostEqual(g_B, 0.00996, places=4)
        self.assertAlmostEqual(g_lin, -0.33797, places=4)

    def test_04_price_space_mixture_preserves_durrleman_convexity(self):
        """Verify that price-space mixture C_mix = sum pi_m C_m guarantees positive risk-neutral density via autodiff."""
        th1, r1, p1 = 0.06, -0.65, 0.8
        th2, r2, p2 = 0.16, -0.20, 0.4
        F = 1.0

        weights = [0.1, 0.3, 0.5, 0.7, 0.9]
        k_grid = torch.linspace(-0.8, 0.8, 25)

        for pi1 in weights:
            for k_val in k_grid:
                K = (F * torch.exp(k_val)).requires_grad_(True)
                k_from_K = torch.log(K / F)
                w1 = essvi_total_var(k_from_K, th1, r1, p1)
                w2 = essvi_total_var(k_from_K, th2, r2, p2)
                C1 = black_call(k_from_K, w1, F)
                C2 = black_call(k_from_K, w2, F)

                C_mix = pi1 * C1 + (1.0 - pi1) * C2

                (dC_dK,) = torch.autograd.grad(C_mix, K, create_graph=True)
                (d2C_dK2,) = torch.autograd.grad(dC_dK, K)

                self.assertGreaterEqual(
                    d2C_dK2.item(),
                    0.0,
                    f"Price mixture violated butterfly convexity at k={k_val.item()}, pi1={pi1}",
                )

                # Invert to w_mix and verify positivity
                w_mix = invert_bs_call(C_mix.detach().unsqueeze(0), k_val.unsqueeze(0), F)
                self.assertGreater(w_mix.item(), 0.0, "Inverted w_mix must be strictly positive")

    def test_05_price_space_mixture_calendar_spread_monotonicity(self):
        """Verify that price-space mixture strictly preserves calendar spread monotonicity."""
        tenors = torch.tensor([7.0, 30.0, 91.0, 182.0]) / 365.0
        atm_vols = [0.18, 0.20, 0.22, 0.24]
        thetas_1 = [v ** 2 * float(t) for v, t in zip(atm_vols, tenors)]
        thetas_2 = [(v + 0.05) ** 2 * float(t) for v, t in zip(atm_vols, tenors)]

        rho1, phi1 = -0.5, 0.7
        rho2, phi2 = -0.3, 0.4
        F = 1.0

        k_grid = torch.linspace(-0.5, 0.5, 21)
        pi = torch.tensor([0.4, 0.6])

        w_mix_tenors = []
        for s in range(len(tenors)):
            w1 = essvi_total_var(k_grid, thetas_1[s], rho1, phi1)
            w2 = essvi_total_var(k_grid, thetas_2[s], rho2, phi2)

            C1 = black_call(k_grid, w1, F)
            C2 = black_call(k_grid, w2, F)

            C_mix = pi[0] * C1 + pi[1] * C2
            w_mix = invert_bs_call(C_mix, k_grid, F)
            w_mix_tenors.append(w_mix)

        w_mix_all = torch.stack(w_mix_tenors, dim=0)

        # Check non-decreasing across tenors
        calendar_diffs = w_mix_all[1:] - w_mix_all[:-1]
        min_diff = calendar_diffs.min().item()

        self.assertGreaterEqual(
            min_diff,
            -1e-8,
            f"Calendar monotonicity violated in price mixture! min_diff={min_diff}",
        )

    def test_06_edge_case_and_boundary_conditions(self):
        """Stress-test extreme boundary conditions: near-zero tau, extreme strikes, simplex vertices."""
        F = 1.0
        th1, r1, p1 = 0.05, -0.6, 0.7
        th2, r2, p2 = 0.15, -0.2, 0.5
        k = torch.tensor([0.0])

        w1 = essvi_total_var(k, th1, r1, p1)
        w2 = essvi_total_var(k, th2, r2, p2)
        C1 = black_call(k, w1, F)
        C2 = black_call(k, w2, F)

        # Simplex vertex 1: pi = [1, 0]
        C_mix_1 = 1.0 * C1 + 0.0 * C2
        w_mix_1 = invert_bs_call(C_mix_1, k, F)
        self.assertAlmostEqual(w_mix_1.item(), w1.item(), places=5)

        # Simplex vertex 2: pi = [0, 1]
        C_mix_2 = 0.0 * C1 + 1.0 * C2
        w_mix_2 = invert_bs_call(C_mix_2, k, F)
        self.assertAlmostEqual(w_mix_2.item(), w2.item(), places=5)

        # Extreme deep OTM strikes
        k_extreme = torch.tensor([-2.0, 2.0])
        w1_ext = essvi_total_var(k_extreme, th1, r1, p1)
        w2_ext = essvi_total_var(k_extreme, th2, r2, p2)
        C1_ext = black_call(k_extreme, w1_ext, F)
        C2_ext = black_call(k_extreme, w2_ext, F)
        C_mix_ext = 0.5 * C1_ext + 0.5 * C2_ext
        w_mix_ext = invert_bs_call(C_mix_ext, k_extreme, F)
        self.assertTrue(torch.all(w_mix_ext > 0.0))
        self.assertTrue(torch.all(torch.isfinite(w_mix_ext)))


if __name__ == "__main__":
    unittest.main()
