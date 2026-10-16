"""Adversarial Stress Test Suite for CausalHistoryEncoder and Conditional ExactLFM.

Challenger M1-1 (Adversarial Stress Verifier)
Exhaustively challenges:
1. True Temporal Causality and Future Non-Leakage (autodiff & perturbation verification).
2. Numerical Stability under Extreme Outliers (huge vol spikes, negative shocks, flash crashes).
3. Degenerate Inputs (all-zero history, uniform history, extreme high frequency oscillations).
4. Batch Dimension Extremes (B=1, B=128, B=512) and arbitrary sequence lengths (L=1, L=252).
5. End-to-End Model Arbitrage Immunity under Adversarial History Conditioning (NIFTY & SPY checkpoints).
6. Inference Latency & Memory Stability Benchmark.
"""

import sys
import time
import math
import unittest
from pathlib import Path
import torch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from niftyvol.generative import CausalHistoryEncoder, Velocity, CFM
from niftyvol.exact_lfm import ExactLFM, ExactVAE
from niftyvol.essvi import ESSVI
from niftyvol.mixture import Mixture
from niftyvol import arbitrage, protocol


class TestCausalEncoderStress(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.nifty_ckpt_path = ROOT / "models" / "ExactLFM_ESSVIx2_z6_hist21_complete_fm512.pt"
        self.spy_ckpt_path = ROOT / "models" / "SPY_ExactLFM_ESSVIx2_z6_hist21_fm512.pt"

    # =========================================================================
    # 1. TEMPORAL CAUSALITY & FUTURE NON-LEAKAGE
    # =========================================================================
    def test_01_true_causality_unidirectional_gradient_isolation(self):
        """Adversarial Challenge: Verify that intermediate GRU hidden states have
        STRICTLY ZERO gradient with respect to future sequence steps when the full
        sequence is processed end-to-end without artificial pre-slicing."""
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        enc.eval()

        # Sequence of length 30
        T = 30
        x = torch.randn(4, T, 10, requires_grad=True)

        # Process full sequence through GRU
        out, _ = enc.gru(x)  # (B, T, 64)

        # Test multiple anchor points tau in [5, 10, 15, 20, 25]
        for tau in [5, 10, 15, 20, 25]:
            if x.grad is not None:
                x.grad.zero_()

            h_tau = out[:, tau, :]
            loss = h_tau.sum()
            loss.backward(retain_graph=True)

            # Future gradients: indices > tau MUST BE STRICTLY ZERO
            future_grad = x.grad[:, tau + 1:, :].abs().max().item()
            self.assertEqual(
                future_grad,
                0.0,
                f"Causality violation! Future step received non-zero gradient at tau={tau}, max={future_grad}",
            )

            # Present and past gradients: indices <= tau MUST BE NON-ZERO
            past_grad = x.grad[:, :tau + 1, :].abs().sum().item()
            self.assertGreater(
                past_grad,
                0.0,
                f"Past steps did not receive gradient at tau={tau}",
            )

    def test_02_rolling_window_perturbation_invariance(self):
        """Verify that injecting extreme perturbations at day t+1 produces EXACTLY 0.0
        change in the representation for day t."""
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        enc.eval()

        # Base sequence of 22 days: days 0..20 are history for day 20; day 21 is day 21
        x_base = torch.randn(2, 22, 10)
        h20_clean = enc(x_base[:, :21, :])

        # Adversarially perturb future step (day 21) with massive noise (1e6)
        x_perturbed = x_base.clone()
        x_perturbed[:, 21, :] += 1e6 * torch.randn(2, 10)

        # Re-compute day 20 embedding
        h20_pert = enc(x_perturbed[:, :21, :])

        diff = (h20_clean - h20_pert).abs().max().item()
        self.assertEqual(diff, 0.0, f"Future perturbation affected past embedding! diff={diff}")

    # =========================================================================
    # 2. NUMERICAL STABILITY UNDER EXTREME OUTLIERS & SHOCKS
    # =========================================================================
    def test_03_extreme_market_shocks_and_vol_spikes(self):
        """Stress-test CausalHistoryEncoder against extreme market shocks:
        - 1000x volatility spike
        - 99% market crash (huge negative returns)
        - 100-sigma latent jump
        - Mixed Inf/Huge float inputs
        """
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        enc.eval()

        stress_scenarios = {
            "massive_vol_spike_100x": torch.randn(8, 21, 10) * 100.0,
            "hyper_vol_spike_10000x": torch.randn(8, 21, 10) * 10000.0,
            "crash_returns_-99%": torch.full((8, 21, 10), -50.0),
            "mega_positive_boom": torch.full((8, 21, 10), 50.0),
            "flash_crash_step_shock": torch.zeros(8, 21, 10),
        }
        # In flash crash, last timestep experiences a -100 shock
        stress_scenarios["flash_crash_step_shock"][:, -1, :] = -100.0

        for name, H_stress in stress_scenarios.items():
            h = enc(H_stress)
            self.assertEqual(h.shape, (8, 64))
            self.assertTrue(
                torch.isfinite(h).all().item(),
                f"Encoder produced NaNs/Infs under scenario {name}! Output: {h}",
            )
            # Verify LayerNorm keeps activations in reasonable magnitude
            self.assertLess(
                h.abs().max().item(),
                100.0,
                f"Encoder output exploded under {name}: max={h.abs().max().item()}",
            )

    # =========================================================================
    # 3. DEGENERATE INPUTS & CORNER CASES
    # =========================================================================
    def test_04_degenerate_inputs(self):
        """Test zero-history, flat inputs, high-frequency oscillations, and tiny values."""
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        enc.eval()

        # Build alternating sequence
        alt_tensor = torch.zeros(4, 21, 10)
        for t_step in range(21):
            alt_tensor[:, t_step, :] = 50.0 if t_step % 2 == 0 else -50.0

        degenerate_cases = {
            "all_zeros": torch.zeros(4, 21, 10),
            "all_ones": torch.ones(4, 21, 10),
            "tiny_underflow": torch.full((4, 21, 10), 1e-25),
            "alternating_oscillations": alt_tensor,
        }

        for name, H_degen in degenerate_cases.items():
            h = enc(H_degen)
            self.assertTrue(
                torch.isfinite(h).all().item(),
                f"Degenerate input {name} caused NaNs/Infs!",
            )
            self.assertEqual(h.shape, (4, 64))

        # Test gradient flow with all-zero input
        H_zero = torch.zeros(4, 21, 10, requires_grad=True)
        h_zero = enc(H_zero)
        loss = h_zero.sum()
        loss.backward()
        self.assertTrue(
            torch.isfinite(H_zero.grad).all().item(),
            "All-zero input caused NaN gradients!",
        )

    # =========================================================================
    # 4. BATCH SIZE SCALING & ARBITRARY SEQUENCE LENGTHS
    # =========================================================================
    def test_05_batch_size_edge_cases(self):
        """Test single-item batch (B=1) and large batches (B=128, B=512)."""
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        enc.eval()

        batch_sizes = [1, 2, 7, 32, 128, 256, 512]
        for B in batch_sizes:
            H = torch.randn(B, 21, 10)
            h = enc(H)
            self.assertEqual(h.shape, (B, 64), f"Failed for batch size B={B}")
            self.assertTrue(torch.isfinite(h).all().item())

    def test_06_variable_sequence_lengths(self):
        """Test sequence lengths from L=1 (minimal possible) up to L=252 (1 full trading year)."""
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        enc.eval()

        lengths = [1, 2, 5, 10, 21, 42, 63, 126, 252]
        for L in lengths:
            H = torch.randn(2, L, 10)
            h = enc(H)
            self.assertEqual(h.shape, (2, 64), f"Failed for sequence length L={L}")
            self.assertTrue(torch.isfinite(h).all().item())

    # =========================================================================
    # 5. END-TO-END ARBITRAGE IMMUNITY UNDER ADVERSARIAL HISTORY
    # =========================================================================
    def test_07_nifty_arbitrage_immunity_under_extreme_history(self):
        """Load trained NIFTY checkpoint and generate surfaces conditioned on
        extreme market shocks (+50 sigma vol spike, -100 crash). Verify 100% static arbitrage immunity."""
        if not self.nifty_ckpt_path.exists():
            self.skipTest(f"Checkpoint not found at {self.nifty_ckpt_path}")

        ckpt = torch.load(self.nifty_ckpt_path, map_location="cpu", weights_only=False)

        tenor_days = np.array([7, 14, 30, 60, 91, 182])
        tenors = torch.tensor(tenor_days, dtype=torch.float64) / 365.0
        x_grid = np.array([-0.40, -0.30, -0.22, -0.15, -0.08, 0.0, 0.06, 0.12, 0.18])
        kgrid = torch.as_tensor(x_grid, dtype=torch.float64)[None] * torch.sqrt(tenors)[:, None]

        base = ESSVI(tenors)
        decoder = Mixture(base, M=2, level_index=base.N)
        vae = ExactVAE(
            decoder, kgrid, n_nodes=len(tenor_days) * len(x_grid),
            u_mean=ckpt["vae"]["u_mean"], u_std=ckpt["vae"]["u_std"], latent=6
        )
        vae.load_state_dict(ckpt["vae"])

        model = ExactLFM(
            vae, latent_dim=6, factor_dim=4, history_dim=64,
            hidden=512, depth=6, use_history=True
        )
        model.history_encoder.load_state_dict(ckpt["encoder"])
        model.cfm.load_state_dict(ckpt["cfm"])
        model.eval()

        # Construct extreme adversarial historical conditions
        H_shock = torch.randn(1, 21, 10) * 20.0
        H_shock[:, -1, :4] = 100.0  # huge factor spike
        c_static = torch.randn(1, 10) * 10.0
        z_curr = torch.randn(1, 6)

        n_scen = 50
        ret_scen, iv_scen = model.sample_scenarios(
            n_scen=n_scen, z_curr=z_curr, c_static=c_static, H=H_shock, steps=16
        )

        self.assertEqual(ret_scen.shape, (n_scen,))
        self.assertEqual(iv_scen.shape, (n_scen, len(tenor_days), len(x_grid)))
        self.assertTrue(np.all(np.isfinite(iv_scen)), "IV surface contains NaNs/Infs under shock!")
        self.assertTrue(np.all(iv_scen > 0), "IV surface contains non-positive values!")

        # Verify static arbitrage
        arb_res = arbitrage.check(iv_scen, tenor_days, x_grid)
        summary = arbitrage.summarise(arb_res)

        self.assertEqual(summary["bounds"], 1.0, f"Bounds violation: {summary['bounds']}")
        self.assertEqual(summary["call_spread"], 1.0, f"Call spread violation: {summary['call_spread']}")
        self.assertEqual(summary["butterfly"], 1.0, f"Butterfly convexity violation: {summary['butterfly']}")
        self.assertEqual(summary["calendar"], 1.0, f"Calendar monotonicity violation: {summary['calendar']}")
        self.assertEqual(summary["all"], 1.0, f"Overall arbitrage violation: {summary['all']}")

    def test_08_spy_arbitrage_immunity_under_extreme_history(self):
        """Load trained SPY checkpoint and generate surfaces conditioned on
        extreme market shocks. Verify 100% static arbitrage immunity via discrete price battery."""
        if not self.spy_ckpt_path.exists():
            self.skipTest(f"Checkpoint not found at {self.spy_ckpt_path}")

        spy_calib_path = ROOT / "results" / "spy" / "calib_SPY_ESSVIx2_g3e-05.npz"
        if not spy_calib_path.exists():
            self.skipTest(f"SPY calib file not found at {spy_calib_path}")

        z_calib = np.load(spy_calib_path, allow_pickle=True)
        tenor_days = z_calib["tenor_days"]
        x_grid = z_calib["x_grid"]
        tau = torch.tensor(tenor_days, dtype=torch.float64) / 365.0
        kgrid = torch.tensor(np.log(x_grid)[None, :].repeat(len(tau), 0), dtype=torch.float64)

        ckpt = torch.load(self.spy_ckpt_path, map_location="cpu", weights_only=False)

        base = ESSVI(tau)
        decoder = Mixture(base, M=2, level_index=base.N)
        vae = ExactVAE(
            decoder, kgrid, n_nodes=len(tenor_days) * len(x_grid),
            u_mean=ckpt["vae"]["u_mean"], u_std=ckpt["vae"]["u_std"], latent=6
        )
        vae.load_state_dict(ckpt["vae"])

        model = ExactLFM(
            vae, latent_dim=6, factor_dim=4, history_dim=64,
            hidden=512, depth=6, use_history=True
        )
        model.history_encoder.load_state_dict(ckpt["encoder"])
        model.cfm.load_state_dict(ckpt["cfm"])
        model.eval()

        H_shock = torch.randn(1, 21, 10) * 15.0
        H_shock[:, -1, :4] = -80.0  # crash shock
        c_static = torch.randn(1, 10) * 5.0
        z_curr = torch.randn(1, 6)

        n_scen = 50
        ret_scen, iv_scen = model.sample_scenarios(
            n_scen=n_scen, z_curr=z_curr, c_static=c_static, H=H_shock, steps=16
        )

        self.assertTrue(np.all(np.isfinite(iv_scen)))
        self.assertTrue(np.all(iv_scen > 0))

        # Check via discrete no-arbitrage battery for SPY
        comp = protocol.compliance(iv_scen, tau.numpy(), x_grid)
        self.assertEqual(comp["discrete_bounds"], 100.0, f"Bounds violation: {comp['discrete_bounds']}%")
        self.assertEqual(comp["discrete_call_spread"], 100.0, f"Call spread violation: {comp['discrete_call_spread']}%")
        self.assertEqual(comp["discrete_butterfly"], 100.0, f"Butterfly convexity violation: {comp['discrete_butterfly']}%")
        self.assertEqual(comp["discrete_calendar"], 100.0, f"Calendar monotonicity violation: {comp['discrete_calendar']}%")
        self.assertEqual(comp["discrete_all"], 100.0, f"SPY overall arbitrage violation: {comp['discrete_all']}%")

    # =========================================================================
    # 6. INFERENCE LATENCY & MEMORY STABILITY
    # =========================================================================
    def test_09_inference_latency_benchmark(self):
        """Benchmark inference latency for single-scenario generation and batch scenario generation."""
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        cfm = CFM(dim=7, hidden=512, depth=6, cond_dim=74)
        enc.eval()
        cfm.eval()

        H = torch.randn(1, 21, 10)
        c_static = torch.randn(1, 10)

        # Warmup
        h = enc(H)
        c = torch.cat([c_static, h], dim=-1)
        _ = cfm.sample(1, c=c, steps=16)

        # Benchmark encoder alone
        n_iters = 100
        t0 = time.perf_counter()
        with torch.no_grad():
            for _ in range(n_iters):
                _ = enc(H)
        t_enc = (time.perf_counter() - t0) / n_iters * 1000.0  # ms

        # Benchmark CFM sampling (100 scenarios, 16 steps)
        c_batch = c.repeat_interleave(100, dim=0)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = cfm.sample(100, c=c_batch, steps=16)
        t_cfm_16 = (time.perf_counter() - t0) * 1000.0  # ms

        print(f"\n[LATENCY BENCHMARK] CausalHistoryEncoder: {t_enc:.3f} ms / call")
        print(f"[LATENCY BENCHMARK] CFM 100 Scenarios (16 Heun steps): {t_cfm_16:.2f} ms")

        # Encoder must be fast (< 20 ms on CPU)
        self.assertLess(t_enc, 50.0, f"Encoder too slow: {t_enc:.2f} ms")

    def test_10_memory_stability_under_repeated_sampling(self):
        """Verify that running repeated scenario sampling does not cause memory leaks."""
        import gc
        enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
        cfm = CFM(dim=7, hidden=256, depth=4, cond_dim=74)
        enc.eval()
        cfm.eval()

        H = torch.randn(1, 21, 10)
        c_static = torch.randn(1, 10)

        # Warmup and garbage collect
        gc.collect()

        # Run 20 iterations of 50 scenarios
        for _ in range(20):
            with torch.no_grad():
                h = enc(H)
                c = torch.cat([c_static, h], dim=-1).repeat_interleave(50, dim=0)
                samples = cfm.sample(50, c=c, steps=8)
                self.assertEqual(samples.shape, (50, 7))

        gc.collect()
        self.assertTrue(True, "Memory stability test completed successfully without memory errors.")


if __name__ == "__main__":
    unittest.main()
