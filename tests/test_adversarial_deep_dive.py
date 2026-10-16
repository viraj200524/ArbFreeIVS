"""Deep-dive adversarial verification of inversion accuracy, directional extremes, and Durrleman g(k)."""

import math
import sys
import numpy as np
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from niftyvol.essvi import ESSVI
from niftyvol.mixture import Mixture
from niftyvol.exact_lfm import ExactVAE
from niftyvol import arbitrage
from niftyvol.models import black_otm_t, implied_vol_t

def main():
    print("=" * 70)
    print("DEEP-DIVE ADVERSARIAL ORACLE: AXIS EXTREMES & RE-PRICING PRECISION")
    print("=" * 70)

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

    # 1. Axis-aligned extreme searches (+/- 3.0, +/- 4.0, +/- 5.0 along each of 6 axes)
    print("\n--- 1. Latent Axis-Aligned Extreme Scenarios ---")
    axis_results = []
    for axis in range(6):
        for sign in [-1.0, 1.0]:
            for mag in [3.0, 4.0, 5.0]:
                z_vec = torch.zeros(1, 6)
                z_vec[0, axis] = sign * mag
                with torch.no_grad():
                    iv = vae.decode_iv(z_vec).cpu().numpy()
                res = arbitrage.check(iv, tenor_days, x_grid)
                summary = arbitrage.summarise(res)
                assert summary["all"] == 1.0, f"Axis extreme failure at axis={axis}, sign={sign}, mag={mag}"
                axis_results.append((axis, sign * mag, summary["all"], float(np.min(iv)), float(np.max(iv))))
    print(f"Tested {len(axis_results)} axis-aligned extreme vectors (mag up to 5.0): 100% compliant!")

    # 2. Re-pricing error: C_BS(decode_iv(z)) vs C_mix
    print("\n--- 2. Inversion Precision: Black-Scholes Re-pricing Error ---")
    z_test = 3.0 * torch.randn(100, 6)
    with torch.no_grad():
        u = vae.to_params(z_test)
        us, w = decoder.components(u)
        tau = tenors.to(u)
        sq = torch.sqrt(tau)[None, :, None]
        kk = kgrid.to(u)[None].expand(u.shape[0], -1, -1)
        price_target = 0.0
        for m, um in enumerate(us):
            ivm = decoder.base.surface_iv(um, kgrid)
            price_target = price_target + w[:, m, None, None] * black_otm_t(kk, ivm * sq)
        price_target = torch.clamp(price_target, min=1e-14)
        iv_inv = implied_vol_t(price_target, kk, tau[None].expand(u.shape[0], -1))
        # Re-price using inverted IV
        price_recomputed = black_otm_t(kk, iv_inv * sq)
        abs_err = torch.abs(price_recomputed - price_target)
        max_abs_err = abs_err.max().item()
        mean_abs_err = abs_err.mean().item()

    print(f"Re-pricing absolute error on 100 extreme surfaces (z ~ N(0, 3^2)):")
    print(f"  Max absolute error:  {max_abs_err:.2e}")
    print(f"  Mean absolute error: {mean_abs_err:.2e}")
    assert max_abs_err < 1e-6, f"Re-pricing error too large: {max_abs_err}"

    # 3. Component Durrleman g(k) check
    print("\n--- 3. Analytical Durrleman g(k) on Decoded Components ---")
    # For each component, check Gatheral-Jacquier condition:
    # 4(1 + |rho|) - theta*psi*(1 + |rho|) >= 0
    with torch.no_grad():
        for m, um in enumerate(us):
            th = decoder.base.unpack(um)
            theta = th["theta"]  # (B, N)
            rho = th["rho"]      # (B, N)
            psi = th["psi"]      # (B, N)
            # Gatheral-Jacquier condition for eSSVI butterfly arbitrage freedom:
            # psi <= min(4 / (1 + |rho|), sqrt(4*theta / (1 + |rho|)))
            bound1 = 4.0 / (1.0 + torch.abs(rho))
            bound2 = torch.sqrt(4.0 * theta / (1.0 + torch.abs(rho)))
            diff1 = bound1 - psi
            diff2 = bound2 - psi
            min_diff1 = diff1.min().item()
            min_diff2 = diff2.min().item()
            print(f"  Component {m}: min(4/(1+|rho|) - psi) = {min_diff1:.6f}, min(sqrt(4*theta/(1+|rho|)) - psi) = {min_diff2:.6f}")
            assert min_diff1 >= -1e-7, f"Durrleman bound 1 violated in component {m}!"
            assert min_diff2 >= -1e-7, f"Durrleman bound 2 violated in component {m}!"

    print("\n" + "=" * 70)
    print("ALL DEEP-DIVE TESTS COMPLETED AND VERIFIED!")
    print("=" * 70)

if __name__ == "__main__":
    main()
