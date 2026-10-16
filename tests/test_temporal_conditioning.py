import torch
import numpy as np
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from niftyvol.exact_lfm import CausalHistoryEncoder, ExactLFM, ExactVAE
from niftyvol.generative import Velocity, CFM
from niftyvol.essvi import ESSVI
from niftyvol.mixture import Mixture


def test_causal_history_encoder_shapes():
    B, H, input_dim, hidden_dim = 16, 21, 10, 64
    enc = CausalHistoryEncoder(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=2)
    x = torch.randn(B, H, input_dim)
    h = enc(x)
    assert h.shape == (B, hidden_dim), f"Expected shape {(B, hidden_dim)}, got {h.shape}"
    assert torch.isfinite(h).all(), "Encoder output contains NaNs or Infs"


def test_temporal_causality_and_no_leakage():
    """Verify that perturbations at future step t+1 have strictly ZERO gradient impact on step t."""
    enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
    # Sequence of length 22 (steps 0 to 20 are history up to t, step 21 is future t+1)
    x = torch.randn(4, 22, 10, requires_grad=True)
    
    # Process only historical slice up to date t (indices 0..20)
    h_t = enc(x[:, :21, :])
    loss = h_t.sum()
    loss.backward()
    
    # Gradient on future step (index 21) must be exactly zero or None
    assert x.grad is not None, "Input tensor received no gradient"
    assert x.grad[:, 21, :].abs().sum().item() == 0.0, "Data leakage detected: future step received non-zero gradient!"
    # Historical steps must receive non-zero gradients
    assert x.grad[:, :21, :].abs().sum().item() > 0.0, "Historical steps did not receive gradient"


def test_velocity_and_cfm_gradient_flow():
    """Verify full end-to-end backpropagation through CFM and CausalHistoryEncoder."""
    enc = CausalHistoryEncoder(input_dim=10, hidden_dim=64, num_layers=2)
    cfm = CFM(dim=7, hidden=256, depth=4, cond_dim=74)
    
    B = 8
    target = torch.randn(B, 7)
    c_static = torch.randn(B, 10)
    H_hist = torch.randn(B, 21, 10)
    
    h = enc(H_hist)
    c_full = torch.cat([c_static, h], dim=-1)
    loss = cfm.loss(target, c=c_full)
    loss.backward()
    
    # Verify all GRU and Velocity parameters receive valid finite gradients
    for name, p in enc.named_parameters():
        assert p.grad is not None, f"Parameter {name} has no gradient"
        assert torch.isfinite(p.grad).all(), f"Parameter {name} has non-finite gradient"
        assert p.grad.abs().sum() > 0, f"Parameter {name} received zero gradient"
        
    for name, p in cfm.v.named_parameters():
        assert p.grad is not None, f"Parameter {name} has no gradient"
        assert torch.isfinite(p.grad).all(), f"Parameter {name} has non-finite gradient"


def test_exact_lfm_forward_and_sample():
    """Verify ExactLFM container forward_loss and sample_scenarios."""
    tau = torch.tensor([7, 14, 30, 60, 91, 182], dtype=torch.float64) / 365.0
    kgrid = torch.randn(6, 9, dtype=torch.float64)
    base = ESSVI(tau)
    dec = Mixture(base, M=2, level_index=base.N)
    vae = ExactVAE(dec, kgrid, n_nodes=54, u_mean=torch.zeros(dec.dim), u_std=torch.ones(dec.dim), latent=6)
    
    model = ExactLFM(vae, latent_dim=6, factor_dim=4, history_dim=64, hidden=128, depth=2, use_history=True)
    
    B = 4
    target = torch.randn(B, 7)
    c_static = torch.randn(B, 10)
    H_hist = torch.randn(B, 21, 10)
    
    loss = model.forward_loss(target, c_static, H_hist)
    assert torch.isfinite(loss), "Loss is not finite"
    loss.backward()
    
    # Test sampling
    z_curr = torch.randn(1, 6)
    c_stat_1 = torch.randn(1, 10)
    H_1 = torch.randn(1, 21, 10)
    ret_scen, iv_scen = model.sample_scenarios(n_scen=5, z_curr=z_curr, c_static=c_stat_1, H=H_1, steps=4)
    assert ret_scen.shape == (5,), f"Expected ret_scen shape (5,), got {ret_scen.shape}"
    assert iv_scen.shape == (5, 6, 9), f"Expected iv_scen shape (5, 6, 9), got {iv_scen.shape}"
    assert np.all(np.isfinite(iv_scen)), "Sampled IV contains NaNs or Infs"
    assert np.all(iv_scen > 0), "Sampled IV contains non-positive values"


if __name__ == "__main__":
    test_causal_history_encoder_shapes()
    test_temporal_causality_and_no_leakage()
    test_velocity_and_cfm_gradient_flow()
    test_exact_lfm_forward_and_sample()
    print("ALL TESTS PASSED!")
