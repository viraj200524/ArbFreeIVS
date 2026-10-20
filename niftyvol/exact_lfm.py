"""Exact latent flow matching: a surface VAE whose decoder is an arbitrage-free pricing map.

    surface --encoder--> z (6-d) --MLP--> u (unconstrained) --exact decoder--> surface
The exact decoder (global eSSVI, mixture of eSSVI, MRS-J, ...) maps every u to a surface free of static
arbitrage, so every decoded surface is valid by construction and no arbitrage penalty is needed. The
VAE is trained on reconstruction in surface space (as in latent flow matching), with an optional anchor
that keeps u close to the day's calibrated parameters (interpretability); flow matching then models the
distribution of latent codes. Survey direction D2: "a generative model whose decoder is a pricing engine".
"""
import torch
from torch import nn

from .generative import mlp, CFM, CausalHistoryEncoder

RDT = torch.float64


class ExactVAE(nn.Module):
    def __init__(self, decoder, k, n_nodes, u_mean, u_std, latent=6, hidden=(256, 128, 64), beta=0.01):
        """decoder: exact decoder with .dim and .surface_iv(u, k); k: (T, K) log-moneyness tensor;
        u_mean / u_std: statistics of calibrated parameters, used to scale the decoder MLP output."""
        super().__init__()
        self.decoder, self.k, self.latent, self.beta = decoder, k, latent, beta
        h = list(hidden)
        enc = []
        d = n_nodes
        for w in h:
            enc += [nn.Linear(d, w), nn.SiLU()]
            d = w
        self.enc = nn.Sequential(*enc, nn.Linear(d, 2 * latent))
        self.dec = mlp(latent, decoder.dim, h[0], 3)
        nn.init.zeros_(self.dec[-1].weight)
        nn.init.zeros_(self.dec[-1].bias)
        self.register_buffer("u_mean", torch.as_tensor(u_mean, dtype=torch.float32))
        self.register_buffer("u_std", torch.as_tensor(u_std, dtype=torch.float32))

    def encode(self, y):
        weight = self.enc[0].weight
        y = torch.as_tensor(y, dtype=weight.dtype, device=weight.device)
        mu, logv = self.enc(y).chunk(2, -1)
        return mu, logv.clamp(-12, 6)

    def to_params(self, z):
        weight = self.dec[0].weight
        z = torch.as_tensor(z, dtype=weight.dtype, device=weight.device)
        return (self.u_mean + self.u_std * self.dec(z)).double()

    def decode_iv(self, z):
        return self.decoder.surface_iv(self.to_params(z), self.k)          # (B, T, K) float64

    def loss(self, y_norm, iv_true, mask, ymu, ysd, u_anchor=None, anchor_w=0.0, beta=None):
        mu, logv = self.encode(y_norm)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        iv = self.decode_iv(z)
        err = torch.where(mask, (iv - iv_true) / ysd, torch.zeros_like(iv))
        rec = (err ** 2).sum((1, 2)).mean()
        kl = (-0.5 * (1 + logv - mu ** 2 - logv.exp()).sum(-1)).mean()
        loss = rec + (self.beta if beta is None else beta) * kl
        if anchor_w > 0 and u_anchor is not None:
            ua = (self.to_params(mu).float() - u_anchor) / self.u_std
            loss = loss + anchor_w * (ua ** 2).sum(-1).mean()
        return loss, rec.detach(), kl.detach()


class ExactLFM(nn.Module):
    """End-to-end Exact Latent Flow Matching with causal history conditioning.
    
    Decodes all generated latent scenarios through ExactVAE into guaranteed
    arbitrage-free surfaces on the continuum.
    """
    def __init__(self, vae: ExactVAE, latent_dim: int = 6, factor_dim: int = 4,
                 history_dim: int = 64, hidden: int = 256, depth: int = 4, use_history: bool = True):
        super().__init__()
        self.vae = vae
        self.latent_dim = latent_dim
        self.factor_dim = factor_dim
        self.history_dim = history_dim
        self.use_history = use_history
        
        static_dim = latent_dim + factor_dim
        if use_history:
            self.history_encoder = CausalHistoryEncoder(
                input_dim=static_dim, hidden_dim=history_dim, num_layers=2
            )
            cond_dim = static_dim + history_dim  # 10 + 64 = 74
        else:
            self.history_encoder = None
            cond_dim = static_dim                # 10
            
        # Target state: 1 (return) + latent_dim (latent increment delta_z)
        self.cfm = CFM(dim=1 + latent_dim, hidden=hidden, depth=depth, cond_dim=cond_dim)

    def encode_surface(self, y_norm: torch.Tensor) -> torch.Tensor:
        mu, _ = self.vae.encode(y_norm)
        return mu

    def decode_iv(self, z: torch.Tensor) -> torch.Tensor:
        return self.vae.decode_iv(z)

    def forward_loss(self, target_move: torch.Tensor, c_static: torch.Tensor,
                     H: torch.Tensor = None, noise: float = 0.0) -> torch.Tensor:
        """Computes flow matching velocity loss with optional condition noise."""
        if self.use_history and H is not None:
            h = self.history_encoder(H)
            c = torch.cat([c_static, h], dim=-1)
        else:
            c = c_static
            
        if noise > 0.0:
            c = c + noise * torch.randn_like(c)
        return self.cfm.loss(target_move, c=c)

    @torch.no_grad()
    def sample_scenarios(self, n_scen: int, z_curr: torch.Tensor, c_static: torch.Tensor,
                         H: torch.Tensor = None, dSz_std = None, steps: int = 32,
                         ret_scale: float = 0.01, device: str = "cpu"):
        """Generates 1-day ahead joint return and arbitrage-free surface scenarios."""
        if self.use_history and H is not None:
            h = self.history_encoder(H)
            c = torch.cat([c_static, h], dim=-1)
        else:
            c = c_static
            
        if c.shape[0] == 1 and n_scen > 1:
            c = c.repeat_interleave(n_scen, dim=0)
            
        raw_samples = self.cfm.sample(n_scen, c=c, steps=steps, device=device)
        ret_scen = raw_samples[:, 0].cpu().numpy() * ret_scale
        
        delta_z_norm = raw_samples[:, 1:]
        delta_z = dSz_std.inv(delta_z_norm) if dSz_std is not None else delta_z_norm
        z_scen = z_curr + delta_z
        
        iv_scen = self.vae.decode_iv(z_scen).cpu().numpy()
        return ret_scen, iv_scen
