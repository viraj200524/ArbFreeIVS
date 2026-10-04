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

from .generative import mlp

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
        mu, logv = self.enc(y).chunk(2, -1)
        return mu, logv.clamp(-12, 6)

    def to_params(self, z):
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
