"""Generators and the evaluation metric of the base paper, Ning, Jaimungal, Zhang & Bergeron (2023),
"Arbitrage-free implied volatility surface generation with variational autoencoders", SIAM J. Financial
Math. 14(4), re-implemented for a like-for-like comparison on NIFTY and SPY.

  BetaVAE      Sec. 4.2 / 5.3: beta-VAE over calibrated SDE parameters (or over the IV grid for the
               IV-VAE benchmark); four fully connected hidden layers of 64, 128, 256 and 512 units in the
               encoder and in the decoder, AdamW at a fixed learning rate of 1e-3, batches of 200 days,
               2,000 epochs. cond_dim > 0 gives the CVAE of Sec. 4.4 (conditioning on VIX, Sec. 5.7).
  posterior_sample  Sec. 4.3: latent draws from the approximate posterior of randomly chosen training
               days, z ~ N(mu(x_i), sigma(x_i)), instead of from the prior.
  PCAKDE       Sec. 5.4 benchmark: PCA of the standardised parameters, Gaussian KDE in the first k
               components with the bandwidth chosen by 20-fold cross-validated log-likelihood.
  w1_exact     Sec. 5.5 'Wasserstein metric': 1-Wasserstein distance between the multivariate
               distributions of grid IVs (generated vs held-out test surfaces), computed exactly as an
               optimal assignment between equal-size samples.

Unspecified details (activation, KL warm-up) follow this repository's defaults and are documented in
the paper. numpy / torch / scipy.optimize only (scipy.stats is blocked on the development machine).
"""
import math

import numpy as np
import torch
from torch import nn
from scipy.optimize import linear_sum_assignment

NING_BETAS = (0.01, 0.1, 1.0, 10.0)          # Table 3
NING_LATENTS = (3, 5, 10, 15)                # Table 3
NING_HIDDEN = (64, 128, 256, 512)            # Sec. 5.3


def _mlp(i, o, widths):
    layers, d = [], i
    for w in widths:
        layers += [nn.Linear(d, w), nn.SiLU()]
        d = w
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class BetaVAE(nn.Module):
    def __init__(self, dim, latent, beta, cond_dim=0, widths=NING_HIDDEN):
        super().__init__()
        self.dim, self.latent, self.beta, self.cond_dim = dim, latent, beta, cond_dim
        self.enc = _mlp(dim + cond_dim, 2 * latent, widths)
        self.dec = _mlp(latent + cond_dim, dim, widths)

    def encode(self, x, c=None):
        mu, logv = self.enc(x if c is None else torch.cat([x, c], -1)).chunk(2, -1)
        return mu, logv.clamp(-12, 6)

    def decode(self, z, c=None):
        return self.dec(z if c is None else torch.cat([z, c], -1))

    def loss(self, x, c=None, beta=None):
        mu, logv = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logv)
        rec = ((self.decode(z, c) - x) ** 2).sum(-1).mean()
        kl = (-0.5 * (1 + logv - mu ** 2 - logv.exp()).sum(-1)).mean()
        return rec + (self.beta if beta is None else beta) * kl, rec, kl


def train_beta_vae(X, latent, beta, C=None, epochs=2000, batch=200, lr=1e-3, seed=0, warmup=0.1, log=None):
    """X (n, D) standardised float32 tensor on the target device; C (n, c) conditioning or None.
    One epoch = ceil(n / batch) random batches. Linear KL warm-up over the first `warmup` of training."""
    torch.manual_seed(seed)
    dev = X.device
    vae = BetaVAE(X.shape[1], latent, beta, cond_dim=0 if C is None else C.shape[1]).to(dev)
    opt = torch.optim.AdamW(vae.parameters(), lr=lr)
    steps = epochs * math.ceil(X.shape[0] / batch)
    hist = []
    for it in range(steps):
        i = torch.randint(0, X.shape[0], (min(batch, X.shape[0]),), device=dev)
        b = beta * min(1.0, (it + 1) / max(1.0, warmup * steps))
        loss, rec, kl = vae.loss(X[i], None if C is None else C[i], beta=b)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if it % max(1, steps // 10) == 0 or it == steps - 1:
            hist.append((it, float(rec.detach()), float(kl.detach())))
            if log:
                log(f"    it {it:6d}/{steps} rec {rec.item():.4f} kl {kl.item():.3f}")
    return vae.eval(), hist


@torch.no_grad()
def posterior_sample(vae, X_train, n, C_train=None, C_target=None, gen=None):
    """Sec. 4.3: pick n random training rows, draw z from their approximate posteriors, decode.
    For the CVAE, the encoder sees the training row's own condition and the decoder the target
    condition C_target (n, c)."""
    dev = X_train.device
    idx = torch.randint(0, X_train.shape[0], (n,), device=dev, generator=gen)
    mu, logv = vae.encode(X_train[idx], None if C_train is None else C_train[idx])
    eps = torch.randn(mu.shape, device=dev, generator=gen)
    z = mu + eps * torch.exp(0.5 * logv)
    return vae.decode(z, C_target)


@torch.no_grad()
def prior_sample(vae, n, C_target=None, gen=None, device="cpu"):
    z = torch.randn(n, vae.latent, device=device, generator=gen)
    return vae.decode(z, C_target)


class PCAKDE:
    """PCA (k components) of standardised rows + Gaussian KDE, bandwidth by K-fold CV log-likelihood."""

    def __init__(self, X, k, folds=20, grid=None, seed=0):
        X = np.asarray(X, float)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        _, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        self.zmean = Z.mean(0)
        self.V = Vt[:k].T                                   # (D, k)
        self.S = (Z - self.zmean) @ self.V                  # (n, k) scores
        self.explained = float((s[:k] ** 2).sum() / (s ** 2).sum())
        grid = np.logspace(-2.5, 0.7, 40) if grid is None else np.asarray(grid)
        rng = np.random.default_rng(seed)
        fold = rng.permutation(len(self.S)) % folds
        ll = []
        for h in grid:
            tot = 0.0
            for f in range(folds):
                tr, te = self.S[fold != f], self.S[fold == f]
                d2 = ((te[:, None, :] - tr[None, :, :]) ** 2).sum(-1)
                a = -d2 / (2 * h * h)
                m = a.max(1, keepdims=True)
                lse = (m[:, 0] + np.log(np.exp(a - m).sum(1)))
                tot += float((lse - math.log(len(tr)) - k * math.log(h * math.sqrt(2 * math.pi))).sum())
            ll.append(tot)
        self.cv_ll = np.array(ll)
        self.h = float(grid[int(np.argmax(ll))])
        self.k = k

    def sample(self, n, rng):
        s = self.S[rng.integers(0, len(self.S), n)] + self.h * rng.standard_normal((n, self.k))
        return (s @ self.V.T + self.zmean) * self.sd + self.mu


def w1_exact(gen, real, rng=None):
    """Exact 1-Wasserstein distance between two equal-size empirical distributions of flattened
    surfaces (Euclidean ground cost). If sizes differ, the larger set is subsampled at random."""
    A, B = gen.reshape(len(gen), -1), real.reshape(len(real), -1)
    rng = np.random.default_rng(0) if rng is None else rng
    n = min(len(A), len(B))
    if len(A) > n:
        A = A[rng.choice(len(A), n, replace=False)]
    if len(B) > n:
        B = B[rng.choice(len(B), n, replace=False)]
    C = np.sqrt(np.maximum(((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None] - 2 * A @ B.T), 0.0))
    r, c = linear_sum_assignment(C)
    return float(C[r, c].mean())
