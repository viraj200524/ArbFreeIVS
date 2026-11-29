"""Global eSSVI decoder: every parameter vector is an arbitrage-free surface (Mingone 2022).

eSSVI slice (Hendriks & Martini 2019), with psi = theta * phi and k = log(K/F):
    w(k) = 1/2 ( theta + rho psi k + sqrt( (psi k + theta rho)^2 + theta^2 (1 - rho^2) ) )
Global parameterisation (Mingone 2022, arXiv:2204.00312, Prop. 3.1), N maturities:
    free parameters  rho_i in (-1, 1), theta_1 > 0, a_i > 0 (i >= 2), c_i in (0, 1)
    p_i     = max((1 + rho_{i-1}) / (1 + rho_i), (1 - rho_{i-1}) / (1 - rho_i))      (i >= 2)
    theta_i = theta_{i-1} p_i + a_i
    f_i     = min(4 / (1 + |rho_i|), sqrt(4 theta_i / (1 + |rho_i|)))                 (Gatheral-Jacquier)
    A_1 = 0,  A_i = psi_{i-1} p_i
    C_1 = min(f_1, f_2/p_2, ..., f_N / prod_{j=2..N} p_j)
    C_i = min(psi_{i-1} theta_i / theta_{i-1}, f_i, f_{i+1}/p_{i+1}, ..., f_N / prod_{j=i+1..N} p_j)
    psi_i   = A_i + c_i (C_i - A_i)
Every such surface is free of butterfly and calendar-spread arbitrage on the continuum in k at the
listed maturities. Here the free parameters are mapped from u in R^{3N} by tanh / exp / sigmoid, so
any u is admissible -- the same property the MRS-J decoder has.
"""
import torch

RDT = torch.float64


class ESSVI:
    def __init__(self, tenors):
        self.tenors = torch.as_tensor(tenors, dtype=RDT)
        self.N = len(self.tenors)
        self.dim = 3 * self.N
        self.names = ([f"rho_raw{i}" for i in range(self.N)] + ["log_theta1"] +
                      [f"log_a{i}" for i in range(1, self.N)] + [f"c_logit{i}" for i in range(self.N)])

    def unpack(self, u, eps=1e-6):
        """u (B, 3N) -> dict(theta, rho, psi) each (B, N)."""
        N = self.N
        rho = 0.999 * torch.tanh(u[:, :N])
        theta1 = torch.exp(torch.clamp(u[:, N], -12, 3))
        a = torch.exp(torch.clamp(u[:, N + 1:2 * N], -14, 2))
        c = eps + (1 - 2 * eps) * torch.sigmoid(u[:, 2 * N:3 * N])
        ones = torch.ones_like(theta1)
        p = [ones] + [torch.maximum((1 + rho[:, i - 1]) / (1 + rho[:, i]), (1 - rho[:, i - 1]) / (1 - rho[:, i]))
                      for i in range(1, N)]
        theta = [theta1]
        for i in range(1, N):
            theta.append(theta[-1] * p[i] + a[:, i - 1])
        f = [torch.minimum(4 / (1 + rho[:, i].abs()), torch.sqrt(4 * theta[i] / (1 + rho[:, i].abs()))) for i in range(N)]
        # tail[i] = min(f_i, f_{i+1}/p_{i+1}, ..., f_N / prod p) computed backwards
        tail = [None] * N
        tail[N - 1] = f[N - 1]
        for i in range(N - 2, -1, -1):
            tail[i] = torch.minimum(f[i], tail[i + 1] / p[i + 1])
        psi = []
        for i in range(N):
            if i == 0:
                A, C = torch.zeros_like(theta1), tail[0]
            else:
                A = psi[-1] * p[i]
                C = torch.minimum(psi[-1] * theta[i] / theta[i - 1], tail[i])
            psi.append(A + c[:, i] * (C - A))
        st = lambda xs: torch.stack(xs, 1)
        return dict(theta=st(theta), rho=rho, psi=st(psi))

    def total_variance(self, th, k):
        """k: (N, K) log-forward moneyness per maturity -> w (B, N, K)."""
        T, R, P = th["theta"][..., None], th["rho"][..., None], th["psi"][..., None]
        kk = k[None]
        return 0.5 * (T + R * P * kk + torch.sqrt((P * kk + T * R) ** 2 + T ** 2 * (1 - R ** 2)))

    def surface_iv(self, u, k):
        w = self.total_variance(self.unpack(u), k.to(u))
        return torch.sqrt(torch.clamp(w, min=1e-12) / self.tenors.to(u)[None, :, None])
