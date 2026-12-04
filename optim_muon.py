"""A from-scratch (simplified) implementation of the Muon optimizer.

Muon updates 2D parameter matrices with a momentum-then-orthogonalize rule. It is meant
to be used ONLY on hidden-layer weight matrices (e.g. attention q/k/v/out projections,
FFN weights) -- NOT on embeddings, the output head, or 1D parameters (biases, LayerNorm
gains). Pair it with a small separate torch.optim.AdamW for those other parameters (see
the training loop below).
"""
import torch


@torch.no_grad()
def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Approximate the orthogonalization of a 2D matrix G (i.e. push its singular values
    toward 1 while preserving its singular vectors) via a few Newton-Schulz iterations,
    which only require matrix multiplications (no SVD / explicit inverse).

    Classic quintic Newton-Schulz update (Jordan et al.):
        X_0 = G / ||G||_F
        X_{k+1} = a*X_k + b*(X_k X_k^T) X_k + c*(X_k X_k^T)^2 X_k
    with a=3.4445, b=-4.7750, c=2.0315 (coefficients tuned so this converges quickly
    for matrices whose singular values start out reasonably close to 1 after the
    Frobenius normalization).
    """
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G / (G.norm() + eps)
    if G.size(0) > G.size(1):
        X = X.T  # operate on the wider-than-tall orientation, transpose back at the end
    # each step: A = X X^T (small square matrix), then X <- a X + b A X + c A^2 X
    for _ in range(steps):
        A = X @ X.T
        X = a * X + b * (A @ X) + c * (A @ A @ X)
    if G.size(0) > G.size(1):
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """Simplified Muon: momentum buffer -> Newton-Schulz orthogonalisation -> shape scaling -> step."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, ns_steps: int = 5):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                assert p.ndim == 2, "Muon is only defined for 2D weight matrices in this implementation"
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]

                # momentum: M_t = mu * M_{t-1} + G_t (updated in place so it is kept in state)
                buf.mul_(group["momentum"]).add_(g)

                # make the singular values of the update more equal (approximately orthogonal update)
                update = newton_schulz_orthogonalize(buf, steps=group["ns_steps"])

                # tall matrices (more rows than columns) get a slightly bigger step
                update = update * max(1.0, p.size(0) / p.size(1)) ** 0.5

                # W_{t+1} = W_t - lr * U_t
                p.add_(update, alpha=-group["lr"])
