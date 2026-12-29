"""Paper-style PINN training reconstruction on the report's scalar prototype.

This module implements the public training ideas in Wang et al. [1]:

* separate d0, d1, and d2 residual losses;
* fixed collocation batches for many optimization steps;
* residual-adaptive resampling;
* a normalization constraint;
* Adam pretraining followed by CPU LBFGS refinement.

It intentionally uses the scalar prototype from ai_fluid.tex because the public
paper says that the exact CCF, IPM, and Boussinesq residual definitions and
sampling schemes are in supplementary information, which is not present in the
public arXiv source archive available with this project. This is a faithful
reconstruction of the public training strategy, not an exact CCF reproduction.

Sources:
    [1] Y. Wang et al., "Discovery of Unstable Singularities," arXiv:2509.14185,
        especially Eqs. (9)--(18) and the Methods discussion.
        https://arxiv.org/abs/2509.14185
    [2] Y. Wang, T. Leger, C.-Y. Lai, and T. Buckmaster, "Resolving Sharp
        Gradients of Unstable Singularities to Machine Precision via Neural
        Networks," arXiv:2511.22819.
        https://arxiv.org/abs/2511.22819
"""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

import torch
from torch import nn

from ai_fluid_pinn import Profile, prototype_residual


@dataclass
class PaperStyleConfig:
    adam_steps: int = 1000
    adam_batch: int = 256
    lbfgs_steps: int = 50
    resample_every: int = 250
    learning_rate: float = 2e-3
    seed: int = 7
    derivative_weight: float = 0.01


def residual_derivatives(model: Profile, x: torch.Tensor):
    """Return R, R_x, and R_xx for the d0/d1/d2 losses."""
    residual = prototype_residual(model, x)
    first = torch.autograd.grad(
        residual, x, torch.ones_like(residual), create_graph=True
    )[0]
    second = torch.autograd.grad(
        first, x, torch.ones_like(first), create_graph=True
    )[0]
    return residual, first, second


def paper_style_loss(
    model: Profile,
    x0: torch.Tensor,
    x1: torch.Tensor,
    x2: torch.Tensor,
    derivative_weight: float = 0.01,
):
    """Public-paper-style L_train = L_d0 + c(L_d1 + L_d2) + L_data."""
    r0, r0_x, r0_xx = residual_derivatives(model, x0)
    r1 = prototype_residual(model, x1)
    r2 = prototype_residual(model, x2)

    # d0 loss on the first batch; d1 and d2 are evaluated on their own batches.
    d0 = r0.square().mean()
    d1 = torch.autograd.grad(
        r1, x1, torch.ones_like(r1), create_graph=True
    )[0].square().mean()
    d2_first = torch.autograd.grad(
        r2, x2, torch.ones_like(r2), create_graph=True
    )[0]
    d2 = torch.autograd.grad(
        d2_first, x2, torch.ones_like(d2_first), create_graph=True
    )[0].square().mean()

    # Fix the otherwise free profile amplitude at the center.
    center = torch.zeros((1, 1), dtype=x0.dtype, device=x0.device, requires_grad=True)
    normalization = (model(center) - 0.25).square().mean()
    total = d0 + derivative_weight * (d1 + d2) + normalization
    return total, {"d0": d0.detach(), "d1": d1.detach(), "d2": d2.detach(), "data": normalization.detach()}


def sample(device: torch.device, n: int) -> torch.Tensor:
    return (2.0 * torch.rand(n, 1, device=device) - 1.0).requires_grad_(True)


def adaptive_sample(model: Profile, device: torch.device, n: int) -> torch.Tensor:
    """Sample more often near large residuals, using a CPU-friendly grid."""
    grid = torch.linspace(-1.0, 1.0, max(8 * n, 512), device=device).reshape(-1, 1)
    grid.requires_grad_(True)
    with torch.enable_grad():
        scores = prototype_residual(model, grid).detach().abs().flatten()
    scores = scores + 1e-8
    indices = torch.multinomial(scores / scores.sum(), n, replacement=True)
    jitter = 0.01 * torch.randn(n, 1, device=device)
    return (grid.detach()[indices] + jitter).clamp(-1.0, 1.0).requires_grad_(True)


def train(config: PaperStyleConfig, device: torch.device | None = None) -> Profile:
    """Run Adam with fixed batches, adaptive resampling, then LBFGS."""
    device = torch.device("cpu") if device is None else device
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = Profile(width=32, depth=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    x0, x1, x2 = (sample(device, config.adam_batch) for _ in range(3))
    for step in range(config.adam_steps):
        loss, parts = paper_style_loss(model, x0, x1, x2, config.derivative_weight)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if config.resample_every and (step + 1) % config.resample_every == 0:
            x0 = adaptive_sample(model, device, config.adam_batch)
            x1 = adaptive_sample(model, device, config.adam_batch)
            x2 = adaptive_sample(model, device, config.adam_batch)
        if step % max(1, config.adam_steps // 5) == 0 or step == config.adam_steps - 1:
            print(f"adam step={step:5d} loss={loss.item():.3e} "
                  f"d0={parts['d0'].item():.3e} lambda={model.similarity_rate().item():.8f}")

    # LBFGS is the practical CPU analogue of the paper's second-order phase.
    fixed = (x0.detach(), x1.detach(), x2.detach())
    fixed = tuple(z.requires_grad_(True) for z in fixed)
    lbfgs = torch.optim.LBFGS(
        model.parameters(), max_iter=config.lbfgs_steps,
        tolerance_grad=1e-12, tolerance_change=1e-14, line_search_fn="strong_wolfe"
    )

    def closure():
        lbfgs.zero_grad(set_to_none=True)
        loss, _ = paper_style_loss(model, *fixed, config.derivative_weight)
        loss.backward()
        return loss

    lbfgs.step(closure)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adam-steps", type=int, default=1000)
    parser.add_argument("--adam-batch", type=int, default=256)
    parser.add_argument("--lbfgs-steps", type=int, default=50)
    parser.add_argument("--resample-every", type=int, default=250)
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    model = train(PaperStyleConfig(**vars(args)))
    x = torch.linspace(-1.0, 1.0, 2001).reshape(-1, 1).requires_grad_(True)
    dense = prototype_residual(model, x).detach()
    print(f"device=cpu lambda={model.similarity_rate().item():.12g} "
          f"max_dense_residual={dense.abs().max().item():.6e}")


if __name__ == "__main__":
    main()
