"""Educational PINN prototype for AI-assisted fluid-singularity searches.

This implementation reproduces the *methodological prototype* described in
ai_fluid.tex.  It does not reproduce the published CCF, IPM, or 3-D Euler
experiments and does not prove a singularity.

Primary sources:
    [1] C. Wood, "Using AI, Mathematicians Find Hidden Glitches in Fluid
        Equations," Quanta Magazine, 2026.
        https://www.quantamagazine.org/using-ai-mathematicians-find-hidden-glitches-in-fluid-equations-20260109/
    [2] Y. Wang et al., "Discovery of Unstable Singularities," arXiv:2509.14185,
        2025. https://arxiv.org/abs/2509.14185
    [3] Y. Wang, T. Leger, C.-Y. Lai, and T. Buckmaster, "Resolving Sharp
        Gradients of Unstable Singularities to Machine Precision via Neural
        Networks," arXiv:2511.22819, 2025.
        https://arxiv.org/abs/2511.22819

The scalar equation solved here is the report's pedagogical prototype:

    U''(x) + lambda*x*U'(x) + U(x)^2 - 1 = 0,  -1 <= x <= 1,
    U(-1) = U(1) = 0.

The PINN machinery follows the general strategy in [2,3]: represent a
self-similar profile with a neural network, minimize a differential-equation
residual at collocation points, and refine/check the result independently.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class RunConfig:
    steps: int = 4000
    collocation_points: int = 1024
    width: int = 64
    depth: int = 4
    learning_rate: float = 2e-3
    seed: int = 7
    report_every: int = 500

    def __post_init__(self) -> None:
        """Reject configurations that would fail or produce meaningless runs."""
        integer_fields = {
            "steps": self.steps,
            "collocation_points": self.collocation_points,
            "width": self.width,
            "depth": self.depth,
            "report_every": self.report_every,
        }
        if any(value <= 0 for value in integer_fields.values()):
            raise ValueError("steps, points, width, depth, and report_every must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")


@dataclass(frozen=True)
class Diagnostics:
    """Independent validation metrics for a trained profile."""

    device: str
    similarity_rate: float
    max_abs_profile: float
    max_abs_residual: float
    boundary_values: tuple[float, float]


class Profile(nn.Module):
    """Neural approximation U_theta(x) with exact endpoint conditions."""

    def __init__(self, width: int = 64, depth: int = 4) -> None:
        super().__init__()
        if width < 1:
            raise ValueError("width must be positive")
        if depth < 1:
            raise ValueError("depth must be positive")
        layers: list[nn.Module] = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(width, width), nn.Tanh()))
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers)
        self.log_lambda = nn.Parameter(torch.tensor(math.log(1.0)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Multiplication by (1-x^2) enforces U(-1)=U(1)=0 exactly.
        return (1.0 - x.square()) * self.network(x)

    def similarity_rate(self) -> torch.Tensor:
        """Return positive lambda without clipping."""
        return torch.exp(self.log_lambda)


def first_and_second_derivatives(
    value: torch.Tensor, coordinate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute first and second derivatives by automatic differentiation."""
    first = torch.autograd.grad(
        value,
        coordinate,
        torch.ones_like(value),
        create_graph=True,
    )[0]
    second = torch.autograd.grad(
        first,
        coordinate,
        torch.ones_like(first),
        create_graph=True,
    )[0]
    return first, second


def prototype_residual(model: Profile, x: torch.Tensor) -> torch.Tensor:
    """Return the residual of Eq. (prototype) in ai_fluid.tex."""
    value = model(x)
    first, second = first_and_second_derivatives(value, x)
    return second + model.similarity_rate() * x * first + value.square() - 1.0


def sample_collocation_points(n: int, device: torch.device) -> torch.Tensor:
    """Sample fresh uniform collocation points in [-1,1]."""
    x = 2.0 * torch.rand(n, 1, device=device) - 1.0
    return x.requires_grad_(True)


def weighted_residual_loss(
    model: Profile,
    x: torch.Tensor,
    epsilon: float = 1e-8,
    exponent: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gradient-aware loss inspired by the reweighting in [3].

    This is an educational variant, not a claim that it exactly matches the
    authors' equation-specific weighting scheme.
    """
    residual = prototype_residual(model, x)
    value = model(x)
    first = torch.autograd.grad(
        value, x, torch.ones_like(value), create_graph=True
    )[0]
    weights = (epsilon + first.abs().pow(exponent)).reciprocal()
    weights = weights / weights.mean().detach()
    loss = (weights * residual.square()).mean()
    return loss, residual.detach(), weights.detach()


def train(config: RunConfig, device: torch.device) -> Profile:
    """Train the prototype PINN using Adam."""
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = Profile(config.width, config.depth).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    for step in range(config.steps):
        x = sample_collocation_points(config.collocation_points, device)
        residual = prototype_residual(model, x)
        loss = residual.square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step % config.report_every == 0 or step == config.steps - 1:
            print(
                f"step={step:5d} loss={loss.item():.3e} "
                f"lambda={model.similarity_rate().item():.8f}"
            )
    return model


def evaluate(
    model: Profile, device: torch.device, points: int = 10001
) -> Diagnostics:
    """Evaluate the profile and residual on an independent validation grid."""
    if points < 2:
        raise ValueError("points must be at least 2")
    x = torch.linspace(-1.0, 1.0, points, device=device).reshape(-1, 1)
    x.requires_grad_(True)
    residual = prototype_residual(model, x).detach()
    values = model(x).detach()
    endpoints = model(
        torch.tensor([[-1.0], [1.0]], device=device)
    ).detach().flatten()
    return Diagnostics(
        device=str(device),
        similarity_rate=float(model.similarity_rate().item()),
        max_abs_profile=float(values.abs().max().item()),
        max_abs_residual=float(residual.abs().max().item()),
        boundary_values=(float(endpoints[0].item()), float(endpoints[1].item())),
    )


def diagnostics(model: Profile, device: torch.device, points: int = 10001) -> None:
    """Print independent validation metrics for command-line use."""
    result = evaluate(model, device, points)
    print(f"device:              {result.device}")
    print(f"lambda:              {result.similarity_rate:.12g}")
    print(f"max |U|:             {result.max_abs_profile:.6e}")
    print(f"max dense residual:   {result.max_abs_residual:.6e}")
    print(f"boundary values:      {list(result.boundary_values)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--collocation-points", type=int, default=1024)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--report-every", type=int, default=500)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_default_dtype(torch.float64)
    # CPU-only execution is intentional for this reproducibility package.
    # The published research used GPUs, but this educational prototype does
    # not require CUDA and should produce the same class of result on a CPU.
    device = torch.device("cpu")
    config = RunConfig(
        steps=args.steps,
        collocation_points=args.collocation_points,
        width=args.width,
        depth=args.depth,
        learning_rate=args.learning_rate,
        seed=args.seed,
        report_every=args.report_every,
    )
    model = train(config, device)
    diagnostics(model, device)


if __name__ == "__main__":
    main()
