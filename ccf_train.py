"""Fixed-lambda CPU training for the bounded CCF reference pipeline.

This is a deterministic training scaffold, not a reproduction of the paper's
full optimizer or infinite-domain operator. It is useful for testing whether
the profile, autodiff, Hilbert-transform reference, and residual computation
compose correctly before adding λ inference or higher-precision refinement.
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass

import torch

from ccf_profile import CCFProfile
from ccf_reference import evaluate_real_line_reference


@dataclass
class CCFTrainConfig:
    """Validated settings for a fixed-lambda CPU smoke experiment."""

    steps: int = 100
    collocation_points: int = 64
    width: int = 32
    depth: int = 3
    tail_order: int = 2
    lambda_value: float = 0.2
    z_max: float = 0.9
    learning_rate: float = 1e-3
    seed: int = 7
    report_every: int = 10

    def __post_init__(self) -> None:
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.collocation_points < 8 or self.collocation_points % 2:
            raise ValueError("collocation_points must be an even integer >= 8")
        if self.width <= 0 or self.depth <= 0 or self.tail_order <= 0:
            raise ValueError("width, depth, and tail_order must be positive")
        if not math.isfinite(self.lambda_value):
            raise ValueError("lambda_value must be finite")
        if not 0.0 < self.z_max < 1.0:
            raise ValueError("z_max must lie strictly between 0 and 1")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be finite and positive")
        if self.report_every < 0:
            raise ValueError("report_every must be non-negative")


def train_fixed_lambda(config: CCFTrainConfig) -> tuple[CCFProfile, list[float]]:
    """Train a structured CCF profile on a fixed uniform CPU grid."""
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = CCFProfile(
        width=config.width,
        depth=config.depth,
        tail_order=config.tail_order,
        enforce_even=True,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    z = torch.linspace(
        -config.z_max,
        config.z_max,
        config.collocation_points,
        dtype=torch.float64,
    ).reshape(-1, 1)
    history: list[float] = []

    for step in range(config.steps):
        result = evaluate_real_line_reference(model, z, config.lambda_value)
        loss = result.residual.square().mean()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite CCF loss encountered")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().item())
        history.append(loss_value)
        if config.report_every and (
            step % config.report_every == 0 or step == config.steps - 1
        ):
            print(f"step={step:5d} loss={loss_value:.6e}")
    return model, history


def train_joint_lambda(
    config: CCFTrainConfig, lambda_init: float | None = None
) -> tuple[CCFProfile, list[float], list[float]]:
    """Jointly train the profile and a positive similarity-rate parameter."""
    initial = config.lambda_value if lambda_init is None else lambda_init
    if not math.isfinite(initial) or initial <= 0.0:
        raise ValueError("lambda_init must be finite and positive")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    model = CCFProfile(
        width=config.width,
        depth=config.depth,
        tail_order=config.tail_order,
        enforce_even=True,
    )
    log_lambda = torch.nn.Parameter(torch.tensor(initial, dtype=torch.float64).log())
    optimizer = torch.optim.Adam(
        list(model.parameters()) + [log_lambda], lr=config.learning_rate
    )
    z = torch.linspace(
        -config.z_max,
        config.z_max,
        config.collocation_points,
        dtype=torch.float64,
    ).reshape(-1, 1)
    losses: list[float] = []
    lambdas: list[float] = []

    for step in range(config.steps):
        lambda_value = log_lambda.exp()
        result = evaluate_real_line_reference(model, z, lambda_value)
        loss = result.residual.square().mean()
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite joint CCF loss encountered")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        loss_value = float(loss.detach().item())
        lambda_float = float(log_lambda.exp().detach().item())
        losses.append(loss_value)
        lambdas.append(lambda_float)
        if config.report_every and (
            step % config.report_every == 0 or step == config.steps - 1
        ):
            print(
                f"step={step:5d} loss={loss_value:.6e} "
                f"lambda={lambda_float:.12g}"
            )
    return model, losses, lambdas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--collocation-points", type=int, default=64)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--tail-order", type=int, default=2)
    parser.add_argument("--lambda-value", type=float, default=0.2)
    parser.add_argument("--z-max", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--report-every", type=int, default=10)
    parser.add_argument(
        "--train-lambda",
        action="store_true",
        help="jointly train a positive lambda parameter instead of fixing it",
    )
    args = parser.parse_args()
    config_args = vars(args).copy()
    config_args.pop("train_lambda")
    config = CCFTrainConfig(**config_args)
    if args.train_lambda:
        model, history, lambda_history = train_joint_lambda(config)
        lambda_value = lambda_history[-1]
    else:
        model, history = train_fixed_lambda(config)
        lambda_value = config.lambda_value
    final = evaluate_real_line_reference(
        model,
        torch.linspace(
            -config.z_max,
            config.z_max,
            config.collocation_points,
            dtype=torch.float64,
        ).reshape(-1, 1),
        lambda_value,
    )
    print(f"device=cpu lambda={lambda_value:.12g} max_residual={final.residual.abs().max().item():.6e}")
    print(f"initial_loss={history[0]:.6e} final_loss={history[-1]:.6e}")


if __name__ == "__main__":
    main()
