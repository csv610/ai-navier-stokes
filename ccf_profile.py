"""CPU compactification and structured profile scaffold for CCF.

The published CCF work uses compactified coordinates and equation-specific
output envelopes, but the public papers do not provide all of the final
per-equation ansatz and supplementary configuration. This module therefore
exposes a conservative, explicit scaffold rather than claiming an exact
reproduction of the authors' architecture.

The map

    y = z / (1 - z**2),   -1 < z < 1,

maps the real line to a bounded coordinate. The envelope
``(1-z**2)**tail_order`` forces the learned profile to vanish at the compactified
endpoints. These choices are testable and replaceable once the supplementary
CCF configuration is available.
"""

from __future__ import annotations

import torch
from torch import nn


def compactified_coordinate(z: torch.Tensor) -> torch.Tensor:
    """Map ``z`` in ``[-1, 1]`` to the real coordinate ``y``."""
    if z.device.type != "cpu":
        raise ValueError("the compactified CCF scaffold is CPU-only")
    if z.ndim != 2 or z.shape[1] != 1:
        raise ValueError("z must have shape (N, 1)")
    if not torch.isfinite(z).all().item():
        raise ValueError("z must be finite")
    if (z.abs() > 1.0).any().item():
        raise ValueError("z must lie in [-1, 1]")
    denominator = 1.0 - z.square()
    return z / denominator.clamp_min(torch.finfo(z.dtype).tiny)


class CCFProfile(nn.Module):
    """CPU neural profile with configurable symmetry and far-field envelope."""

    def __init__(
        self,
        width: int = 32,
        depth: int = 3,
        tail_order: int = 2,
        enforce_even: bool = True,
    ) -> None:
        super().__init__()
        if width < 1 or depth < 1:
            raise ValueError("width and depth must be positive")
        if tail_order < 1:
            raise ValueError("tail_order must be positive")
        self.tail_order = tail_order
        self.enforce_even = enforce_even

        layers: list[nn.Module] = [nn.Linear(1, width), nn.Tanh()]
        for _ in range(depth - 1):
            layers.extend((nn.Linear(width, width), nn.Tanh()))
        layers.append(nn.Linear(width, 1))
        self.network = nn.Sequential(*layers).double()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Return the structured profile in compactified coordinates."""
        if z.device.type != "cpu":
            raise ValueError("the compactified CCF scaffold is CPU-only")
        if z.ndim != 2 or z.shape[1] != 1:
            raise ValueError("z must have shape (N, 1)")
        if (z.abs() > 1.0).any().item():
            raise ValueError("z must lie in [-1, 1]")
        if self.enforce_even:
            raw = 0.5 * (self.network(z) + self.network(-z))
        else:
            raw = self.network(z)
        envelope = (1.0 - z.square()).pow(self.tail_order)
        return envelope * raw
