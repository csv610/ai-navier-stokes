"""CPU reference residual for the self-similar CCF equation.

The Córdoba--Córdoba--Fontelos equation is

    theta_t - H[theta] theta_x = 0.

With omega = theta_x, the self-similar ansatz used in Wang et al.,
"Resolving Sharp Gradients of Unstable Singularities to Machine Precision via
Neural Networks", arXiv:2511.22819v1, Eq. (3), gives the profile equation

    Omega + ((1 + lambda) y - U) Omega_y - Omega U_y = 0,                 (4)

where U_y = H[Omega].  This module implements only the local residual in
Eq. (4).  The Hilbert-transform discretization and the profile ansatz are kept
separate because their exact choices are part of the research reproduction and
must not be silently replaced by a surrogate.

This module is intentionally CPU-only and uses torch tensors so that the
residual can be differentiated through when connected to a future CPU PINN.
"""

from __future__ import annotations

import math

import torch


def periodic_hilbert_transform(values: torch.Tensor) -> torch.Tensor:
    """Apply the periodic Hilbert transform with a CPU Fourier multiplier.

    This is a differentiable reference operator on a uniformly sampled periodic
    grid. It is not yet the infinite-domain compactified operator used in the
    published CCF experiments.
    """
    if values.device.type != "cpu":
        raise ValueError("the CCF Hilbert-transform reference is CPU-only")
    if values.ndim != 1 or values.numel() < 4:
        raise ValueError("values must be a one-dimensional grid with at least 4 points")
    if not values.is_floating_point():
        raise ValueError("values must use a floating-point dtype")
    frequencies = torch.fft.fftfreq(values.numel(), d=1.0 / values.numel())
    multiplier = -1j * torch.sign(frequencies).to(values.dtype)
    multiplier[0] = 0.0
    if values.numel() % 2 == 0:
        multiplier[values.numel() // 2] = 0.0
    return torch.fft.ifft(torch.fft.fft(values) * multiplier).real


def finite_interval_hilbert_transform(
    values: torch.Tensor, coordinates: torch.Tensor
) -> torch.Tensor:
    """Approximate the principal-value Hilbert transform on ``[a,b]``.

    Uses the subtraction identity

    ``PV ∫ f(t)/(x-t) dt = ∫ (f(t)-f(x))/(x-t) dt
    + f(x) log((x-a)/(b-x))``.

    The result is a finite-interval reference for the real-line operator. It
    is differentiable with respect to ``values`` and costs O(N^2) memory/time,
    which is appropriate only for CPU validation grids.
    """
    if values.device.type != "cpu" or coordinates.device.type != "cpu":
        raise ValueError("the finite-interval Hilbert transform is CPU-only")
    if values.ndim != 1 or coordinates.ndim != 1 or values.shape != coordinates.shape:
        raise ValueError("values and coordinates must be one-dimensional and equal-sized")
    if values.numel() < 8:
        raise ValueError("at least 8 quadrature points are required")
    if not torch.isfinite(values).all().item() or not torch.isfinite(coordinates).all().item():
        raise ValueError("values and coordinates must be finite")
    spacing = torch.diff(coordinates)
    if not (spacing > 0).all().item():
        raise ValueError("coordinates must be strictly increasing")

    weights = torch.empty_like(coordinates)
    weights[0] = spacing[0] / 2.0
    weights[-1] = spacing[-1] / 2.0
    weights[1:-1] = 0.5 * (spacing[:-1] + spacing[1:])
    denominator = coordinates[:, None] - coordinates[None, :]
    numerator = values[None, :] - values[:, None]
    diagonal = torch.eye(values.numel(), dtype=torch.bool)
    safe_denominator = denominator.masked_fill(diagonal, 1.0)
    quotient = (numerator / safe_denominator).masked_fill(diagonal, 0.0)
    integral = (quotient * weights[None, :]).sum(dim=1)
    left_distance = (coordinates - coordinates[0]).clamp_min(torch.finfo(coordinates.dtype).eps)
    right_distance = (coordinates[-1] - coordinates).clamp_min(torch.finfo(coordinates.dtype).eps)
    endpoint_term = values * torch.log(left_distance / right_distance)
    return (integral + endpoint_term) / torch.pi


def real_line_hilbert_transform(
    values: torch.Tensor, compact_coordinate: torch.Tensor
) -> torch.Tensor:
    """Approximate the real-line Hilbert transform after compactification.

    The change of variables ``y=z/(1-z**2)`` maps ``(-1,1)`` to the real
    line. For a decaying profile, the principal-value subtraction identity

    ``PV ∫ f(t)/(x-t) dt = ∫ (f(t)-f(x))/(x-t) dt``

    has zero constant-function contribution on the full line. A trapezoidal
    rule in ``z`` then includes both tails without introducing finite physical
    endpoints. This remains an O(N^2) CPU reference discretization.
    """
    if values.device.type != "cpu" or compact_coordinate.device.type != "cpu":
        raise ValueError("the real-line Hilbert transform is CPU-only")
    if (
        values.ndim != 1
        or compact_coordinate.ndim != 1
        or values.shape != compact_coordinate.shape
    ):
        raise ValueError("values and compact_coordinate must be one-dimensional and equal-sized")
    if values.numel() < 8:
        raise ValueError("at least 8 quadrature points are required")
    if (compact_coordinate.abs() >= 1.0).any().item():
        raise ValueError("compact coordinates must lie strictly inside (-1, 1)")
    spacing = torch.diff(compact_coordinate)
    if not (spacing > 0).all().item():
        raise ValueError("compact coordinates must be strictly increasing")

    y = compact_coordinate / (1.0 - compact_coordinate.square())
    dy_dz = (1.0 + compact_coordinate.square()) / (1.0 - compact_coordinate.square()).square()
    weights = torch.empty_like(compact_coordinate)
    weights[0] = spacing[0] / 2.0
    weights[-1] = spacing[-1] / 2.0
    weights[1:-1] = 0.5 * (spacing[:-1] + spacing[1:])
    diagonal = torch.eye(values.numel(), dtype=torch.bool)
    denominator = y[:, None] - y[None, :]
    safe_denominator = denominator.masked_fill(diagonal, 1.0)
    numerator = values[None, :] - values[:, None]
    quotient = (numerator / safe_denominator).masked_fill(diagonal, 0.0)
    integral = (quotient * dy_dz[None, :] * weights[None, :]).sum(dim=1)
    return integral / torch.pi


def ccf_residual(
    y: torch.Tensor,
    omega: torch.Tensor,
    omega_y: torch.Tensor,
    velocity: torch.Tensor,
    velocity_y: torch.Tensor,
    lambda_value: float | torch.Tensor,
) -> torch.Tensor:
    """Evaluate the self-similar CCF residual from Eq. (4).

    Parameters are pointwise values on the same one-dimensional collocation
    grid.  ``velocity_y`` must be the Hilbert transform of ``omega`` under the
    chosen discretization; this function deliberately does not approximate
    that nonlocal operator.

    Raises:
        ValueError: if tensors are not CPU tensors, shapes differ, or lambda is
            non-finite.
    """
    fields = (y, omega, omega_y, velocity, velocity_y)
    if any(field.device.type != "cpu" for field in fields):
        raise ValueError("the CCF reference residual is CPU-only")
    shapes = {field.shape for field in fields}
    if len(shapes) != 1:
        raise ValueError("all CCF fields must have identical shapes")

    if isinstance(lambda_value, torch.Tensor):
        if lambda_value.device.type != "cpu":
            raise ValueError("lambda_value must be a CPU tensor")
        if lambda_value.numel() != 1:
            raise ValueError("lambda_value must be scalar")
        if not torch.isfinite(lambda_value).item():
            raise ValueError("lambda_value must be finite")
    elif not math.isfinite(lambda_value):
        raise ValueError("lambda_value must be finite")

    return omega + ((1.0 + lambda_value) * y - velocity) * omega_y - omega * velocity_y
