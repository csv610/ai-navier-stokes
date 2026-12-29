"""Bounded CPU reference pipeline for the structured CCF profile.

This module connects the compactified profile scaffold to the local CCF
residual. It provides periodic, finite-interval, and compactified real-line
Hilbert-transform references. The real-line path includes both tails through a
change of variables, but remains an O(N^2) diagnostic discretization rather
than the authors' unavailable production implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ccf_pinn import (
    ccf_residual,
    finite_interval_hilbert_transform,
    periodic_hilbert_transform,
    real_line_hilbert_transform,
)
from ccf_profile import CCFProfile


@dataclass(frozen=True)
class CCFReferenceResult:
    """Fields and residual returned by the bounded reference evaluation."""

    y: torch.Tensor
    omega: torch.Tensor
    omega_y: torch.Tensor
    velocity: torch.Tensor
    velocity_y: torch.Tensor
    residual: torch.Tensor


def evaluate_periodic_reference(
    model: CCFProfile,
    z: torch.Tensor,
    lambda_value: float | torch.Tensor,
) -> CCFReferenceResult:
    """Evaluate a structured profile with the periodic CPU reference operator."""
    if z.device.type != "cpu":
        raise ValueError("the CCF reference pipeline is CPU-only")
    if z.ndim != 2 or z.shape[1] != 1 or z.shape[0] < 8:
        raise ValueError("z must have shape (N, 1) with N >= 8")
    if (z.abs() >= 1.0).any().item():
        raise ValueError("z must be strictly inside (-1, 1)")
    spacing = torch.diff(z[:, 0])
    if not torch.allclose(spacing, spacing[0].expand_as(spacing), atol=1e-12, rtol=1e-10):
        raise ValueError("z must be uniformly spaced")

    z_work = z.detach().clone().requires_grad_(True)
    omega = model(z_work)
    omega_z = torch.autograd.grad(
        omega,
        z_work,
        torch.ones_like(omega),
        create_graph=True,
    )[0]
    y = z_work / (1.0 - z_work.square())
    dy_dz = (1.0 + z_work.square()) / (1.0 - z_work.square()).square()
    omega_y = omega_z / dy_dz

    velocity_y = periodic_hilbert_transform(omega[:, 0]).reshape_as(omega)
    return _assemble_result(y, omega, omega_y, velocity_y, lambda_value)


def evaluate_finite_interval_reference(
    model: CCFProfile,
    z: torch.Tensor,
    lambda_value: float | torch.Tensor,
) -> CCFReferenceResult:
    """Evaluate CCF using finite-interval PV quadrature in physical ``y``."""
    if z.device.type != "cpu":
        raise ValueError("the CCF reference pipeline is CPU-only")
    if z.ndim != 2 or z.shape[1] != 1 or z.shape[0] < 8:
        raise ValueError("z must have shape (N, 1) with N >= 8")
    if (z.abs() >= 1.0).any().item():
        raise ValueError("z must be strictly inside (-1, 1)")
    z_work = z.detach().clone().requires_grad_(True)
    omega = model(z_work)
    omega_z = torch.autograd.grad(
        omega, z_work, torch.ones_like(omega), create_graph=True
    )[0]
    y = z_work / (1.0 - z_work.square())
    dy_dz = (1.0 + z_work.square()) / (1.0 - z_work.square()).square()
    omega_y = omega_z / dy_dz
    # The finite-interval PV formula is singular at the two integration
    # endpoints. Keep those points in the profile grid, but evaluate the PDE
    # residual only on the valid interior quadrature nodes.
    y_interior = y[1:-1]
    omega_interior = omega[1:-1]
    omega_y_interior = omega_y[1:-1]
    velocity_y = finite_interval_hilbert_transform(
        omega[:, 0], y[:, 0]
    )[1:-1].reshape_as(omega_interior)
    return _assemble_result(
        y_interior,
        omega_interior,
        omega_y_interior,
        velocity_y,
        lambda_value,
    )


def evaluate_real_line_reference(
    model: CCFProfile,
    z: torch.Tensor,
    lambda_value: float | torch.Tensor,
) -> CCFReferenceResult:
    """Evaluate CCF with compactified real-line PV quadrature."""
    if z.device.type != "cpu":
        raise ValueError("the CCF reference pipeline is CPU-only")
    if z.ndim != 2 or z.shape[1] != 1 or z.shape[0] < 8:
        raise ValueError("z must have shape (N, 1) with N >= 8")
    if (z.abs() >= 1.0).any().item():
        raise ValueError("z must be strictly inside (-1, 1)")
    z_work = z.detach().clone().requires_grad_(True)
    omega = model(z_work)
    omega_z = torch.autograd.grad(
        omega, z_work, torch.ones_like(omega), create_graph=True
    )[0]
    y = z_work / (1.0 - z_work.square())
    dy_dz = (1.0 + z_work.square()) / (1.0 - z_work.square()).square()
    omega_y = omega_z / dy_dz
    velocity_y = real_line_hilbert_transform(
        omega[:, 0], z_work[:, 0]
    ).reshape_as(omega)
    return _assemble_result(y, omega, omega_y, velocity_y, lambda_value)


def _assemble_result(
    y: torch.Tensor,
    omega: torch.Tensor,
    omega_y: torch.Tensor,
    velocity_y: torch.Tensor,
    lambda_value: float | torch.Tensor,
) -> CCFReferenceResult:
    """Integrate U_y and evaluate the local CCF residual."""
    y_flat = y[:, 0]
    vy_flat = velocity_y[:, 0]
    increments = 0.5 * (vy_flat[:-1] + vy_flat[1:]) * torch.diff(y_flat)
    velocity = torch.cat((torch.zeros_like(vy_flat[:1]), torch.cumsum(increments, dim=0)))
    velocity = velocity.reshape_as(omega)
    residual = ccf_residual(y, omega, omega_y, velocity, velocity_y, lambda_value)
    return CCFReferenceResult(y, omega, omega_y, velocity, velocity_y, residual)
