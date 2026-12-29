"""Tests for the CPU reference implementation of the self-similar CCF residual."""

import unittest

import torch

from ccf_pinn import (
    ccf_residual,
    finite_interval_hilbert_transform,
    periodic_hilbert_transform,
    real_line_hilbert_transform,
)


class CCFResidualTests(unittest.TestCase):
    def test_zero_state_has_zero_residual(self):
        y = torch.linspace(-1.0, 1.0, 9, dtype=torch.float64)
        zeros = torch.zeros_like(y)
        residual = ccf_residual(y, zeros, zeros, zeros, zeros, lambda_value=0.2)
        self.assertTrue(torch.equal(residual, zeros))

    def test_residual_matches_published_equation_four(self):
        y = torch.tensor([0.5], dtype=torch.float64)
        omega = torch.tensor([2.0], dtype=torch.float64)
        omega_y = torch.tensor([3.0], dtype=torch.float64)
        velocity = torch.tensor([5.0], dtype=torch.float64)
        velocity_y = torch.tensor([7.0], dtype=torch.float64)
        residual = ccf_residual(
            y, omega, omega_y, velocity, velocity_y, lambda_value=0.2
        )
        expected = torch.tensor([-25.2], dtype=torch.float64)
        self.assertTrue(torch.allclose(residual, expected))

    def test_residual_is_finite_and_shape_preserving(self):
        y = torch.linspace(-2.0, 2.0, 17, dtype=torch.float64)
        fields = (torch.sin(y), torch.cos(y), torch.tanh(y), torch.sigmoid(y))
        residual = ccf_residual(y, *fields, lambda_value=0.47132422)
        self.assertEqual(residual.shape, y.shape)
        self.assertTrue(torch.isfinite(residual).all().item())

    def test_rejects_mismatched_shapes(self):
        y = torch.zeros(4, dtype=torch.float64)
        with self.assertRaises(ValueError):
            ccf_residual(y, torch.zeros(3), y, y, y, lambda_value=0.2)

    def test_periodic_hilbert_transform_of_sine(self):
        x = torch.arange(32, dtype=torch.float64) / 32.0
        signal = torch.sin(2.0 * torch.pi * x)
        transformed = periodic_hilbert_transform(signal)
        expected = -torch.cos(2.0 * torch.pi * x)
        self.assertTrue(torch.allclose(transformed, expected, atol=1e-12))

    def test_finite_interval_hilbert_transform_of_constant(self):
        coordinates = torch.linspace(-2.0, 2.0, 129, dtype=torch.float64)
        values = torch.ones_like(coordinates)
        transformed = finite_interval_hilbert_transform(values, coordinates)
        expected = torch.log((coordinates + 2.0) / (2.0 - coordinates)) / torch.pi
        interior = slice(1, -1)
        self.assertTrue(torch.allclose(transformed[interior], expected[interior], atol=2e-3))

    def test_real_line_hilbert_transform_of_constant_is_zero(self):
        z = torch.linspace(-0.98, 0.98, 129, dtype=torch.float64)
        values = torch.ones_like(z)
        transformed = real_line_hilbert_transform(values, z)
        self.assertTrue(torch.allclose(transformed, torch.zeros_like(z), atol=1e-12))


if __name__ == "__main__":
    unittest.main()