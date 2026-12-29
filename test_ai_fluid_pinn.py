"""Verification tests for the educational PINN code.

These tests check implementation invariants, not the published singularity
claims. The published sources are documented in ai_fluid_pinn.py and ai_fluid.tex.
"""

import unittest

import torch

from ai_fluid_pinn import (
    Diagnostics,
    Profile,
    RunConfig,
    evaluate,
    first_and_second_derivatives,
    prototype_residual,
)
from paper_style_pinn import paper_style_loss


class PrototypeTests(unittest.TestCase):
    def setUp(self):
        torch.set_default_dtype(torch.float64)
        torch.manual_seed(3)
        self.model = Profile(width=8, depth=2)

    def test_endpoint_envelope_is_exact(self):
        x = torch.tensor([[-1.0], [1.0]])
        values = self.model(x)
        self.assertTrue(torch.allclose(values, torch.zeros_like(values)))

    def test_automatic_differentiation_shapes(self):
        x = torch.linspace(-1.0, 1.0, 7).reshape(-1, 1).requires_grad_(True)
        value = self.model(x)
        first, second = first_and_second_derivatives(value, x)
        self.assertEqual(first.shape, x.shape)
        self.assertEqual(second.shape, x.shape)

    def test_residual_is_finite(self):
        x = torch.linspace(-1.0, 1.0, 17).reshape(-1, 1).requires_grad_(True)
        residual = prototype_residual(self.model, x)
        self.assertTrue(torch.isfinite(residual).all().item())
        self.assertEqual(residual.shape, x.shape)

    def test_paper_style_loss_is_finite(self):
        batches = [
            torch.linspace(-1.0, 1.0, 9).reshape(-1, 1).requires_grad_(True)
            for _ in range(3)
        ]
        loss, parts = paper_style_loss(self.model, *batches)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(set(parts), {"d0", "d1", "d2", "data"})

    def test_run_config_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            RunConfig(steps=0)
        with self.assertRaises(ValueError):
            RunConfig(learning_rate=0.0)
        with self.assertRaises(ValueError):
            RunConfig(report_every=0)

    def test_evaluate_returns_independent_structured_diagnostics(self):
        diagnostics = evaluate(self.model, torch.device("cpu"), points=33)
        self.assertIsInstance(diagnostics, Diagnostics)
        self.assertEqual(len(diagnostics.boundary_values), 2)
        self.assertGreaterEqual(diagnostics.max_abs_profile, 0.0)
        self.assertGreaterEqual(diagnostics.max_abs_residual, 0.0)
        self.assertTrue(all(abs(value) < 1e-12 for value in diagnostics.boundary_values))


if __name__ == "__main__":
    unittest.main()
