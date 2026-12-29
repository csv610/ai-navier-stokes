"""Tests for the bounded CPU CCF reference evaluation pipeline."""

import unittest

import torch

from ccf_profile import CCFProfile
from ccf_reference import (
    evaluate_finite_interval_reference,
    evaluate_periodic_reference,
    evaluate_real_line_reference,
)


class CCFReferenceTests(unittest.TestCase):
    def test_profile_to_residual_pipeline_is_finite(self):
        torch.manual_seed(4)
        model = CCFProfile(width=8, depth=2, tail_order=2, enforce_even=True)
        z = torch.linspace(-0.9, 0.9, 32, dtype=torch.float64).reshape(-1, 1)
        result = evaluate_periodic_reference(model, z, lambda_value=0.2)
        self.assertEqual(result.y.shape, z.shape)
        self.assertEqual(result.residual.shape, z.shape)
        self.assertTrue(torch.isfinite(result.residual).all().item())
        self.assertTrue(torch.isfinite(result.velocity).all().item())

    def test_reference_requires_interior_uniform_grid(self):
        model = CCFProfile(width=4, depth=1)
        nonuniform = torch.tensor([[-0.8], [-0.2], [0.1], [0.7]], dtype=torch.float64)
        with self.assertRaises(ValueError):
            evaluate_periodic_reference(model, nonuniform, lambda_value=0.2)

    def test_finite_interval_reference_is_finite(self):
        model = CCFProfile(width=8, depth=2)
        z = torch.linspace(-0.8, 0.8, 32, dtype=torch.float64).reshape(-1, 1)
        result = evaluate_finite_interval_reference(model, z, lambda_value=0.2)
        self.assertTrue(torch.isfinite(result.residual).all().item())

    def test_real_line_reference_is_finite(self):
        model = CCFProfile(width=8, depth=2)
        z = torch.linspace(-0.8, 0.8, 32, dtype=torch.float64).reshape(-1, 1)
        result = evaluate_real_line_reference(model, z, lambda_value=0.2)
        self.assertTrue(torch.isfinite(result.residual).all().item())


if __name__ == "__main__":
    unittest.main()