"""Tests for the CPU compactified CCF profile scaffold."""

import unittest

import torch

from ccf_profile import CCFProfile, compactified_coordinate


class CCFProfileTests(unittest.TestCase):
    def test_compactification_is_odd_and_maps_origin_to_origin(self):
        z = torch.tensor([[-0.5], [0.0], [0.5]], dtype=torch.float64)
        y = compactified_coordinate(z)
        expected = torch.tensor(
            [[-2.0 / 3.0], [0.0], [2.0 / 3.0]], dtype=torch.float64
        )
        self.assertTrue(torch.allclose(y, expected))
        self.assertTrue(torch.allclose(y, -compactified_coordinate(-z)))

    def test_profile_enforces_even_symmetry_and_far_field_envelope(self):
        torch.manual_seed(5)
        model = CCFProfile(width=8, depth=2, tail_order=2, enforce_even=True)
        z = torch.tensor([[-0.75], [-0.25], [0.25], [0.75]], dtype=torch.float64)
        values = model(z)
        self.assertTrue(torch.allclose(values[[0, 1]], values[[3, 2]], atol=1e-12))
        endpoints = model(torch.tensor([[-1.0], [1.0]], dtype=torch.float64))
        self.assertTrue(torch.allclose(endpoints, torch.zeros_like(endpoints)))

    def test_profile_rejects_points_outside_compactified_domain(self):
        model = CCFProfile(width=4, depth=1)
        with self.assertRaises(ValueError):
            model(torch.tensor([[1.1]], dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()