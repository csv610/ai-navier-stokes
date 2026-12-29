"""Tests for fixed-lambda CPU CCF training."""

import unittest

import torch

from ccf_train import CCFTrainConfig, train_fixed_lambda, train_joint_lambda


class CCFTrainingTests(unittest.TestCase):
    def test_config_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            CCFTrainConfig(steps=0)
        with self.assertRaises(ValueError):
            CCFTrainConfig(collocation_points=7)
        with self.assertRaises(ValueError):
            CCFTrainConfig(learning_rate=0.0)

    def test_short_training_returns_finite_history(self):
        config = CCFTrainConfig(
            steps=3,
            collocation_points=16,
            width=8,
            depth=2,
            seed=11,
            report_every=0,
        )
        model, history = train_fixed_lambda(config)
        self.assertEqual(len(history), config.steps)
        self.assertTrue(all(torch.isfinite(torch.tensor(history))))
        self.assertEqual(next(model.parameters()).device.type, "cpu")

    def test_joint_lambda_training_returns_finite_parameter_history(self):
        config = CCFTrainConfig(
            steps=3,
            collocation_points=16,
            width=8,
            depth=2,
            seed=12,
            report_every=0,
        )
        model, losses, lambdas = train_joint_lambda(config, lambda_init=0.2)
        self.assertEqual(len(losses), config.steps)
        self.assertEqual(len(lambdas), config.steps)
        self.assertTrue(all(torch.isfinite(torch.tensor(losses))))
        self.assertTrue(all(torch.isfinite(torch.tensor(lambdas))))
        self.assertGreater(all(lam > 0.0 for lam in lambdas), 0)
        self.assertEqual(next(model.parameters()).device.type, "cpu")


if __name__ == "__main__":
    unittest.main()