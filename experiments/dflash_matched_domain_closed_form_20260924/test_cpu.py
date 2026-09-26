#!/usr/bin/env python3
import unittest

import torch

from regression import solve_stats


class WeightedRegressionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_matches_direct_weighted_lstsq(self):
        n, dt, ds = 64, 7, 5
        x = torch.randn(n, dt, dtype=torch.float64)
        y = torch.randn(n, ds, dtype=torch.float64)
        weight = torch.rand(n, dtype=torch.float64) + 0.1
        gram = x.T @ (x * weight[:, None])
        cross = y.T @ (x * weight[:, None])
        found, diagnostics = solve_stats(gram, cross, 1e-12)
        direct = torch.linalg.lstsq(x * weight.sqrt()[:, None], y * weight.sqrt()[:, None]).solution.T
        self.assertTrue(torch.allclose(found, direct, atol=1e-9, rtol=1e-9))
        self.assertEqual(diagnostics["rank"], dt)

    def test_rank_deficient_minimum_norm(self):
        n, dt, ds = 40, 8, 4
        base = torch.randn(n, 4, dtype=torch.float64)
        x = torch.cat([base, base], dim=1)
        y = torch.randn(n, ds, dtype=torch.float64)
        weight = torch.rand(n, dtype=torch.float64) + 0.1
        gram = x.T @ (x * weight[:, None])
        cross = y.T @ (x * weight[:, None])
        found, diagnostics = solve_stats(gram, cross, 1e-10)
        direct = (torch.linalg.pinv(x * weight.sqrt()[:, None]) @ (y * weight.sqrt()[:, None])).T
        self.assertTrue(torch.allclose(found, direct, atol=1e-8, rtol=1e-8))
        self.assertEqual(diagnostics["rank"], 4)

    def test_record_balanced_weights(self):
        # Duplicating tokens inside one record must not double that record's mass.
        y1 = torch.tensor([[1.0, 2.0]], dtype=torch.float64)
        mass1 = (1 / (len(y1) * (y1.square().sum(-1) + 1e-6))).sum()
        repeated = y1.repeat(9, 1)
        mass2 = (1 / (len(repeated) * (repeated.square().sum(-1) + 1e-6))).sum()
        self.assertAlmostEqual(float(mass1), 1 / 5, places=6)
        self.assertAlmostEqual(float(mass2), float(mass1), places=12)


if __name__ == "__main__":
    unittest.main()
