"""Checks for profile ties, supported states and marginal-preserving comparisons."""

import unittest

import numpy as np

from sccapp.diagnostics import dependence, factorize, resolution


class DiagnosticTests(unittest.TestCase):
    def test_independence_keeps_margins(self):
        rng = np.random.default_rng(42)
        q = rng.dirichlet(np.ones(4), size=(24, 3))
        r = factorize(q)
        np.testing.assert_allclose(factorize(r), r)
        for j in (1, 2):
            np.testing.assert_allclose(r[..., j] + r[..., 3], q[..., j] + q[..., 3])
        for j in range(q.shape[1]):
            data = dependence(q[:, j], rng.integers(1, 5, 24))
            self.assertAlmostEqual(data["alignment"] - data["penalty"], data["brier_gain"])

    def test_opposite_dependence(self):
        q = np.tile([0.5, 0.0, 0.0, 0.5], (2, 1))
        self.assertAlmostEqual(dependence(q, [1, 4])["brier_gain"], 0.25)
        self.assertLess(dependence(q, [2, 3])["brier_gain"], 0)

    def test_tied_profiles(self):
        x = np.array([[0, 1], [0, 1], [4, 4], [0, 1]])
        result = resolution(x, [1, 1, 1, 4])
        self.assertEqual(result["conflicting_cells"], 3)
        self.assertEqual(result["tied_pairs"], 3)
        self.assertEqual(result["discordant_pairs"], 2)
        self.assertAlmostEqual(result["agreement_ceiling"], 0.75)
        self.assertAlmostEqual(result["brier_floor"], 1 / 3)
        self.assertEqual(resolution(x, [3, 3, 1, 3])["conflicting_cells"], 0)

    def test_validation(self):
        for q in ([0, 0, 0, 0], [1, 0, 0], [1, 1, 0, -1]):
            with self.assertRaises(ValueError):
                factorize(q)
        with self.assertRaises(ValueError):
            resolution([[1], [1]], [0, 1])
        with self.assertRaises(ValueError):
            dependence(np.ones((5, 4)) / 4, [1, 2])


if __name__ == "__main__":
    unittest.main()
