"""Numerical checks for the cell-wide representation."""

import unittest

import numpy as np
import torch

from sccapp.expression import expression, fit_expression, reference_profile
from sccapp.model import ScCAPP


class ExpressionTests(unittest.TestCase):
    def test_context_and_parameter_count(self):
        for n in (100, 200, 500):
            net = ScCAPP(torch.zeros(n), torch.ones(n), 16, list(range(10))).eval()
            x = torch.randint(0, 10, (5, n)).float()
            x[0].zero_()
            t = 100 * ((x + 4.0 / n) / (x.sum(1, keepdim=True) + 4.0)).sqrt()
            torch.testing.assert_close(net.rna_context(x), net.global_encoder(t))
            torch.testing.assert_close(net.rna_context(x[:1]), net.rna_context(x)[:1])
            self.assertTrue(torch.isfinite(net.rna_context(x)).all())
            self.assertEqual(net.rna_context(x).shape, (5, 256))
            self.assertEqual(net.tokens(x).shape, (5, n, 64))
            keys = {s.split(".")[0] for s in net.state_dict()}
            self.assertEqual({s for s in keys if s.endswith("_encoder")}, {"global_encoder"})

    def test_profile_balances_donors(self):
        x = np.array([[0, 0], [4, 0], [10, 0], [0, 1], [0, 0]], dtype=np.float32)
        donors = ["a", "a", "a", "b", "c"]
        torch.testing.assert_close(reference_profile(x, donors), torch.tensor([0.5, 0.5]))
        with self.assertRaisesRegex(ValueError, "no observed"):
            reference_profile(x * 0, donors)

    def test_input_statistics(self):
        x = np.array([[0, 0], [1, 0], [0, 1], [3, 7]], dtype=np.float32)
        rho, mu, sigma = fit_expression(x, ["a", "a", "a", "b"])
        np.testing.assert_allclose(rho, [0.4, 0.6], rtol=1e-6)
        manual = 100 * np.sqrt((x + 4 * rho) / (4 + x.sum(1, keepdims=True)))
        np.testing.assert_allclose(mu, manual.mean(0), rtol=1e-6)
        np.testing.assert_allclose(sigma, manual.std(0), rtol=1e-6)

    def test_depth_and_empty_cells(self):
        x = torch.tensor([[0, 0], [2, 0], [12, 0]])
        rho = torch.tensor([0.25, 0.75])
        fractions = (expression(x, rho) / 100.0).square()
        torch.testing.assert_close(fractions[0], rho)
        torch.testing.assert_close(fractions.sum(1), torch.ones(3))
        self.assertGreater(float(fractions[2, 0]), float(fractions[1, 0]))

    def test_invalid_profile(self):
        for p in [[0.1, 0.3], [1.0, 0.0], [0.4, float("nan")], [1.0]]:
            with self.assertRaisesRegex(ValueError, "profile"):
                ScCAPP(torch.zeros(2), torch.ones(2), 8, [0, 1], profile=p)

    def test_loading_overrides_initialization(self):
        args = (torch.zeros(100), torch.ones(100), 8, [0, 1])
        a = ScCAPP(*args, paired_init=True).eval()
        b = ScCAPP(*args).eval()
        b.load_state_dict(a.state_dict(), strict=True)
        x = torch.ones(5, 100)
        for left, right in zip(a(x), b(x)):
            torch.testing.assert_close(left, right, atol=0.0, rtol=0.0)


if __name__ == "__main__":
    unittest.main()
