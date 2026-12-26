"""Checks for donor separation, normalized probabilities and inference from reordered RNA."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from examples.representations import inspect
from examples.synthetic import generate
from sccapp.data import align, clr, prepare
from sccapp.predict import calls, predict, restore, save_checkpoint
from sccapp.train import center_loss, fit


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.raw, cls.query = generate()
        cls.d = prepare(cls.raw)
        cls.model, cls.selected, _ = fit(cls.d, epochs=2)

    def test_train_only_transforms(self):
        alt = {k: v.copy() for k, v in self.raw.items()}
        for field in ("counts", "clr"):
            alt[field][alt["split"] == 1] += 100
        other = prepare(alt)
        for key in (
            "profile",
            "input_mean",
            "input_scale",
            "target_mean",
            "target_scale",
            "cut",
            "prior",
            "valid",
        ):
            np.testing.assert_array_equal(self.d[key], other[key])
        self.assertTrue(self.d["valid"].all())

    def test_non_overlapping_donors(self):
        alt = self.raw["donor"].copy()
        alt[-1] = alt[0]
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare(dict(self.raw, donor=alt))

    def test_protein_queries(self):
        with TemporaryDirectory() as tmp:
            weights = Path(tmp) / "model.pt"
            rna = Path(tmp) / "rna.npz"
            save_checkpoint(weights, self.model, self.d, self.selected, 0)
            np.savez(rna, **self.query)
            x = inspect(weights, rna, ["P04", "P00"], 3)
            with self.assertRaises(ValueError):
                inspect(weights, rna, ["P99"])
        self.assertEqual(x["query"].shape, (2, 64))
        self.assertEqual(x["protein_feature"].shape, (3, 2, 64))
        self.assertEqual(x["rna_context"].shape, (3, 256))
        np.testing.assert_array_equal(x["index"], [4, 0])
        np.testing.assert_array_equal(
            x["query"], self.model.protein_embedding.detach().cpu().numpy()[[4, 0]]
        )
        self.assertFalse(np.array_equal(x["protein_feature"][0], x["protein_feature"][1]))
        z = x["cell_wide_term"] + x["protein_term"]
        np.testing.assert_array_equal(x["clr"], x["mean"] + x["scale"] * z)

    @torch.inference_mode()
    def test_query_rows_are_separate(self):
        net = self.model.eval()
        x = torch.tensor(self.query["counts"][:7].copy(), dtype=torch.float32)
        query = net.protein_embedding.expand(len(x), -1, -1)
        tokens = net.tokens(x)
        order = torch.arange(query.shape[1] - 1, -1, -1)

        def read(q):
            hidden = net.local_norm(net.protein_attention(q, tokens))
            return net.protein_head(hidden).squeeze(-1)

        regular = read(query)
        reordered = read(query[:, order])
        torch.testing.assert_close(reordered, regular[:, order], rtol=1e-5, atol=1e-6)
        changed = query.clone()
        changed[:, 1] = changed[:, 0]
        duplicate = read(changed)
        torch.testing.assert_close(duplicate[:, 0], duplicate[:, 1])
        torch.testing.assert_close(duplicate[:, 2:], regular[:, 2:])
        self.assertFalse(torch.allclose(regular[:, 0], regular[:, 1]))

    @torch.inference_mode()
    def test_zero_depth_and_repeated_cells(self):
        counts = torch.as_tensor(self.query["counts"][:3].copy(), dtype=torch.float32)
        x = torch.cat([torch.zeros_like(counts), counts, counts.flip(0)])
        estimates, states = self.model.eval()(x)
        for tensor in (estimates, states):
            self.assertTrue(torch.isfinite(tensor).all())
            torch.testing.assert_close(tensor[3:6], tensor[6:].flip(0))
            torch.testing.assert_close(tensor[:3], tensor[0].expand_as(tensor[:3]))
        torch.testing.assert_close(states.sum(2), torch.ones_like(states[..., 0]))

    def test_order(self):
        x = self.query["counts"]
        genes = self.query["genes"]
        np.testing.assert_array_equal(align(x, genes, genes[::-1]), x[:, ::-1])
        with self.assertRaisesRegex(ValueError, "Missing"):
            align(x[:, :-1], genes[:-1], genes)
        with self.assertRaisesRegex(ValueError, "distinct"):
            align(x, np.repeat("G", x.shape[1]), genes)
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            align(-x, genes, genes)

    def test_transforms(self):
        y = clr([[0, 3], [0, 0]])
        np.testing.assert_allclose(y, [[0, np.log1p(1.5)], [0, 0]], rtol=1.0e-6)
        np.testing.assert_allclose(self.d["prior"].sum(1), 1.0)

    def test_four_states(self):
        alt = self.raw["clr"].copy()
        alt[:4, :2] = [[0.5, 1.0], [1.0, 0.0], [0.5, 2.0], [1.0, 2.0]]
        gates = np.tile([0.5, 1.0], (3, 1))
        sample = prepare(dict(self.raw, clr=alt, train_thresholds=gates))
        np.testing.assert_array_equal(sample["labels"][:4, 0], np.arange(4))
        np.testing.assert_array_equal(
            calls(np.eye(4), np.ones(4) * 0.25, 0.5), ["S1", "S2", "S3", "S4"]
        )

    def test_centered_loss(self):
        err = torch.tensor([[0.0, 2.0], [6.0, 2.0], [4.0, 4.0], [9.0, 9.0]])
        groups = torch.tensor([0, 0, -1, 1])
        self.assertAlmostEqual(float(center_loss(err, groups, 2)), 4.5)
        self.assertAlmostEqual(float(center_loss(err + 3.0, groups, 2)), 4.5)

    def test_outputs_and_checkpoint(self):
        n = len(self.query["cell_id"])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            save_checkpoint(path, self.model, self.d, self.selected, 0)
            model, attrs = restore(path)
            result = predict(model, attrs, **self.query)
            pred = predict(self.model, attrs, **self.query)
        for key in result:
            np.testing.assert_array_equal(result[key], pred[key])
        self.assertEqual(result["clr"].shape, (n, 8))
        self.assertEqual(result["probability"].shape, (n, 3, 4))
        np.testing.assert_array_equal(result["cell_id"], self.query["cell_id"])
        np.testing.assert_allclose(result["probability"].sum(2), 1.0, atol=1.0e-7)
        self.assertTrue((result["probability"] >= 0.0).all())
        self.assertTrue(np.isfinite(result["clr"]).all())

    def test_disabled_pairs(self):
        cut = self.d["cut"].copy()
        cut[1, :] = np.nan
        data = prepare(dict(self.raw, train_thresholds=cut))
        self.assertFalse(data["mask"][:, 1].any())
        with TemporaryDirectory() as temp:
            path = Path(temp) / "weights.pt"
            save_checkpoint(path, self.model, data, self.selected, 0)
            m, w = restore(path)
            result = predict(m, w, **self.query, batch_size=13)
        np.testing.assert_array_equal(result["pair_names"], self.raw["pair_names"][[0, 2]])
        self.assertEqual(result["probability"].shape[1], 2)


if __name__ == "__main__":
    unittest.main()
