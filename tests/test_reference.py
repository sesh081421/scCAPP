"""Integrity of training-gate reuse and antibody channel order."""

import unittest

import numpy as np

from examples.synthetic import generate
from sccapp.data import prepare
from sccapp.reference import extract, fingerprint


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.d, _ = generate()
        t = self.d
        pairs = []
        for j in range(3):
            pairs.append(
                {
                    "channels": t["pair_names"][j].split("/"),
                    "name": t["pair_names"][j],
                    "train_thresholds": [1.0, 1.0],
                    "population_labels": ["L1" if j == 0 else "L2"],
                }
            )
        self.ref = {
            "budgets": [32],
            "training_fingerprint": {"32": fingerprint(t)},
            "pairs": pairs,
            "ranked_genes": t["genes"].tolist(),
            "output_channels": t["proteins"].tolist(),
            "measured_channels": 8,
        }
        self.raw = {
            k: v for k, v in t.items() if k not in ("marker_index", "population", "pair_names")
        }

    def test_alignment(self):
        for col in ("genes", "proteins"):
            self.raw[col] = self.raw[col][::-1]
        for col in ("clr", "counts"):
            self.raw[col] = self.raw[col][:, ::-1]
        out = extract(self.raw, self.ref, 32, True)
        for col, values in self.d.items():
            np.testing.assert_array_equal(out[col], values)
        np.testing.assert_array_equal(out["train_thresholds"], np.ones((3, 2)))
        self.assertTrue(prepare(out)["valid"].all())

    def test_changed_training(self):
        self.raw["counts"] = self.raw["counts"].copy()
        self.raw["counts"][1, 0] += 10
        with self.assertRaisesRegex(ValueError, "Training cells"):
            extract(self.raw, self.ref, 32, True)
        self.assertNotIn("train_thresholds", extract(self.raw, self.ref, 32))

    def test_validation_not_in_digest(self):
        self.raw["clr"] = self.raw["clr"].copy()
        self.raw["clr"][-1, :] += 1.0
        self.assertIn("train_thresholds", extract(self.raw, self.ref, 32, True))

    def test_measured_channels(self):
        self.raw["adt"] = np.round(self.raw.pop("clr") * 5)
        self.ref["measured_channels"] = 10
        with self.assertRaisesRegex(ValueError, "all measured"):
            extract(self.raw, self.ref, 32)


if __name__ == "__main__":
    unittest.main()
