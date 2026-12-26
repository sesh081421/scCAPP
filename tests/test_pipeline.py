"""End-to-end checks for nested gene panels, donor-level scoring and saved runs."""

import csv
import io
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from examples.synthetic import generate
from sccapp.config import ExperimentConfig
from sccapp.data import read_arrays, read_query, read_training
from sccapp.metrics import evaluate, protein_scores, state_scores
from sccapp.pipeline import _summarize, find_datasets, run_experiment
from sccapp.predict import restore


class MetricsTests(unittest.TestCase):
    def test_proteins(self):
        observed = np.array([[0, 2, 3], [2, 0, 3]])
        predicted = np.array([[0, 1, 3], [2, 1, 3]])
        results = protein_scores(observed, predicted, np.array([1, 2, 1]))
        self.assertAlmostEqual(results["nmse"], 1 / 12)
        self.assertAlmostEqual(results["pcc"], 0.5)
        constant = protein_scores(observed[:, 2:], predicted[:, 2:], np.ones(1))
        self.assertIsNone(constant["pcc"])

    def test_state_support(self):
        scores = state_scores(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 3]))
        self.assertAlmostEqual(scores["agreement"], 0.5)
        self.assertAlmostEqual(scores["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(scores["macro_f1"], (2 / 3 + 1 / 2) / 2)

    def test_equal_pair_and_seed_weights(self):
        records = []
        for seed in (0, 1):
            for i in (0, 1):
                scores = {"seed": seed, "nmse": float(i), "pcc": float(seed)}
                pairs = [
                    {
                        "pair": "A",
                        "macro_f1": 0.0,
                        "agreement": 0.0,
                        "balanced_accuracy": 0.0,
                        "clr_macro_f1": 0.0,
                    }
                ]
                if i == 0:
                    pairs.append(
                        {
                            "pair": "B",
                            "macro_f1": 1.0,
                            "agreement": 1.0,
                            "balanced_accuracy": 1.0,
                            "clr_macro_f1": 1.0,
                        }
                    )
                records.append({"scores": scores, "pairs": pairs})
        summary = _summarize(records)
        self.assertEqual(summary["n_seeds"], 2)
        self.assertEqual(summary["macro_f1"], 0.5)
        self.assertEqual(summary["nmse"], 0.5)
        self.assertAlmostEqual(summary["pcc_sd"], np.sqrt(0.5))


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name)
        cls.data = cls.root / "data" / "study"
        cls.data.mkdir(parents=True)
        train, query, cls.truth = generate(with_truth=True)
        train["counts"] = train["counts"].astype(np.uint16)
        for name, arrays in (("train", train), ("rna", query), ("truth", cls.truth)):
            np.savez(cls.data / f"{name}.npz", **arrays)
        cls.config = ExperimentConfig(
            output_root=cls.root / "results",
            seeds=(0, 1),
            panel_sizes=(16, 32),
            n_epochs=1,
            device="cpu",
            verbose=False,
        )
        with redirect_stdout(io.StringIO()):
            cls.results = run_experiment([cls.data], cls.config)
        cls.first = cls.config.output_root / "seed_0" / "panel_16" / "scCAPP" / "study"
        cls.pred = read_arrays(cls.first / "predictions.npz")
        _, info = restore(cls.first / "model.pt")
        cls.scale = info["target_scale"]

    def _write_study(self, directory, **changes):
        train = read_arrays(self.data / "train.npz")
        query = read_arrays(self.data / "rna.npz")
        index = {gene: i for i, gene in enumerate(query["genes"])}
        columns = [index[gene] for gene in train["genes"]]
        archive = dict(
            train,
            test_counts=query["counts"][:, columns],
            test_cell_id=query["cell_id"],
            test_donor=self.truth["donor"],
            test_clr=self.truth["clr"],
            test_population=self.truth["population"],
        )
        archive.update(changes)
        directory.mkdir(parents=True, exist_ok=True)
        study = directory / "study.npz"
        np.savez_compressed(study, **archive)
        return study

    def test_single_file_and_separate_files_agree(self):
        study = self._write_study(self.root / "bundled")
        self.assertEqual(find_datasets(study.parent, ["study"]), [study])
        cfg = replace(self.config, output_root=self.root / "bundled_output")
        with redirect_stdout(io.StringIO()):
            result = run_experiment([study], cfg)
        self.assertEqual(self.results, result)
        path = cfg.output_root / "seed_0" / "panel_16" / "scCAPP" / "study"
        actual = read_arrays(path / "predictions.npz")
        for name, values in self.pred.items():
            np.testing.assert_array_equal(actual[name], values)

    def test_test_signals_are_not_read_for_training_or_prediction(self):
        study = self._write_study(self.root / "guards")
        queries = read_query(study)
        self.assertEqual(set(queries), {"genes", "counts", "cell_id"})
        self.assertFalse(any(name.startswith("test_") for name in read_training(study)))
        self.assertEqual(len(queries["counts"]), len(self.truth["clr"]))
        with self.assertRaisesRegex(ValueError, "test_counts"):
            read_query(self.data / "train.npz")
        poisoned = self._write_study(self.root / "altered", test_clr=self.truth["clr"] + 50)
        cfg = replace(
            self.config, output_root=self.root / "altered_output", seeds=(0,), panel_sizes=(16,)
        )
        with redirect_stdout(io.StringIO()):
            changed = run_experiment([poisoned], cfg)[0]
        self.assertNotEqual(self.results[0]["nmse"], changed["nmse"])
        self.assertEqual(self.results[0]["validation_nmse"], changed["validation_nmse"])
        path = cfg.output_root / "seed_0" / "panel_16" / "scCAPP" / "study"
        altered = read_arrays(path / "predictions.npz")
        for name, values in self.pred.items():
            np.testing.assert_array_equal(altered[name], values)

    def test_duplicate_study_names_are_rejected(self):
        path = self._write_study(self.root / "duplicates")
        (path.parent / "study").mkdir()
        (path.parent / "study" / "train.npz").touch()
        with self.assertRaisesRegex(ValueError, "More than one"):
            find_datasets(path.parent)
        with self.assertRaisesRegex(ValueError, "distinct"):
            run_experiment([path, self.data], self.config)

    def test_combined_study_detects_donor_overlap(self):
        study = self._write_study(
            self.root / "overlap", test_donor=np.repeat("D1", len(self.truth["donor"]))
        )
        cfg = replace(
            self.config,
            output_root=self.root / "overlap_output",
            seeds=(0,),
            panel_sizes=(16,),
            weights_root=self.config.output_root,
        )
        with (
            redirect_stdout(io.StringIO()),
            self.assertRaisesRegex(ValueError, "donors overlap"),
        ):
            run_experiment([study], cfg)

    def test_discovery(self):
        self.assertEqual(find_datasets(self.data.parent), [self.data])
        self.assertEqual(find_datasets(self.data.parent, ["study"]), [self.data])
        with self.assertRaisesRegex(ValueError, "Missing"):
            find_datasets(self.data.parent, ["missing"])
        with self.assertRaisesRegex(ValueError, "distinct"):
            run_experiment([self.data] * 2, self.config)
        with self.assertRaisesRegex(ValueError, "gene"):
            run_experiment([self.data], replace(self.config, panel_sizes=(33,)))

    def test_output_layout_and_gene_prefix(self):
        self.assertEqual(len(self.results), 4)
        _, info = restore(self.first / "model.pt")
        np.testing.assert_array_equal(
            info["genes"], read_arrays(self.data / "train.npz")["genes"][:16]
        )
        self.assertEqual(self.pred["probability"].shape, (80, 3, 4))
        self.assertEqual(self.pred["clr"].shape, (80, 8))
        for f in ("pair_metrics.csv", "donor_metrics.csv", "history.csv", "summary.json"):
            self.assertTrue((self.first / f).is_file())
        for f, n in (
            ("seed_scores_long", 4),
            ("panel_summary", 2),
            ("dataset_panel_summary", 2),
            ("overall_summary", 1),
        ):
            with (self.config.output_root / (f + ".csv")).open() as h:
                rows = list(csv.DictReader(h))
            self.assertEqual(len(rows), n)
            self.assertTrue(all(row["validation_nmse"] for row in rows))

    def test_order_and_overlap(self):
        ref = evaluate(self.pred, self.truth, self.scale)
        reverse = {k: a[::-1] if a.ndim == 1 else a[::-1, ::-1] for k, a in self.truth.items()}
        self.assertEqual(evaluate(self.pred, reverse, self.scale), ref)
        with self.assertRaisesRegex(ValueError, "donors overlap"):
            evaluate(self.pred, self.truth, self.scale, train_donors=["D5"])
        bad = dict(self.truth, cell_id=np.roll(self.truth["cell_id"], 1).copy())
        bad["cell_id"][0] = "extra"
        with self.assertRaisesRegex(ValueError, "missing"):
            evaluate(self.pred, bad, self.scale)

    def test_skip_only_matching_outputs(self):
        cfg = replace(self.config, skip_existing=True)
        with (
            redirect_stdout(io.StringIO()),
            patch("sccapp.pipeline.fit", side_effect=AssertionError),
        ):
            self.assertEqual(self.results, run_experiment([self.data], cfg))
            with self.assertRaisesRegex(ValueError, "changed"):
                run_experiment([self.data], replace(cfg, n_epochs=2))
            scores = self.first / "donor_metrics.csv"
            actual = scores.read_bytes()
            try:
                scores.write_bytes(b"damaged")
                with self.assertRaises(AssertionError):
                    run_experiment([self.data], cfg)
            finally:
                scores.write_bytes(actual)

    def test_predict_again(self):
        cfg = replace(
            self.config,
            output_root=self.root / "replay",
            seeds=(0,),
            panel_sizes=(16,),
            weights_root=self.config.output_root,
        )
        with (
            redirect_stdout(io.StringIO()),
            patch("sccapp.pipeline.fit", side_effect=AssertionError),
        ):
            row = run_experiment([self.data], cfg)[0]
        for field in ("nmse", "pcc", "macro_f1", "clr_macro_f1"):
            self.assertEqual(row[field], self.results[0][field])

    def test_query_only(self):
        folder = self.root / "new" / "study"
        folder.mkdir(parents=True)
        (folder / "rna.npz").write_bytes((self.data / "rna.npz").read_bytes())
        cfg = replace(
            self.config,
            output_root=self.root / "inference",
            weights_root=self.config.output_root,
            seeds=(0,),
            panel_sizes=(16,),
        )
        with redirect_stdout(io.StringIO()):
            row = run_experiment([folder], cfg)[0]
        self.assertEqual(row["test_donors"], 0)
        self.assertIsNone(row["nmse"])
        result = cfg.output_root / "seed_0" / "panel_16" / "scCAPP" / "study"
        again = read_arrays(result / "predictions.npz")
        for key, a in self.pred.items():
            np.testing.assert_array_equal(again[key], a)

    def test_no_test_proteins_during_fit(self):
        folder = self.root / "unpaired"
        folder.mkdir()
        for name in ("train.npz", "rna.npz"):
            (folder / name).write_bytes((self.data / name).read_bytes())
        cfg = replace(
            self.config, output_root=self.root / "blind", seeds=(0,), panel_sizes=(16,)
        )
        with redirect_stdout(io.StringIO()):
            row = run_experiment([folder], cfg)[0]
        self.assertIsNone(row["macro_f1"])
        self.assertEqual(row["validation_nmse"], self.results[0]["validation_nmse"])
        result = cfg.output_root / "seed_0" / "panel_16" / "scCAPP" / "unpaired"
        again = read_arrays(result / "predictions.npz")
        np.testing.assert_array_equal(again["clr"], self.pred["clr"])
        np.testing.assert_array_equal(again["probability"], self.pred["probability"])


if __name__ == "__main__":
    unittest.main()
